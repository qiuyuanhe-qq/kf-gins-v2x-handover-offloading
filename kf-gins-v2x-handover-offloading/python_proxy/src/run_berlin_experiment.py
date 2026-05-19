"""Run KF-GINS offloading policies on official Berlin V2X traces.

This script evaluates the manuscript policies on a controller-level replay built
from the official ``cellular_dataframe.parquet`` and optional
``sidelink_dataframe.parquet``.  Berlin V2X is a mobility/radio/QoS dataset, not
an MEC workload dataset, so tasks, queue samples and KF-GINS covariance are
layered on top of the measured trace.

The manuscript focuses on handover-safe admission.  Therefore the default replay
uses a near-handover stress window: rows close to serving-cell transitions,
low residence-distance proxies, or adverse sidelink context are preferentially
sampled while all policies see the same sampled rows.  This avoids the trivial
case where most raw urban trace rows are far from a handover and every policy
succeeds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from simulator import SimConfig, decide, kfgins_sigma_projection, queue_delay, summarise, task_sample


STRESS_SCORE_WEIGHTS = {
    # small score = higher probability to enter the candidate pool
    "speed_gap": 0.05,
    "next_ho": 0.65,
    "boundary_distance": 0.25,
    "sidelink_per": 0.05,
}


def _stress_mask(trace: pd.DataFrame) -> np.ndarray:
    """Boolean mask for near-HO/adverse-context rows used in diagnostics.

    This mask is not used to alter radio/QoS values.  It only reports how much
    of the original Berlin V2X trace and of each replay candidate pool falls
    in the critical regime targeted by the paper.
    """
    if trace.empty:
        return np.zeros(0, dtype=bool)
    next_ho = trace["next_ho_s"].fillna(60.0).clip(lower=0.0, upper=60.0).to_numpy(dtype=float)
    dist = trace["distance_to_boundary_m"].fillna(250.0).clip(lower=0.0, upper=250.0).to_numpy(dtype=float)
    per = trace.get("sidelink_per", pd.Series(0.0, index=trace.index)).fillna(0.0).clip(0.0, 1.0).to_numpy(dtype=float)
    # Near observed serving-cell transitions, low residence-distance proxy, or
    # adverse sidelink context.  Thresholds are intentionally explicit and are
    # recorded in the diagnostics CSV for reproducibility.
    return (next_ho <= 5.0) | (dist <= 45.0) | (per >= 0.10)


def _stress_diagnostics(trace: pd.DataFrame, cfg: SimConfig) -> pd.DataFrame:
    """Summarise raw-vs-replay near-HO/adverse-context proportions."""
    raw_mask = _stress_mask(trace)
    rows = [{
        "scope": "raw_trace",
        "target_speed_mps": np.nan,
        "rows": int(len(trace)),
        "stress_rows": int(raw_mask.sum()),
        "stress_share": float(raw_mask.mean()) if len(raw_mask) else 0.0,
        "near_ho_threshold_s": 5.0,
        "boundary_threshold_m": 45.0,
        "sidelink_per_threshold": 0.10,
    }]
    for sp in cfg.speeds_mps:
        pool = _handover_stress_rows(trace, float(sp), cfg.tasks_per_setting)
        mask = _stress_mask(pool)
        rows.append({
            "scope": "replay_candidate_pool",
            "target_speed_mps": float(sp),
            "rows": int(len(pool)),
            "stress_rows": int(mask.sum()),
            "stress_share": float(mask.mean()) if len(mask) else 0.0,
            "near_ho_threshold_s": 5.0,
            "boundary_threshold_m": 45.0,
            "sidelink_per_threshold": 0.10,
        })
    return pd.DataFrame(rows)


def _handover_stress_rows(trace: pd.DataFrame, speed: float, min_rows: int) -> pd.DataFrame:
    """Return Berlin V2X rows that are informative for handover-safety.

    The raw dataset contains long periods far away from cell transitions.  Since
    this paper studies offloading near finite AP residence time, this selector
    keeps measured rows near a serving-cell transition and/or a low boundary
    proxy.  The target speed is used for the replay residence-time calculation;
    measured speed is used only to avoid sampling clearly irrelevant stationary
    rows when sufficient mobile rows exist.
    """
    if trace.empty:
        raise ValueError("Processed Berlin trace has no usable rows.")

    speed_arr = trace["speed_mps"].fillna(0.0).to_numpy(dtype=float)
    next_ho = trace["next_ho_s"].fillna(60.0).clip(lower=0.1, upper=60.0).to_numpy(dtype=float)
    dist = trace["distance_to_boundary_m"].fillna(250.0).clip(lower=1.0, upper=250.0).to_numpy(dtype=float)
    per = trace.get("sidelink_per", pd.Series(0.0, index=trace.index)).fillna(0.0).clip(0.0, 1.0).to_numpy(dtype=float)

    speed_gap = np.abs(speed_arr - float(speed)) / 30.0
    next_norm = next_ho / 60.0
    dist_norm = dist / 250.0
    per_norm = 1.0 - per  # higher measured PER means more stressful context
    score = (
        STRESS_SCORE_WEIGHTS["speed_gap"] * speed_gap
        + STRESS_SCORE_WEIGHTS["next_ho"] * next_norm
        + STRESS_SCORE_WEIGHTS["boundary_distance"] * dist_norm
        + STRESS_SCORE_WEIGHTS["sidelink_per"] * per_norm
    )
    # Use a large candidate pool, then sample deterministically per seed later.
    k = min(len(trace), max(min_rows * 60, min_rows))
    idx = np.argpartition(score, k - 1)[:k]
    return trace.iloc[idx].copy()


def _residence_proxy_s(tr: pd.Series, target_speed_mps: float, cfg: SimConfig) -> tuple[float, float]:
    """Return (distance_to_boundary_m, predicted_ho_s) from measured Berlin fields.

    The Berlin V2X release provides serving-cell identity and radio/QoS fields,
    but not full base-station HO logs.  The replay therefore uses the smaller of
    (i) time to next observed serving-cell transition and (ii) a boundary-distance
    proxy divided by the target speed.  This is conservative and keeps the test
    aligned with the handover-safety objective of the letter.
    """
    speed_eff = max(float(target_speed_mps), 0.5)
    measured_distance = float(tr.get("distance_to_boundary_m", 80.0))
    next_ho = float(tr.get("next_ho_s", 60.0))
    # Clamp extreme far-from-HO rows; stress-window sampling already prefers
    # near-HO rows, and this bound avoids a few outliers dominating the plots.
    d_eff = float(np.clip(measured_distance, 5.0, 70.0))
    tau_geo = d_eff / speed_eff + cfg.ttt_s
    tau_hat = float(np.clip(min(next_ho, tau_geo), 0.05, 60.0))
    return d_eff, tau_hat


def simulate_trace(cfg: SimConfig, trace: pd.DataFrame, speed: float, sigma: float, seed: int, alg: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed * 100000 + int(speed * 1000) + int(sigma * 100))
    pool = _handover_stress_rows(trace, speed, cfg.tasks_per_setting)
    take = pool.sample(
        n=cfg.tasks_per_setting,
        replace=len(pool) < cfg.tasks_per_setting,
        random_state=int(rng.integers(0, 2**31 - 1)),
    ).reset_index(drop=True)

    rows = []
    for task_id, tr in take.iterrows():
        # Target-speed replay is used because Berlin V2X has few raw rows above
        # 20 m/s; this evaluates the measured radio rows under the speed bins in
        # Table I without inventing new radio samples.
        speed_eff = max(float(speed), 0.5)
        uplink = float(max(tr.get("uplink_MBps", 0.1), 0.05))
        downlink = float(max(tr.get("downlink_MBps", 0.1), 0.05))

        input_MB, output_MB, cycles, _, task_type = task_sample(rng)
        q_measured = tr.get("queue_delay_s", np.nan)
        queue_s = float(q_measured) if np.isfinite(q_measured) else queue_delay(rng, cfg)

        t_up = input_MB / uplink
        t_down = output_MB / downlink
        t_exec = cycles / cfg.edge_cpu_cycles_per_s
        T_edge = t_up + queue_s + t_exec + t_down
        T_local = cycles / cfg.device_cpu_cycles_per_s
        deadline = 1.2 * T_local

        distance_to_boundary, tau_HO_hat = _residence_proxy_s(tr, speed_eff, cfg)
        # Mean projected residence margin in meters at the task-completion time.
        mu_G = distance_to_boundary + rng.normal(0.0, 0.08 * sigma) - speed_eff * T_edge
        sigma_G = kfgins_sigma_projection(speed_eff, sigma, T_edge, cfg)

        # Expected-cost uses a simple normalized delay-energy score: uplink/downlink
        # radio energy is lower than local CPU energy, so this baseline can be more
        # aggressive than pure RTT and thus expose residence-risk failures.
        edge_energy = 0.35 * (t_up + t_down) + 0.02 * t_exec
        local_energy = 1.80 * T_local
        values = {
            "T_edge": T_edge,
            "T_local": T_local,
            "deadline": deadline,
            "mu_G": mu_G,
            "sigma_G": sigma_G,
            "tau_HO_hat": tau_HO_hat,
            "T_guard": cfg.guard_s,
            "edge_energy": edge_energy,
            "local_energy": local_energy,
        }
        offload = decide(alg, values, cfg)
        cov_reject = int(
            alg in {"kfgins_risk", "full_kfgins"}
            and (T_edge <= deadline)
            and (T_edge + cfg.guard_s <= tau_HO_hat)
            and (mu_G >= 0.0)
            and not (mu_G - cfg.z_value * sigma_G >= 0.0)
        )

        sidelink_per = float(np.clip(tr.get("sidelink_per", 0.0), 0.0, 1.0))
        sinr = float(tr.get("sinr_dB", 5.0)) if np.isfinite(tr.get("sinr_dB", np.nan)) else 5.0
        radio_stress = 1.0 + 0.20 * sidelink_per + 0.10 * max(0.0, (5.0 - sinr) / 15.0)
        if offload:
            actual_uncertainty = abs(rng.normal(0.0, cfg.actual_uncertainty_scale * sigma * radio_stress))
            actual_margin = distance_to_boundary - speed_eff * T_edge - actual_uncertainty
            success = (T_edge <= deadline) and (T_edge + cfg.handover_interruption_s <= tau_HO_hat) and (actual_margin >= 0.0)
            latency = T_edge
            reason = "success" if success else "handover_interruption"
        else:
            success = T_local <= deadline
            latency = T_local
            reason = "success" if success else "local_deadline_miss"

        rows.append({
            "task_id": task_id,
            "algorithm": alg,
            "speed": speed,
            "measured_speed_mps": float(tr.get("speed_mps", np.nan)),
            "replay_speed_mps": speed_eff,
            "sigma": sigma,
            "seed": seed,
            "source": tr.get("source", "BerlinV2X"),
            "task_type": task_type,
            "distance_to_boundary": distance_to_boundary,
            "serving_ap": tr.get("serving_ap", -1),
            "neighbor_ap": tr.get("neighbor_ap", -1),
            "rsrp_serving_dBm": tr.get("rsrp_serving_dBm", np.nan),
            "rsrp_neighbor_dBm": tr.get("rsrp_neighbor_dBm", np.nan),
            "sinr_dB": tr.get("sinr_dB", np.nan),
            "sidelink_snr_dB": tr.get("sidelink_snr_dB", np.nan),
            "sidelink_per": tr.get("sidelink_per", np.nan),
            "sidelink_distance_m": tr.get("sidelink_distance_m", np.nan),
            "uplink_MBps": uplink,
            "downlink_MBps": downlink,
            "input_MB": input_MB,
            "output_MB": output_MB,
            "cycles": cycles,
            "t_up": t_up,
            "queue_delay": queue_s,
            "t_exec": t_exec,
            "t_down": t_down,
            "T_edge": T_edge,
            "T_local": T_local,
            "deadline": deadline,
            "tau_HO_hat": tau_HO_hat,
            "T_guard": cfg.guard_s,
            "mu_G": mu_G,
            "sigma_G": sigma_G,
            "margin": mu_G - cfg.z_value * sigma_G,
            "decision": "edge" if offload else "local",
            "success": int(success),
            "fail_reason": reason,
            "latency": latency,
            "eff_latency": latency if success else deadline + cfg.failed_latency_penalty_s,
            "cov_reject": cov_reject,
        })
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Run official Berlin V2X handover-stress replay.")
    p.add_argument("--config", default="configs/sweep_berlin_v2x.json")
    p.add_argument("--trace", default="data/berlin_v2x/processed/berlin_trace.csv")
    p.add_argument("--out", default="results/berlin_csv")
    args = p.parse_args()

    cfg = SimConfig.from_dict(json.loads(Path(args.config).read_text(encoding="utf-8-sig")))
    trace_path = Path(args.trace)
    if not trace_path.exists():
        raise FileNotFoundError(
            f"Processed Berlin V2X trace not found: {trace_path}. Run berlin_v2x_adapter.py first."
        )
    trace = pd.read_csv(trace_path)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    diagnostics = _stress_diagnostics(trace, cfg)
    diagnostics.to_csv(out / "sampling_diagnostics.csv", index=False)

    summaries, details = [], []
    for sp in cfg.speeds_mps:
        for sg in cfg.gnss_sigma_m:
            for seed in cfg.seeds:
                for alg in cfg.algorithms:
                    df = simulate_trace(cfg, trace, sp, sg, seed, alg)
                    details.append(df)
                    stats = summarise(df)
                    stats.update({
                        "algorithm": alg,
                        "speed": sp,
                        "sigma": sg,
                        "seed": seed,
                        "trace": "BerlinV2X_official_handover_stress",
                    })
                    summaries.append(stats)
    pd.concat(details, ignore_index=True).to_csv(out / "task_detail.csv", index=False)
    pd.DataFrame(summaries).to_csv(out / "summary.csv", index=False)

    sens_rows, sens_details = [], []
    base_speed = max(cfg.speeds_mps)
    base_sigma = max(cfg.gnss_sigma_m)
    for eps in cfg.risk_tolerances:
        for seed in cfg.seeds:
            cfg_eps = SimConfig.from_dict({**cfg.__dict__, "risk_epsilon": eps})
            df = simulate_trace(cfg_eps, trace, base_speed, base_sigma, seed, "kfgins_risk")
            sens_details.append(df.assign(sensitivity="epsilon", sensitivity_value=eps))
            stats = summarise(df)
            stats.update({"sensitivity": "epsilon", "sensitivity_value": eps, "speed": base_speed, "sigma": base_sigma, "seed": seed})
            sens_rows.append(stats)
    for rho in cfg.queue_loads:
        for seed in cfg.seeds:
            cfg_rho = SimConfig.from_dict({**cfg.__dict__, "queue_load": rho})
            df = simulate_trace(cfg_rho, trace, base_speed, base_sigma, seed, "kfgins_risk")
            sens_details.append(df.assign(sensitivity="queue_load", sensitivity_value=rho))
            stats = summarise(df)
            stats.update({"sensitivity": "queue_load", "sensitivity_value": rho, "speed": base_speed, "sigma": base_sigma, "seed": seed})
            sens_rows.append(stats)
    pd.DataFrame(sens_rows).to_csv(out / "sensitivity.csv", index=False)
    pd.concat(sens_details, ignore_index=True).to_csv(out / "sensitivity_detail.csv", index=False)
    print(f"Wrote official Berlin V2X handover-stress results to {out}")
    print(f"Wrote stress-window diagnostics to {out / 'sampling_diagnostics.csv'}")


if __name__ == "__main__":
    main()
