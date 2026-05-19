"""Trace-driven proxy simulator for KF-GINS-aided handover-safe offloading.

The simulator is intentionally system-level: it consumes or generates mobility/radio
traces and evaluates controller-side admission policies under identical task, rate,
queue, and handover observations. It is not a PHY/MAC simulator.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def normal_quantile(prob: float) -> float:
    return NormalDist().inv_cdf(prob)


@dataclass
class SimConfig:
    speeds_mps: List[float]
    gnss_sigma_m: List[float]
    seeds: List[int]
    tasks_per_setting: int
    num_vehicles: int
    rsu_count: int
    corridor_length_m: float
    rsu_spacing_m: float
    lane_offset_m: float
    boundary_task_ratio: float
    boundary_distance_range_m: List[float]
    interior_distance_range_m: List[float]
    slot_s: float
    carrier_freq_GHz: float
    bandwidth_MHz: float
    tx_power_dBm: float
    noise_density_dBm_per_Hz: float
    noise_figure_dB: float
    shadowing_std_dB: float
    interfering_rsus: int
    interferer_activity: float
    uplink_efficiency: float
    downlink_efficiency: float
    a3_hysteresis_db: float
    ttt_s: float
    handover_interruption_s: float
    controller_margin_s: float
    risk_epsilon: float
    edge_cpu_cycles_per_s: float
    device_cpu_cycles_per_s: float
    mm1_service_rate_tasks_per_s: float
    queue_load: float
    accel_noise_std_mps2: float
    map_sigma_m: float
    failed_latency_penalty_s: float
    algorithms: List[str]
    risk_tolerances: List[float] = field(default_factory=lambda: [0.03, 0.10, 0.20])
    queue_loads: List[float] = field(default_factory=lambda: [0.35, 0.55, 0.70, 0.85])
    actual_uncertainty_scale: float = 0.62

    @staticmethod
    def from_dict(d: Dict) -> "SimConfig":
        return SimConfig(**d)

    @property
    def bandwidth_hz(self) -> float:
        return self.bandwidth_MHz * 1e6

    @property
    def tx_power_watt(self) -> float:
        return 10 ** ((self.tx_power_dBm - 30.0) / 10.0)

    @property
    def z_value(self) -> float:
        return normal_quantile(1.0 - self.risk_epsilon)

    @property
    def guard_s(self) -> float:
        return self.ttt_s + self.handover_interruption_s + self.controller_margin_s


def dbm_to_watt(dbm: float) -> float:
    return 10 ** ((dbm - 30.0) / 10.0)


def pathloss_db(distance_m: float, cfg: SimConfig, shadowing_db: float = 0.0) -> float:
    """3GPP-style large-scale path-loss abstraction used in the manuscript."""
    d = max(distance_m, 1.0)
    return 32.4 + 20.0 * math.log10(cfg.carrier_freq_GHz) + 30.0 * math.log10(d) + shadowing_db


def task_sample(rng: np.random.Generator) -> Tuple[float, float, float, float, str]:
    """Return input MB, output MB, CPU cycles, deadline, and task type."""
    up = rng.uniform(0.2, 1.2)
    down = rng.uniform(0.03, 0.15)
    cycles = rng.uniform(0.45e9, 1.6e9)
    # The deadline is intentionally tied to local execution so local fallback is meaningful.
    typ = "v2x_edge_task"
    return up, down, cycles, None, typ


def radio_geometry(distance_to_boundary_m: float, cfg: SimConfig) -> Tuple[float, float]:
    """Approximate serving/neighbor RSU distances in a 1-D corridor cell.

    RSUs are placed every cfg.rsu_spacing_m; the vehicle is distance_to_boundary_m
    from the next cell boundary. The serving RSU is behind the boundary and the
    neighbor is ahead. A small lane offset avoids zero-distance singularities.
    """
    half = cfg.rsu_spacing_m / 2.0
    d_serving = math.hypot(max(1.0, half - distance_to_boundary_m), cfg.lane_offset_m)
    d_neighbor = math.hypot(half + distance_to_boundary_m, cfg.lane_offset_m)
    return d_serving, d_neighbor


def estimate_rates_and_rsrp(
    distance_to_boundary_m: float,
    speed_mps: float,
    sigma_m: float,
    rng: np.random.Generator,
    cfg: SimConfig,
) -> Dict[str, float]:
    """Return interference-aware rates and RSRP values for the controller trace."""
    d_serv, d_nei = radio_geometry(distance_to_boundary_m, cfg)
    sh_serv = rng.normal(0.0, cfg.shadowing_std_dB)
    sh_nei = rng.normal(0.0, cfg.shadowing_std_dB)
    L_serv = pathloss_db(d_serv, cfg, sh_serv)
    L_nei = pathloss_db(d_nei, cfg, sh_nei)
    rsrp_serv_dbm = cfg.tx_power_dBm - L_serv
    rsrp_nei_dbm = cfg.tx_power_dBm - L_nei

    signal_w = cfg.tx_power_watt * 10 ** (-L_serv / 10.0)
    noise_w = dbm_to_watt(cfg.noise_density_dBm_per_Hz + 10.0 * math.log10(cfg.bandwidth_hz) + cfg.noise_figure_dB)

    interference_w = 0.0
    for idx in range(cfg.interfering_rsus):
        if rng.random() <= cfg.interferer_activity:
            # Approximate interferers one or more RSU spacings away.
            d_int = math.hypot(cfg.rsu_spacing_m * (idx + 1.0) + distance_to_boundary_m, cfg.lane_offset_m)
            L_int = pathloss_db(d_int, cfg, rng.normal(0.0, cfg.shadowing_std_dB))
            interference_w += cfg.tx_power_watt * 10 ** (-L_int / 10.0)

    sinr = signal_w / max(noise_w + interference_w, 1e-30)
    mobility_factor = 1.0 / (1.0 + 0.006 * speed_mps)
    uncertainty_factor = 1.0 / (1.0 + 0.004 * sigma_m)
    fading = rng.lognormal(mean=0.0, sigma=0.04)
    uplink_MBps = max(cfg.uplink_efficiency * cfg.bandwidth_hz * math.log2(1.0 + sinr) / 8e6 * mobility_factor * uncertainty_factor * fading, 0.25)
    downlink_MBps = max(cfg.downlink_efficiency * cfg.bandwidth_hz * math.log2(1.0 + sinr) / 8e6 * mobility_factor * uncertainty_factor * fading, 0.35)
    return {
        "uplink_MBps": uplink_MBps,
        "downlink_MBps": downlink_MBps,
        "sinr_dB": 10.0 * math.log10(max(sinr, 1e-30)),
        "rsrp_serving_dBm": rsrp_serv_dbm,
        "rsrp_neighbor_dBm": rsrp_nei_dbm,
        "serving_distance_m": d_serv,
        "neighbor_distance_m": d_nei,
        "interference_watt": interference_w,
    }


def queue_delay(rng: np.random.Generator, cfg: SimConfig) -> float:
    """Sample M/M/1 waiting time with mean rho/(mu*(1-rho))."""
    rho = float(np.clip(cfg.queue_load, 0.05, 0.95))
    mu = max(cfg.mm1_service_rate_tasks_per_s, 1e-9)
    mean_wq = rho / (mu * (1.0 - rho))
    return float(rng.exponential(mean_wq))


def kfgins_sigma_projection(speed_mps: float, sigma_m: float, t_edge_s: float, cfg: SimConfig) -> float:
    velocity_sigma = 0.045 * speed_mps + 0.20
    process_sigma = 0.5 * cfg.accel_noise_std_mps2 * t_edge_s ** 2
    return math.sqrt((0.80 * sigma_m) ** 2 + (velocity_sigma * t_edge_s) ** 2 + process_sigma ** 2 + cfg.map_sigma_m ** 2)


def predicted_handover_time(distance_to_boundary_m: float, speed_mps: float, sigma_m: float, rng: np.random.Generator, cfg: SimConfig) -> float:
    # Boundary is reached after distance/speed. Event-A3 triggering occurs slightly
    # before geometric crossing and includes TTT; prediction noise grows with GNSS error.
    a3_advance_m = 11.0 + 0.18 * sigma_m + 1.0 * cfg.a3_hysteresis_db
    prediction_noise_m = rng.normal(0.0, 0.05 * sigma_m + 0.35)
    trigger_distance = max(0.0, distance_to_boundary_m - a3_advance_m + prediction_noise_m)
    return trigger_distance / max(speed_mps, 0.1) + cfg.ttt_s


def decide(algorithm: str, values: Dict[str, float], cfg: SimConfig) -> bool:
    T_edge = values["T_edge"]
    T_local = values["T_local"]
    deadline = values["deadline"]
    mu_G = values["mu_G"]
    sigma_G = values["sigma_G"]
    tau_HO_hat = values["tau_HO_hat"]
    T_guard = values["T_guard"]
    edge_energy = values["edge_energy"]
    local_energy = values["local_energy"]

    if algorithm == "nearest_rtt":
        return (T_edge < T_local) and (T_edge <= deadline)
    if algorithm == "expected_cost":
        return (T_edge + 0.12 * edge_energy < T_local + 0.12 * local_energy) and (T_edge <= deadline)
    if algorithm == "risk_no_cov":
        # Mean-trajectory risk baseline: checks the predicted boundary mean but
        # does not reserve event-A3 handover time or covariance margin.
        return (T_edge <= deadline) and (mu_G >= 0.0)
    if algorithm == "deadline_only":
        # Ablation: task-deadline feasibility only.
        return (T_edge < T_local) and (T_edge <= deadline)
    if algorithm == "ho_guard":
        # Ablation: deadline plus event-A3 guard, without covariance buffering.
        return (T_edge <= deadline) and (T_edge + T_guard <= tau_HO_hat)
    if algorithm == "ccrm":
        # Ablation: deadline plus uncertainty-aware boundary margin, without HO guard.
        return (T_edge <= deadline) and (mu_G - cfg.z_value * sigma_G >= 0.0)
    if algorithm in {"kfgins_risk", "full_kfgins"}:
        return (T_edge <= deadline) and (T_edge + T_guard <= tau_HO_hat) and (mu_G - cfg.z_value * sigma_G >= 0.0)
    raise ValueError(f"Unknown algorithm: {algorithm}")


def summarise(df: pd.DataFrame) -> Dict[str, float]:
    off = df["decision"].eq("edge")
    off_failed = off & df["success"].eq(0)
    off_success = off & df["success"].eq(1)
    success_lat = df.loc[df["success"].eq(1), "latency"]
    return {
        "num_tasks": len(df),
        "success_ratio": float(df["success"].mean()),
        "wasted_offloading_ratio": float(off_failed.sum() / max(off.sum(), 1)),
        "handover_failure_ratio": float(df["fail_reason"].eq("handover_interruption").mean()),
        "offload_precision": float(off_success.sum() / max(off.sum(), 1)),
        "p95_success_latency": float(np.percentile(success_lat, 95)) if len(success_lat) else float("nan"),
        "p95_effective_latency": float(np.percentile(df["eff_latency"], 95)),
        "offload_attempt_ratio": float(off.mean()),
        "cov_reject_ratio": float(df["cov_reject"].mean()),
        "mean_queue_delay": float(df["queue_delay"].mean()),
        "mean_margin": float(df["margin"].mean()),
        "mean_sinr_dB": float(df["sinr_dB"].mean()),
    }
