"""Repository-level checks for the KF-GINS V2X replay package.

The checks deliberately separate three levels of evidence:

1. cached: validate the cached manuscript CSVs included in the repository;
2. smoke: check a newly generated demo-trace run for schema/output integrity;
3. manifest: verify file hashes for the release package.

The demo-trace smoke test is not scientific evidence. It only confirms that the
public pipeline executes without the official Berlin V2X DataPort files.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

from validate_manuscript_numbers import validate

REQUIRED_SUMMARY_COLUMNS = {
    "algorithm", "speed", "sigma", "seed", "success_ratio",
    "handover_failure_ratio", "p95_effective_latency", "offload_attempt_ratio",
}
REQUIRED_DETAIL_COLUMNS = {
    "task_id", "algorithm", "speed", "uplink_MBps", "downlink_MBps",
    "T_edge", "T_local", "deadline", "tau_HO_hat", "margin", "decision", "success",
}
REQUIRED_SENS_COLUMNS = {
    "sensitivity", "sensitivity_value", "success_ratio", "p95_effective_latency",
}
MAIN_ALGORITHMS = {"nearest_rtt", "expected_cost", "risk_no_cov", "kfgins_risk"}
ABLATION_ALGORITHMS = {"deadline_only", "ho_guard", "ccrm", "full_kfgins"}


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"{path} is empty")
    return df


def _require_columns(df: pd.DataFrame, required: set[str], label: str) -> None:
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def check_cached(base: Path, speed: float, sigma: float, tol_pp: float) -> None:
    summary = base / "summary.csv"
    sensitivity = base / "sensitivity.csv"
    df = _read_csv(summary)
    sens = _read_csv(sensitivity)
    _require_columns(df, REQUIRED_SUMMARY_COLUMNS, str(summary))
    _require_columns(sens, REQUIRED_SENS_COLUMNS, str(sensitivity))
    algs = set(df["algorithm"].astype(str))
    missing_algs = sorted((MAIN_ALGORITHMS | ABLATION_ALGORITHMS).difference(algs))
    if missing_algs:
        raise ValueError(f"summary.csv is missing algorithms: {missing_algs}")
    report = validate(summary, speed, sigma, tol_pp)
    if not bool(report["pass"].all()):
        raise SystemExit(report.to_string(index=False))
    print("[OK] Cached manuscript CSVs contain the required schema and headline numbers.")
    print(report.to_string(index=False))


def check_smoke(outdir: Path) -> None:
    summary = _read_csv(outdir / "summary.csv")
    details = _read_csv(outdir / "task_detail.csv")
    sensitivity = _read_csv(outdir / "sensitivity.csv")
    diagnostics = _read_csv(outdir / "sampling_diagnostics.csv")
    _require_columns(summary, REQUIRED_SUMMARY_COLUMNS, "smoke summary.csv")
    _require_columns(details, REQUIRED_DETAIL_COLUMNS, "smoke task_detail.csv")
    _require_columns(sensitivity, REQUIRED_SENS_COLUMNS, "smoke sensitivity.csv")
    _require_columns(diagnostics, {"scope", "rows", "stress_rows", "stress_share"}, "smoke sampling_diagnostics.csv")
    expected_algs = MAIN_ALGORITHMS | ABLATION_ALGORITHMS
    observed_algs = set(summary["algorithm"].astype(str))
    if not expected_algs.issubset(observed_algs):
        raise ValueError(f"smoke summary missing algorithms: {sorted(expected_algs - observed_algs)}")
    if not summary["success_ratio"].between(0.0, 1.0).all():
        raise ValueError("success_ratio out of [0, 1]")
    if not summary["handover_failure_ratio"].between(0.0, 1.0).all():
        raise ValueError("handover_failure_ratio out of [0, 1]")
    print(f"[OK] Smoke-test outputs are present and schema-valid in {outdir}.")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_manifest(repo: Path, manifest: Path) -> None:
    if not manifest.exists():
        raise FileNotFoundError(manifest)
    failures: list[str] = []
    checked = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            expected, rel = line.split(maxsplit=1)
        except ValueError as exc:
            raise ValueError(f"Bad manifest line: {line}") from exc
        rel = rel.lstrip("*")
        path = repo / rel
        if not path.exists():
            failures.append(f"missing: {rel}")
            continue
        got = sha256(path)
        checked += 1
        if got != expected:
            failures.append(f"sha256 mismatch: {rel}")
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"[OK] Manifest verified for {checked} files.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cached", "smoke", "manifest"], required=True)
    ap.add_argument("--base", type=Path, default=Path("results/official_csv"))
    ap.add_argument("--smoke-out", type=Path, default=Path("results/_smoke/berlin_demo_csv"))
    ap.add_argument("--repo", type=Path, default=Path(".."))
    ap.add_argument("--manifest", type=Path, default=Path("../MANIFEST.sha256"))
    ap.add_argument("--speed", type=float, default=30.0)
    ap.add_argument("--sigma", type=float, default=12.0)
    ap.add_argument("--tol-pp", type=float, default=0.15)
    args = ap.parse_args()

    if args.mode == "cached":
        check_cached(args.base, args.speed, args.sigma, args.tol_pp)
    elif args.mode == "smoke":
        check_smoke(args.smoke_out)
    else:
        check_manifest(args.repo.resolve(), args.manifest.resolve())


if __name__ == "__main__":
    main()
