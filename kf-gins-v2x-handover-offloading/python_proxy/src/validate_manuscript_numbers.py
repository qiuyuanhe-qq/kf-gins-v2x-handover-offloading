"""Validate headline manuscript numbers from the replay summary CSV.

The manuscript states that, at 30 m/s and 12 m GNSS noise, Full KF-GINS reaches
100% task success and improves success over Delay-Only, Expected-Cost, and
Mean-Risk by 11.0, 18.7, and 8.0 percentage points, respectively. This script
computes those values from ``summary.csv`` so reviewers can audit the claim.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

LABELS = {
    "nearest_rtt": "Delay-Only",
    "expected_cost": "Expected-Cost",
    "risk_no_cov": "Mean-Risk",
    "kfgins_risk": "Full KF-GINS",
}
EXPECTED_GAINS_PP = {
    "nearest_rtt": 11.0,
    "expected_cost": 18.7,
    "risk_no_cov": 8.0,
}


def _close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


def validate(summary: Path, speed: float, sigma: float, tol_pp: float) -> pd.DataFrame:
    df = pd.read_csv(summary)
    required = {"algorithm", "speed", "sigma", "success_ratio", "handover_failure_ratio"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {summary}: {sorted(missing)}")

    sub = df[(df["speed"].astype(float) == float(speed)) & (df["sigma"].astype(float) == float(sigma))]
    if sub.empty:
        raise ValueError(f"No rows found for speed={speed} and sigma={sigma} in {summary}")

    means = sub.groupby("algorithm", as_index=True).agg(
        success_ratio=("success_ratio", "mean"),
        ho_failure_ratio=("handover_failure_ratio", "mean"),
    )
    for alg in LABELS:
        if alg not in means.index:
            raise ValueError(f"Missing algorithm '{alg}' for speed={speed}, sigma={sigma}")

    full_success = float(means.loc["kfgins_risk", "success_ratio"])
    full_ho = float(means.loc["kfgins_risk", "ho_failure_ratio"])
    rows = [{
        "check": "Full KF-GINS success ratio",
        "computed": round(full_success, 6),
        "expected": 1.0,
        "unit": "ratio",
        "pass": _close(full_success, 1.0, tol_pp / 100.0),
    }, {
        "check": "Full KF-GINS HO-induced failure ratio",
        "computed": round(full_ho, 6),
        "expected": 0.0,
        "unit": "ratio",
        "pass": _close(full_ho, 0.0, tol_pp / 100.0),
    }]
    for alg, expected_pp in EXPECTED_GAINS_PP.items():
        gain_pp = 100.0 * (full_success - float(means.loc[alg, "success_ratio"]))
        rows.append({
            "check": f"Gain over {LABELS[alg]}",
            "computed": round(gain_pp, 3),
            "expected": expected_pp,
            "unit": "percentage points",
            "pass": _close(gain_pp, expected_pp, tol_pp),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", default="results/official_csv/summary.csv", type=Path)
    parser.add_argument("--speed", default=30.0, type=float)
    parser.add_argument("--sigma", default=12.0, type=float)
    parser.add_argument("--tol-pp", default=0.15, type=float, help="tolerance in percentage points")
    parser.add_argument("--out", type=Path, default=None, help="optional CSV output path")
    args = parser.parse_args()

    report = validate(args.summary, args.speed, args.sigma, args.tol_pp)
    print(report.to_string(index=False))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        report.to_csv(args.out, index=False)
    if not bool(report["pass"].all()):
        raise SystemExit("Validation failed; inspect summary.csv or update the manuscript numbers.")


if __name__ == "__main__":
    main()
