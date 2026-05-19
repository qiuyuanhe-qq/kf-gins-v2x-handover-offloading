"""Create a small Berlin V2X schema demonstration trace.

This file is only for testing the adapter/execution pipeline when the official
Berlin V2X DataPort files are not present. Do not use it as publishable evidence.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/berlin_v2x/processed/berlin_trace_demo.csv")
    p.add_argument("--rows", type=int, default=1200)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    n = args.rows
    time_s = np.arange(n, dtype=float)
    veh = rng.integers(0, 4, n)
    speed = np.clip(rng.normal(14, 6, n), 1.0, 32.0)
    cell = ((time_s // 95) % 8).astype(int)
    next_ho = 95 - (time_s % 95)
    dist = np.clip(next_ho * speed + rng.normal(0, 8, n), 1.0, 240.0)
    sinr = np.clip(rng.normal(10 - 0.035 * dist, 4.0, n), -8, 24)
    dl = np.maximum(0.08, 0.75 * 10 * np.log2(1 + 10 ** (sinr / 10)) / 8 * rng.lognormal(0, 0.12, n))
    ul = np.maximum(0.05, 0.55 * 10 * np.log2(1 + 10 ** (sinr / 10)) / 8 * rng.lognormal(0, 0.12, n))
    df = pd.DataFrame({
        "time_s": time_s,
        "vehicle_id": veh,
        "lat": 52.5 + np.cumsum(np.cos(rng.normal(0, 0.02, n)) * speed) / 111000,
        "lon": 13.4 + np.cumsum(np.sin(rng.normal(0, 0.02, n)) * speed) / 70000,
        "x_m": np.cumsum(speed),
        "y_m": rng.normal(0, 2, n),
        "speed_mps": speed,
        "heading_deg": rng.normal(90, 8, n),
        "serving_ap": cell,
        "neighbor_ap": cell + 1,
        "distance_to_boundary_m": dist,
        "rsrp_serving_dBm": -72 - 0.08 * dist + rng.normal(0, 3, n),
        "rsrp_neighbor_dBm": -82 + 0.03 * (240 - dist) + rng.normal(0, 3, n),
        "rsrq_dB": rng.normal(-10, 2, n),
        "rssi_dBm": rng.normal(-63, 5, n),
        "sinr_dB": sinr,
        "uplink_MBps": ul,
        "downlink_MBps": dl,
        "ping_ms": np.maximum(8, rng.normal(28, 8, n)),
        "next_ho_s": np.clip(next_ho, 0.1, 90),
        "source": "BerlinV2X-demo-schema-not-for-publication",
    })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote demo trace to {out}; do not use as publishable evidence.")


if __name__ == "__main__":
    main()
