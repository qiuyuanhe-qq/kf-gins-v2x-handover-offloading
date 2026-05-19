"""Official Berlin V2X adapter for the KF-GINS V2X offloading simulator.

This version is tailored to the public IEEE DataPort release containing
``cellular_dataframe.parquet`` and ``sidelink_dataframe.parquet``.  It converts
real Berlin V2X mobility/radio/QoS measurements into the controller-level trace
schema used by the manuscript:

    time, vehicle, position/speed, serving cell, RSRP/RSRQ/RSSI/SINR,
    uplink/downlink throughput, ping delay, handover-residence proxy, and
    optional sidelink quality fields.

The MEC task workload, queue samples, and KF-GINS uncertainty are intentionally
not read from Berlin V2X because the dataset is a mobility/radio/QoS dataset,
not an edge-offloading workload dataset.  Those quantities are generated later
by ``run_berlin_experiment.py`` on top of the measured trace.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd


CELLULAR_REQUIRED_HINTS = {
    "timestamp/index", "device", "Latitude", "Longitude", "speed_kmh",
    "PCell_RSRP_max", "PCell_RSRQ_max", "PCell_RSSI_max", "PCell_SNR_1/2",
    "PCell_Cell_ID/Identity", "direction", "measured_qos", "datarate", "ping_ms",
}
SIDELINK_REQUIRED_HINTS = {
    "timestamp/index", "Source", "Destination", "SNR", "RSRP", "RSSI",
    "distance", "Packet_error_ratio", "Received Packets",
}


def _read_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() in {".csv", ".txt"}:
        return pd.read_csv(path)
    raise ValueError(f"Unsupported input type {path.suffix}; use parquet or csv")


def _timestamp_series(df: pd.DataFrame) -> pd.Series:
    """Return a timestamp series even when timestamp is a DatetimeIndex."""
    if isinstance(df.index, pd.DatetimeIndex):
        return pd.Series(df.index, index=df.index)
    for c in ["timestamp", "time", "time_epoch", "ts", "ts_gps"]:
        if c in df.columns:
            return pd.to_datetime(df[c], errors="coerce")
    return pd.Series(pd.date_range("2000-01-01", periods=len(df), freq="s"), index=df.index)


def _num(s: pd.Series, default: float = np.nan) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(default)


def _first_existing(df: pd.DataFrame, candidates: Iterable[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _mode_or_first(s: pd.Series):
    s = s.dropna()
    if s.empty:
        return np.nan
    m = s.mode(dropna=True)
    return m.iloc[0] if len(m) else s.iloc[0]


def _max_numeric(df: pd.DataFrame, cols: list[str], default: float = np.nan) -> pd.Series:
    real = [c for c in cols if c in df.columns]
    if not real:
        return pd.Series(default, index=df.index, dtype=float)
    return df[real].apply(pd.to_numeric, errors="coerce").max(axis=1).fillna(default)


def _mean_numeric(df: pd.DataFrame, cols: list[str], default: float = np.nan) -> pd.Series:
    real = [c for c in cols if c in df.columns]
    if not real:
        return pd.Series(default, index=df.index, dtype=float)
    return df[real].apply(pd.to_numeric, errors="coerce").mean(axis=1).fillna(default)


def _latlon_to_xy(lat: pd.Series, lon: pd.Series) -> tuple[pd.Series, pd.Series]:
    valid = lat.notna() & lon.notna()
    if valid.any():
        lat0 = float(lat[valid].iloc[0])
        lon0 = float(lon[valid].iloc[0])
    else:
        lat0, lon0 = 52.5, 13.4
    r = 6371000.0
    x = np.deg2rad(lon - lon0) * r * math.cos(math.radians(lat0))
    y = np.deg2rad(lat - lat0) * r
    return pd.Series(x, index=lat.index), pd.Series(y, index=lat.index)


def _rate_bps_to_MBps(s: pd.Series) -> pd.Series:
    vals = _num(s)
    # Berlin V2X datarate is in bit/s in the released merged dataframe.
    return (vals / 8e6).clip(lower=0.02)


def _snr_to_MBps(snr_db: pd.Series, bandwidth_mhz: pd.Series | float = 10.0, efficiency: float = 0.7) -> pd.Series:
    snr = _num(snr_db, 5.0)
    if isinstance(bandwidth_mhz, pd.Series):
        bw = _num(bandwidth_mhz, 10.0).clip(lower=1.0, upper=100.0)
    else:
        bw = pd.Series(float(bandwidth_mhz), index=snr.index)
    mbps = efficiency * bw * np.log2(1.0 + np.power(10.0, snr / 10.0))
    return (mbps / 8.0).clip(lower=0.02)


def _to_numeric_bandwidth(s: pd.Series, default: float = 10.0) -> pd.Series:
    if s is None:
        return pd.Series(default)
    return pd.to_numeric(s.astype(str).str.extract(r"([0-9.]+)", expand=False), errors="coerce").fillna(default)


def _aggregate_directional_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate cellular rows to one row per timestamp/device/operator.

    Berlin V2X stores downlink/uplink datarate and delay rows in long form.  The
    manuscript simulator requires both uplink and downlink rates per controller
    slot, so we pivot the measured datarate according to the ``direction`` field.
    """
    d = df.copy()
    ts = _timestamp_series(d)
    d["timestamp_dt"] = pd.to_datetime(ts.values, errors="coerce")
    # Use one-second controller slots, matching the merged dataframe resolution.
    try:
        d["timestamp_slot"] = d["timestamp_dt"].dt.floor("s")
    except Exception:
        d["timestamp_slot"] = pd.to_datetime(d["timestamp_dt"]).dt.floor("s")

    d["device"] = d.get("device", pd.Series("veh0", index=d.index)).astype(str)
    d["operator"] = d.get("operator", pd.Series(0, index=d.index)).astype(str)
    d["device_key"] = d["device"] + "_op" + d["operator"]
    d["time_s"] = (d["timestamp_slot"] - d["timestamp_slot"].min()).dt.total_seconds()

    # Base measured quantities.
    d["lat"] = _num(d.get("Latitude", pd.Series(np.nan, index=d.index)))
    d["lon"] = _num(d.get("Longitude", pd.Series(np.nan, index=d.index)))
    d["speed_mps_raw"] = _num(d.get("speed_kmh", pd.Series(np.nan, index=d.index))) / 3.6
    d["heading_deg"] = _num(d.get("COG", pd.Series(np.nan, index=d.index)))
    d["rsrp_serving_dBm"] = _max_numeric(d, ["PCell_RSRP_max", "PCell_RSRP_1", "PCell_RSRP_2"], -95.0)
    d["rsrq_dB"] = _max_numeric(d, ["PCell_RSRQ_max", "PCell_RSRQ_1", "PCell_RSRQ_2"], np.nan)
    d["rssi_dBm"] = _max_numeric(d, ["PCell_RSSI_max", "PCell_RSSI_1", "PCell_RSSI_2"], np.nan)
    d["sinr_dB"] = _mean_numeric(d, ["PCell_SNR_1", "PCell_SNR_2"], 5.0)
    d["s_cell_rsrp_dBm"] = _max_numeric(d, ["SCell_RSRP_max", "SCell_RSRP_1", "SCell_RSRP_2"], np.nan)
    d["serving_ap"] = _num(d.get("PCell_Cell_Identity", d.get("PCell_Cell_ID", pd.Series(np.nan, index=d.index))))
    d["neighbor_ap_meas"] = _num(d.get("SCell_Cell_Identity", d.get("SCell_Cell_ID", pd.Series(np.nan, index=d.index))))
    bw_dl_col = _first_existing(d, ["PCell_Downlink_bandwidth_MHz", "PCell_Downlink_bandwidth"])
    bw_ul_col = _first_existing(d, ["PCell_Uplink_bandwidth_MHz", "PCell_Uplink_bandwidth"])
    d["dl_bw_mhz"] = _to_numeric_bandwidth(d[bw_dl_col], 10.0) if bw_dl_col else 10.0
    d["ul_bw_mhz"] = _to_numeric_bandwidth(d[bw_ul_col], 10.0) if bw_ul_col else 10.0

    d["datarate_MBps"] = _rate_bps_to_MBps(d.get("datarate", pd.Series(np.nan, index=d.index)))
    qos = d.get("measured_qos", pd.Series("", index=d.index)).astype(str).str.lower()
    direction = d.get("direction", pd.Series("", index=d.index)).astype(str).str.lower()
    d["downlink_rate_sample"] = np.where((qos == "datarate") & direction.str.contains("down"), d["datarate_MBps"], np.nan)
    d["uplink_rate_sample"] = np.where((qos == "datarate") & direction.str.contains("up"), d["datarate_MBps"], np.nan)
    d["ping_sample_ms"] = _num(d.get("ping_ms", pd.Series(np.nan, index=d.index)))
    d.loc[qos.ne("delay") & d["ping_sample_ms"].isna(), "ping_sample_ms"] = np.nan

    gcols = ["timestamp_slot", "device_key"]
    agg = d.groupby(gcols, as_index=False).agg(
        time_s=("time_s", "first"),
        device=("device", "first"),
        operator=("operator", "first"),
        lat=("lat", "mean"),
        lon=("lon", "mean"),
        speed_mps=("speed_mps_raw", "mean"),
        heading_deg=("heading_deg", "mean"),
        serving_ap=("serving_ap", "first"),
        neighbor_ap_meas=("neighbor_ap_meas", "first"),
        rsrp_serving_dBm=("rsrp_serving_dBm", "mean"),
        rsrq_dB=("rsrq_dB", "mean"),
        rssi_dBm=("rssi_dBm", "mean"),
        sinr_dB=("sinr_dB", "mean"),
        rsrp_neighbor_meas_dBm=("s_cell_rsrp_dBm", "mean"),
        downlink_MBps=("downlink_rate_sample", "mean"),
        uplink_MBps=("uplink_rate_sample", "mean"),
        ping_ms=("ping_sample_ms", "mean"),
        dl_bw_mhz=("dl_bw_mhz", "mean"),
        ul_bw_mhz=("ul_bw_mhz", "mean"),
    )
    # Fill missing rates using same-device temporal interpolation and SNR fallback.
    agg = agg.sort_values(["device_key", "time_s"]).reset_index(drop=True)
    for col in ["downlink_MBps", "uplink_MBps", "ping_ms", "speed_mps", "sinr_dB"]:
        agg[col] = agg.groupby("device_key")[col].ffill().bfill()
    agg["downlink_MBps"] = agg["downlink_MBps"].fillna(_snr_to_MBps(agg["sinr_dB"], agg["dl_bw_mhz"], 0.75))
    agg["uplink_MBps"] = agg["uplink_MBps"].fillna(_snr_to_MBps(agg["sinr_dB"], agg["ul_bw_mhz"], 0.55))
    agg["downlink_MBps"] = agg["downlink_MBps"].clip(lower=0.05, upper=80.0)
    agg["uplink_MBps"] = agg["uplink_MBps"].clip(lower=0.05, upper=80.0)
    agg["ping_ms"] = agg["ping_ms"].clip(lower=0.0, upper=2000.0)
    agg["speed_mps"] = agg["speed_mps"].fillna(0.0).clip(lower=0.0, upper=45.0)
    return agg


def _prepare_sidelink(path: Optional[Path], time_zero: pd.Timestamp | None = None) -> Optional[pd.DataFrame]:
    if path is None or not Path(path).exists():
        return None
    sl = _read_parquet(Path(path)).copy()
    if sl.empty:
        return None
    ts = _timestamp_series(sl)
    sl["timestamp_dt"] = pd.to_datetime(ts.values, errors="coerce")
    sl["timestamp_slot"] = sl["timestamp_dt"].dt.floor("s")
    sl["device"] = "pc" + _num(sl.get("Source", pd.Series(np.nan, index=sl.index))).astype("Int64").astype(str)
    sl["sidelink_snr_dB"] = _num(sl.get("SNR", pd.Series(np.nan, index=sl.index)))
    sl["sidelink_rsrp_dBm"] = _num(sl.get("RSRP", pd.Series(np.nan, index=sl.index)))
    sl["sidelink_rssi_dBm"] = _num(sl.get("RSSI", pd.Series(np.nan, index=sl.index)))
    sl["sidelink_distance_m"] = _num(sl.get("distance", pd.Series(np.nan, index=sl.index))).clip(lower=0.0, upper=500.0)
    per = _num(sl.get("Packet_error_ratio", pd.Series(np.nan, index=sl.index)))
    # A few rows in the release contain small negative PER values after aggregation;
    # clip them to the physical range.
    sl["sidelink_per"] = per.clip(lower=0.0, upper=1.0)
    sl["sidelink_received_packets"] = _num(sl.get("Received Packets", pd.Series(np.nan, index=sl.index)))
    g = sl.groupby(["timestamp_slot", "device"], as_index=False).agg(
        sidelink_snr_dB=("sidelink_snr_dB", "mean"),
        sidelink_rsrp_dBm=("sidelink_rsrp_dBm", "mean"),
        sidelink_rssi_dBm=("sidelink_rssi_dBm", "mean"),
        sidelink_distance_m=("sidelink_distance_m", "mean"),
        sidelink_per=("sidelink_per", "mean"),
        sidelink_received_packets=("sidelink_received_packets", "mean"),
    )
    return g


def _add_handover_proxy(out: pd.DataFrame) -> pd.DataFrame:
    out = out.sort_values(["device_key", "time_s"]).reset_index(drop=True)
    next_ho = np.full(len(out), np.nan)
    next_cell = np.full(len(out), np.nan)
    for _, idx in out.groupby("device_key").groups.items():
        ids = np.array(list(idx))
        cells = out.loc[ids, "serving_ap"].ffill().bfill().to_numpy()
        times = out.loc[ids, "time_s"].to_numpy(dtype=float)
        n = len(ids)
        if n == 0:
            continue
        # Segment runs of the same serving cell.
        starts = [0]
        for i in range(1, n):
            if not (cells[i] == cells[i - 1]):
                starts.append(i)
        starts.append(n)
        for s, e in zip(starts[:-1], starts[1:]):
            if e < n:
                change_t = times[e]
                change_cell = cells[e]
                for local_i in range(s, e):
                    next_ho[ids[local_i]] = max(change_t - times[local_i], 0.0)
                    next_cell[ids[local_i]] = change_cell
    speed = out["speed_mps"].fillna(0.0).clip(lower=0.5)
    fallback = np.clip(80.0 / speed, 2.0, 45.0)
    out["next_ho_s"] = pd.Series(next_ho).fillna(fallback).clip(lower=0.05, upper=60.0)
    out["neighbor_ap"] = pd.Series(next_cell).fillna(out["neighbor_ap_meas"]).fillna(out["serving_ap"]).astype(float)
    out["distance_to_boundary_m"] = (out["next_ho_s"] * speed).clip(lower=1.0, upper=250.0)
    # Use measured secondary-cell RSRP when available; otherwise approximate from boundary distance.
    approx_nei = out["rsrp_serving_dBm"] - np.clip(out["distance_to_boundary_m"] / 15.0, 0.5, 14.0)
    out["rsrp_neighbor_dBm"] = out["rsrp_neighbor_meas_dBm"].where(out["rsrp_neighbor_meas_dBm"].notna(), approx_nei)
    return out


def convert_official_berlin_v2x(cellular_path: Path, output_path: Path, sidelink_path: Optional[Path] = None, max_rows: int | None = None) -> pd.DataFrame:
    raw = _read_parquet(cellular_path)
    if max_rows is not None and len(raw) > max_rows:
        raw = raw.iloc[:max_rows].copy()
    out = _aggregate_directional_rates(raw)
    # Coordinates.
    out["x_m"], out["y_m"] = _latlon_to_xy(out["lat"], out["lon"])
    out = _add_handover_proxy(out)
    # Merge optional sidelink context.
    sl = _prepare_sidelink(sidelink_path) if sidelink_path else None
    if sl is not None and not sl.empty:
        out = out.merge(sl, how="left", on=["timestamp_slot", "device"])
    for col, default in [
        ("sidelink_snr_dB", np.nan),
        ("sidelink_rsrp_dBm", np.nan),
        ("sidelink_rssi_dBm", np.nan),
        ("sidelink_distance_m", np.nan),
        ("sidelink_per", 0.0),
        ("sidelink_received_packets", np.nan),
    ]:
        if col not in out.columns:
            out[col] = default
        # Fill only PER with zero; keep other sidelink columns NaN if not observed.
        if col == "sidelink_per":
            out[col] = out[col].fillna(0.0).clip(lower=0.0, upper=1.0)

    out["source"] = np.where(out["sidelink_per"].notna(), "BerlinV2X_cellular+sidelink", "BerlinV2X_cellular")
    # Drop rows without core mobility/rate values.
    keep = [
        "time_s", "device_key", "device", "operator", "lat", "lon", "x_m", "y_m",
        "speed_mps", "heading_deg", "serving_ap", "neighbor_ap", "distance_to_boundary_m",
        "rsrp_serving_dBm", "rsrp_neighbor_dBm", "rsrq_dB", "rssi_dBm", "sinr_dB",
        "uplink_MBps", "downlink_MBps", "ping_ms", "next_ho_s",
        "sidelink_snr_dB", "sidelink_rsrp_dBm", "sidelink_rssi_dBm", "sidelink_distance_m",
        "sidelink_per", "sidelink_received_packets", "source",
    ]
    out = out[keep]
    out = out.dropna(subset=["time_s", "x_m", "y_m", "speed_mps", "uplink_MBps", "downlink_MBps"])
    out = out[out["speed_mps"].ge(0.0)].reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)

    report = {
        "cellular_input": str(cellular_path),
        "sidelink_input": str(sidelink_path) if sidelink_path else None,
        "output": str(output_path),
        "rows": int(len(out)),
        "devices": sorted(map(str, out["device_key"].dropna().unique().tolist()))[:20],
        "speed_mps_summary": out["speed_mps"].describe().to_dict(),
        "downlink_MBps_summary": out["downlink_MBps"].describe().to_dict(),
        "uplink_MBps_summary": out["uplink_MBps"].describe().to_dict(),
        "handover_proxy_s_summary": out["next_ho_s"].describe().to_dict(),
        "sidelink_matched_rows": int(out["sidelink_snr_dB"].notna().sum()),
        "sidelink_per_summary": out["sidelink_per"].describe().to_dict(),
        "schema": keep,
        "notes": [
            "Throughput is pivoted from Berlin V2X datarate rows by direction.",
            "Handover time is a controller-side proxy from next serving-cell transition; no full A3 log is claimed.",
            "Sidelink fields are used as contextual V2X radio quality/loss measurements, not as MEC task data.",
        ],
    }
    output_path.with_suffix(".mapping.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert official Berlin V2X cellular/sidelink data into the paper trace schema.")
    ap.add_argument("--input", "--cellular", dest="cellular", required=True, help="Path to cellular_dataframe.parquet")
    ap.add_argument("--sidelink", default=None, help="Optional path to sidelink_dataframe.parquet")
    ap.add_argument("--output", required=True, help="Output CSV trace path")
    ap.add_argument("--max-rows", type=int, default=None, help="Optional limit for quick tests")
    args = ap.parse_args()
    df = convert_official_berlin_v2x(Path(args.cellular), Path(args.output), Path(args.sidelink) if args.sidelink else None, args.max_rows)
    print(f"Converted official Berlin V2X trace: {len(df)} rows -> {args.output}")
    print(df[["time_s", "device", "speed_mps", "rsrp_serving_dBm", "sinr_dB", "uplink_MBps", "downlink_MBps", "next_ho_s", "sidelink_per"]].head().to_string(index=False))


if __name__ == "__main__":
    main()
