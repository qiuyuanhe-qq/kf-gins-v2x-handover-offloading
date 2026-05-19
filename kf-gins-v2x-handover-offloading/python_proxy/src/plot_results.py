from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd
from make_combined_figure import create as create_combined_v15

MAIN_LABELS = {
    "nearest_rtt": "Delay-Only",
    "expected_cost": "Expected-Cost",
    "risk_no_cov": "Mean-Risk (No Covariance)",
    "kfgins_risk": "Full KF-GINS",
}

ABLATION_LABELS = {
    "deadline_only": "Deadline-Only",
    "ho_guard": "HO Guard",
    "ccrm": "CCRM",
    "full_kfgins": "Full KF-GINS",
}

LINE_STYLES = {
    "nearest_rtt": "-",
    "expected_cost": "--",
    "risk_no_cov": "-.",
    "kfgins_risk": ":",
    "deadline_only": "-",
    "ho_guard": "--",
    "ccrm": "-.",
    "full_kfgins": ":",
}

COLORS = {
    'nearest_rtt': '#1f77b4',
    'expected_cost': '#ff7f0e',
    'risk_no_cov': '#2ca02c',
    'kfgins_risk': '#d62728',
    'deadline_only': '#1f77b4',
    'ho_guard': '#ff7f0e',
    'ccrm': '#2ca02c',
    'full_kfgins': '#d62728',
}

MARKERS = {
    "nearest_rtt": "o",
    "expected_cost": "s",
    "risk_no_cov": "^",
    "kfgins_risk": "D",
    "deadline_only": "o",
    "ho_guard": "s",
    "ccrm": "^",
    "full_kfgins": "D",
}


def ci95(x: pd.Series) -> float:
    return 0.0 if len(x) <= 1 else float(1.96 * x.std(ddof=1) / (len(x) ** 0.5))


def aggregate(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    return df.groupby(group_cols, as_index=False).agg(
        mean_success=("success_ratio", "mean"),
        ci_success=("success_ratio", ci95),
        mean_p95=("p95_effective_latency", "mean"),
        ci_p95=("p95_effective_latency", ci95),
        mean_waste=("wasted_offloading_ratio", "mean"),
        ci_waste=("wasted_offloading_ratio", ci95),
        mean_ho=("handover_failure_ratio", "mean"),
        ci_ho=("handover_failure_ratio", ci95),
        mean_offload=("offload_attempt_ratio", "mean"),
        ci_offload=("offload_attempt_ratio", ci95),
    )


def plot_by_speed(g: pd.DataFrame, labels: dict[str, str], mean_col: str, ci_col: str, ylabel: str, outfile: Path) -> None:
    plt.figure(figsize=(3.45, 2.55))
    for alg, label in labels.items():
        d = g[g.algorithm.eq(alg)].sort_values("speed")
        if d.empty:
            continue
        plt.errorbar(
            d.speed, d[mean_col], yerr=d[ci_col],
            marker=MARKERS.get(alg, "o"),
            linestyle=LINE_STYLES.get(alg, "-"),
            color=COLORS.get(alg),
            capsize=2, linewidth=1.2, label=label
        )
    plt.xlabel("Vehicle Speed (m/s)")
    plt.ylabel(ylabel)
    plt.grid(True, linestyle=":", linewidth=0.6)
    if "failure ratio" in ylabel.lower() or "offloading ratio" in ylabel.lower():
        bottom, top = plt.ylim()
        plt.ylim(bottom=0.0, top=max(top, 0.01))
    plt.tight_layout()
    plt.savefig(outfile, dpi=600)
    plt.savefig(outfile.with_suffix(".pdf"))
    plt.close()


def plot_by_value(g: pd.DataFrame, x_col: str, mean_col: str, ci_col: str, xlabel: str, ylabel: str, outfile: Path) -> None:
    plt.figure(figsize=(3.45, 2.55))
    d = g.sort_values(x_col)
    plt.errorbar(
        d[x_col], d[mean_col], yerr=d[ci_col],
        marker=MARKERS.get("full_kfgins", "o"),
        linestyle=LINE_STYLES.get("full_kfgins", "-"),
        color=COLORS.get("full_kfgins"),
        capsize=2, linewidth=1.2, label="Full KF-GINS"
    )
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, linestyle=":", linewidth=0.6)
    if "failure ratio" in ylabel.lower() or "offloading ratio" in ylabel.lower():
        bottom, top = plt.ylim()
        plt.ylim(bottom=0.0, top=max(top, 0.01))
    plt.tight_layout()
    plt.savefig(outfile, dpi=600)
    plt.savefig(outfile.with_suffix(".pdf"))
    plt.close()


def write_legend(labels: dict[str, str], outfile: Path) -> None:
    fig = plt.figure(figsize=(6.9, 0.30))
    ax = fig.add_subplot(111)
    handles = []
    for alg, label in labels.items():
        h, = ax.plot(
            [], [],
            marker=MARKERS.get(alg, "o"),
            linestyle=LINE_STYLES.get(alg, "-"),
            linewidth=1.2,
            label=label,
        )
        handles.append(h)
    ax.legend(handles=handles, labels=list(labels.values()), loc="center", ncol=len(labels), fontsize=7.2, frameon=False)
    ax.axis("off")
    fig.tight_layout(pad=0.0)
    fig.savefig(outfile, dpi=600, bbox_inches="tight", pad_inches=0.01)
    fig.savefig(outfile.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)




def create_combined_figure(df: pd.DataFrame, sens: pd.DataFrame, out: Path, sigma: float, speed: float) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(7.1, 6.2))
    fig.subplots_adjust(left=0.07, right=0.995, top=0.90, bottom=0.11, wspace=0.42, hspace=0.55)

    def _plot_group(ax, g: pd.DataFrame, labels: dict[str, str], xcol: str, mean_col: str, ci_col: str, xlabel: str, ylabel: str) -> None:
        for alg, label in labels.items():
            d = g[g.algorithm.eq(alg)].sort_values(xcol)
            if d.empty:
                continue
            ax.errorbar(
                d[xcol], d[mean_col], yerr=d[ci_col],
                marker=MARKERS.get(alg, 'o'), linestyle=LINE_STYLES.get(alg, '-'),
                color=COLORS.get(alg), capsize=1.8, linewidth=1.1, label=label
            )
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle=':', linewidth=0.5)
        if 'failure ratio' in ylabel.lower() or 'offloading ratio' in ylabel.lower():
            bottom, top = ax.get_ylim()
            ax.set_ylim(bottom=0.0, top=max(top, 0.01))

    def _plot_single(ax, g: pd.DataFrame, xcol: str, mean_col: str, ci_col: str, xlabel: str, ylabel: str) -> None:
        d = g.sort_values(xcol)
        ax.errorbar(d[xcol], d[mean_col], yerr=d[ci_col], marker='D', linestyle=':', capsize=1.8, linewidth=1.1)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle=':', linewidth=0.5)
        if 'failure ratio' in ylabel.lower() or 'offloading ratio' in ylabel.lower():
            bottom, top = ax.get_ylim()
            ax.set_ylim(bottom=0.0, top=max(top, 0.01))

    g_main = aggregate(df[df.sigma.eq(sigma) & df.algorithm.isin(MAIN_LABELS)], ['algorithm', 'speed'])
    _plot_group(axes[0,0], g_main, MAIN_LABELS, 'speed', 'mean_success', 'ci_success', 'Vehicle Speed (m/s)', 'Task Success Ratio')
    _plot_group(axes[0,1], g_main, MAIN_LABELS, 'speed', 'mean_p95', 'ci_p95', 'Vehicle Speed (m/s)', 'Effective p95 Latency (s)')
    _plot_group(axes[1,0], g_main, MAIN_LABELS, 'speed', 'mean_waste', 'ci_waste', 'Vehicle Speed (m/s)', 'Wasted Offloading Ratio')
    _plot_group(axes[1,1], g_main, MAIN_LABELS, 'speed', 'mean_ho', 'ci_ho', 'Vehicle Speed (m/s)', 'HO-Induced Failure Ratio')

    g_ab = aggregate(df[df.sigma.eq(sigma) & df.algorithm.isin(ABLATION_LABELS)], ['algorithm', 'speed'])
    _plot_group(axes[0,2], g_ab, ABLATION_LABELS, 'speed', 'mean_success', 'ci_success', 'Vehicle Speed (m/s)', 'Task Success Ratio')
    _plot_group(axes[1,2], g_ab, ABLATION_LABELS, 'speed', 'mean_ho', 'ci_ho', 'Vehicle Speed (m/s)', 'HO-Induced Failure Ratio')

    gnss_values = sorted(float(x) for x in df['sigma'].dropna().unique())
    g_gnss = aggregate(df[df.speed.eq(speed) & df.algorithm.isin(ABLATION_LABELS) & df.sigma.isin(gnss_values)], ['algorithm', 'sigma'])
    offsets = {'deadline_only': -0.18, 'ho_guard': -0.06, 'ccrm': 0.06, 'full_kfgins': 0.18}
    ax = axes[2,0]
    for alg in ABLATION_LABELS:
        d = g_gnss[g_gnss.algorithm.eq(alg)].sort_values('sigma')
        if d.empty:
            continue
        x = d.sigma.astype(float) + offsets.get(alg, 0.0)
        ax.errorbar(x, d.mean_success, yerr=d.ci_success, marker=MARKERS.get(alg, 'o'), linestyle=LINE_STYLES.get(alg, '-'), capsize=1.8, linewidth=1.1)
    ax.set_xlabel('GNSS Positioning Noise $\\sigma_{\\mathrm{GNSS}}$ (m)')
    ax.set_ylabel('Task Success Ratio')
    ax.set_xticks(gnss_values)
    ax.set_xticklabels([str(v).rstrip('0').rstrip('.') for v in gnss_values])
    ax.grid(True, linestyle=':', linewidth=0.5)

    eps = aggregate(sens[sens.sensitivity.eq('epsilon')], ['sensitivity_value'])
    _plot_single(axes[2,1], eps, 'sensitivity_value', 'mean_ho', 'ci_ho', r'Risk Tolerance $\epsilon$', 'HO-Induced Failure Ratio')
    rho = aggregate(sens[sens.sensitivity.eq('queue_load')], ['sensitivity_value'])
    _plot_single(axes[2,2], rho, 'sensitivity_value', 'mean_p95', 'ci_p95', r'MEC Queue Load $\rho$', 'Effective p95 Latency (s)')

    for idx, ax in enumerate(axes.ravel()):
        ax.text(0.02, 0.96, f"({chr(97+idx)})", transform=ax.transAxes, va='top', ha='left', fontsize=8)

    handles_main = [plt.Line2D([], [], marker=MARKERS[k], linestyle=LINE_STYLES[k], linewidth=1.1, label=v) for k, v in MAIN_LABELS.items()]
    handles_ab = [plt.Line2D([], [], marker=MARKERS[k], linestyle=LINE_STYLES[k], linewidth=1.1, label=v) for k, v in ABLATION_LABELS.items()]
    fig.legend(handles=handles_main, labels=list(MAIN_LABELS.values()), loc='upper left', bbox_to_anchor=(0.07, 0.985), ncol=2, frameon=False, title='Main Comparison')
    fig.legend(handles=handles_ab, labels=list(ABLATION_LABELS.values()), loc='upper right', bbox_to_anchor=(0.995, 0.985), ncol=2, frameon=False, title='Ablation')
    fig.savefig(out / 'Fig2_combined_performance_robustness.png', dpi=600)
    fig.savefig((out / 'Fig2_combined_performance_robustness.png').with_suffix('.pdf'))
    plt.close(fig)

def main() -> None:
    p = argparse.ArgumentParser(description="Plot manuscript figures from the proxy-simulation CSV files.")
    p.add_argument("--summary", default="results/csv/summary.csv")
    p.add_argument("--sensitivity", default="results/csv/sensitivity.csv")
    p.add_argument("--out", default="results/figs")
    p.add_argument("--sigma", type=float, default=12.0)
    p.add_argument("--speed", type=float, default=30.0)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.summary)

    main = df[df.sigma.eq(args.sigma) & df.algorithm.isin(MAIN_LABELS)]
    g_main = aggregate(main, ["algorithm", "speed"])
    plot_by_speed(g_main, MAIN_LABELS, "mean_success", "ci_success", "Task Success Ratio", out / "Fig2a_task_success.png")
    plot_by_speed(g_main, MAIN_LABELS, "mean_p95", "ci_p95", "Effective p95 Latency (s)", out / "Fig2b_p95_latency.png")
    plot_by_speed(g_main, MAIN_LABELS, "mean_waste", "ci_waste", "Wasted Offloading Ratio", out / "Fig2c_wasted_offloading.png")
    plot_by_speed(g_main, MAIN_LABELS, "mean_ho", "ci_ho", "HO-Induced Failure Ratio", out / "Fig2d_ho_failure.png")
    write_legend(MAIN_LABELS, out / "Fig2_legend.png")

    ab = df[df.sigma.eq(args.sigma) & df.algorithm.isin(ABLATION_LABELS)]
    g_ab = aggregate(ab, ["algorithm", "speed"])
    plot_by_speed(g_ab, ABLATION_LABELS, "mean_success", "ci_success", "Task Success Ratio", out / "Fig3a_success_ablation.png")
    plot_by_speed(g_ab, ABLATION_LABELS, "mean_ho", "ci_ho", "HO-Induced Failure Ratio", out / "Fig3b_failure_ablation.png")
    write_legend(ABLATION_LABELS, out / "Fig3_legend.png")

    # Fig. 3(c): keep x-ticks exactly aligned with the configured GNSS values.
    # Small per-policy offsets are applied only for visual separation when curves overlap.
    gnss_values = sorted(float(x) for x in df["sigma"].dropna().unique())
    gnss = df[df.speed.eq(args.speed) & df.algorithm.isin(ABLATION_LABELS) & df.sigma.isin(gnss_values)]
    g_gnss = aggregate(gnss, ["algorithm", "sigma"])
    plt.figure(figsize=(3.45, 2.55))
    offsets = {
        "deadline_only": -0.18,
        "ho_guard": -0.06,
        "ccrm": 0.06,
        "full_kfgins": 0.18,
    }
    for alg, label in ABLATION_LABELS.items():
        d = g_gnss[g_gnss.algorithm.eq(alg)].sort_values("sigma")
        if d.empty:
            continue
        x = d.sigma.astype(float) + offsets.get(alg, 0.0)
        plt.errorbar(
            x, d.mean_success, yerr=d.ci_success,
            marker=MARKERS.get(alg, "o"),
            linestyle=LINE_STYLES.get(alg, "-"),
            color=COLORS.get(alg),
            capsize=2, linewidth=1.2, label=label,
            markerfacecolor="white" if alg == "ho_guard" else None,
            markeredgewidth=1.0,
            zorder=4 if alg in {"ho_guard", "full_kfgins"} else 3,
        )
    plt.xticks(gnss_values, [str(v).rstrip("0").rstrip(".") for v in gnss_values])
    if gnss_values:
        plt.xlim(min(gnss_values) - 0.8, max(gnss_values) + 0.8)
    plt.xlabel("GNSS Positioning Noise $\\sigma_{\\mathrm{GNSS}}$ (m)")
    plt.ylabel("Task Success Ratio")
    plt.grid(True, linestyle=":", linewidth=0.6)
    plt.tight_layout()
    plt.savefig(out / "Fig3c_gnss_noise.png", dpi=600)
    plt.savefig(out / "Fig3c_gnss_noise.pdf")
    plt.close()

    sens_path = Path(args.sensitivity)
    if sens_path.exists():
        sens = pd.read_csv(sens_path)
        eps = aggregate(sens[sens.sensitivity.eq("epsilon")], ["sensitivity_value"])
        plot_by_value(eps, "sensitivity_value", "mean_ho", "ci_ho", r"Risk Tolerance $\epsilon$", "HO-Induced Failure Ratio", out / "Fig3d_risk_tolerance.png")
        rho = aggregate(sens[sens.sensitivity.eq("queue_load")], ["sensitivity_value"])
        plot_by_value(rho, "sensitivity_value", "mean_p95", "ci_p95", r"MEC Queue Load $\rho$", "Effective p95 Latency (s)", out / "Fig3e_queue_load.png")

    if sens_path.exists():
        create_combined_v15(Path(args.summary), Path(args.sensitivity), out, args.sigma, args.speed)

    print(f"Wrote manuscript figures to {out}")


if __name__ == "__main__":
    main()
