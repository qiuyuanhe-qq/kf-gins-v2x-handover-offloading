from __future__ import annotations
from pathlib import Path
import argparse
import matplotlib.pyplot as plt
import pandas as pd

MAIN_LABELS = {
    'nearest_rtt': 'Delay-Only',
    'expected_cost': 'Expected-Cost',
    'risk_no_cov': 'Mean-Risk (No Covariance)',
    'kfgins_risk': 'Full KF-GINS',
}
ABL_LABELS = {
    'deadline_only': 'Deadline-Only',
    'ho_guard': 'HO Guard',
    'ccrm': 'CCRM',
    'full_kfgins': 'Full KF-GINS',
}
LINE_STYLES = {'nearest_rtt':'-','expected_cost':'--','risk_no_cov':'-.','kfgins_risk':':','deadline_only':'-','ho_guard':'--','ccrm':'-.','full_kfgins':':'}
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

MARKERS = {'nearest_rtt':'o','expected_cost':'s','risk_no_cov':'^','kfgins_risk':'D','deadline_only':'o','ho_guard':'s','ccrm':'^','full_kfgins':'D'}

plt.rcParams.update({'font.size':7,'axes.labelsize':7,'xtick.labelsize':6.6,'ytick.labelsize':6.6,'legend.fontsize':6.2,'lines.linewidth':1.0})

def ci95(x: pd.Series) -> float:
    return 0.0 if len(x) <= 1 else float(1.96 * x.std(ddof=1) / (len(x)**0.5))

def agg(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df.groupby(cols, as_index=False).agg(
        mean_success=('success_ratio','mean'), ci_success=('success_ratio', ci95),
        mean_p95=('p95_effective_latency','mean'), ci_p95=('p95_effective_latency', ci95),
        mean_waste=('wasted_offloading_ratio','mean'), ci_waste=('wasted_offloading_ratio', ci95),
        mean_ho=('handover_failure_ratio','mean'), ci_ho=('handover_failure_ratio', ci95),
    )

def plot_group(ax, g, labels, xcol, mean_col, ci_col, xlabel, ylabel):
    for alg, lab in labels.items():
        d = g[g.algorithm.eq(alg)].sort_values(xcol)
        if d.empty: continue
        ax.errorbar(d[xcol], d[mean_col], yerr=d[ci_col], marker=MARKERS[alg], linestyle=LINE_STYLES[alg], color=COLORS[alg], capsize=1.6, label=lab)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.grid(True, linestyle=':', linewidth=0.45)
    if 'Failure Ratio' in ylabel or 'Offloading Ratio' in ylabel:
        lo, hi = ax.get_ylim(); ax.set_ylim(0.0, max(hi,0.01))

def plot_single(ax, g, xcol, mean_col, ci_col, xlabel, ylabel):
    d = g.sort_values(xcol)
    ax.errorbar(d[xcol], d[mean_col], yerr=d[ci_col], marker='D', linestyle=':', color=COLORS['full_kfgins'], capsize=1.6)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.grid(True, linestyle=':', linewidth=0.45)
    if 'Failure Ratio' in ylabel or 'Offloading Ratio' in ylabel:
        lo, hi = ax.get_ylim(); ax.set_ylim(0.0, max(hi,0.01))

def create(summary: Path, sensitivity: Path, outdir: Path, sigma: float = 12.0, speed: float = 30.0):
    outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(summary); sens = pd.read_csv(sensitivity)
    fig, ax = plt.subplots(3,3, figsize=(7.15,5.55))
    fig.subplots_adjust(left=0.07, right=0.995, top=0.875, bottom=0.10, wspace=0.42, hspace=0.55)
    gm = agg(df[df.sigma.eq(sigma) & df.algorithm.isin(MAIN_LABELS)], ['algorithm','speed'])
    # (a)-(d) main comparison
    plot_group(ax[0,0], gm, MAIN_LABELS, 'speed','mean_success','ci_success','Vehicle Speed (m/s)','Task Success Ratio')
    plot_group(ax[0,1], gm, MAIN_LABELS, 'speed','mean_p95','ci_p95','Vehicle Speed (m/s)','Effective p95 Latency (s)')
    plot_group(ax[0,2], gm, MAIN_LABELS, 'speed','mean_waste','ci_waste','Vehicle Speed (m/s)','Wasted Offloading Ratio')
    plot_group(ax[1,0], gm, MAIN_LABELS, 'speed','mean_ho','ci_ho','Vehicle Speed (m/s)','HO-Induced Failure Ratio')
    # (e)-(f) ablation
    ga = agg(df[df.sigma.eq(sigma) & df.algorithm.isin(ABL_LABELS)], ['algorithm','speed'])
    plot_group(ax[1,1], ga, ABL_LABELS, 'speed','mean_success','ci_success','Vehicle Speed (m/s)','Task Success Ratio')
    plot_group(ax[1,2], ga, ABL_LABELS, 'speed','mean_ho','ci_ho','Vehicle Speed (m/s)','HO-Induced Failure Ratio')
    # (g) GNSS sensitivity
    gnss_values = sorted(float(x) for x in df['sigma'].dropna().unique())
    gg = agg(df[df.speed.eq(speed) & df.algorithm.isin(ABL_LABELS) & df.sigma.isin(gnss_values)], ['algorithm','sigma'])
    offsets = {'deadline_only':-0.18,'ho_guard':-0.06,'ccrm':0.06,'full_kfgins':0.18}
    for alg in ABL_LABELS:
        d = gg[gg.algorithm.eq(alg)].sort_values('sigma')
        if d.empty: continue
        ax[2,0].errorbar(d.sigma.astype(float)+offsets[alg], d.mean_success, yerr=d.ci_success, marker=MARKERS[alg], linestyle=LINE_STYLES[alg], color=COLORS[alg], capsize=1.6)
    ax[2,0].set_xlabel('GNSS Positioning Noise $\\sigma_{\\mathrm{GNSS}}$ (m)'); ax[2,0].set_ylabel('Task Success Ratio'); ax[2,0].grid(True, linestyle=':', linewidth=0.45)
    ax[2,0].set_xticks(gnss_values); ax[2,0].set_xticklabels([str(v).rstrip('0').rstrip('.') for v in gnss_values])
    # (h)-(i) sensitivities for Full KF-GINS
    ge = agg(sens[sens.sensitivity.eq('epsilon')], ['sensitivity_value'])
    plot_single(ax[2,1], ge, 'sensitivity_value','mean_ho','ci_ho', r'Risk Tolerance $\epsilon$', 'HO-Induced Failure Ratio')
    gr = agg(sens[sens.sensitivity.eq('queue_load')], ['sensitivity_value'])
    plot_single(ax[2,2], gr, 'sensitivity_value','mean_p95','ci_p95', r'MEC Queue Load $\rho$', 'Effective p95 Latency (s)')
    for idx, axis in enumerate(ax.ravel()):
        axis.text(0.02, 0.96, f'({chr(97+idx)})', transform=axis.transAxes, ha='left', va='top', fontsize=7.8)
    hmain = [plt.Line2D([], [], marker=MARKERS[k], linestyle=LINE_STYLES[k], color=COLORS[k], linewidth=1.0, label=v) for k,v in MAIN_LABELS.items()]
    habl = [plt.Line2D([], [], marker=MARKERS[k], linestyle=LINE_STYLES[k], color=COLORS[k], linewidth=1.0, label=v) for k,v in ABL_LABELS.items()]
    fig.legend(handles=hmain, labels=list(MAIN_LABELS.values()), loc='upper left', bbox_to_anchor=(0.07,0.985), ncol=2, frameon=False, title='Main Comparison')
    fig.legend(handles=habl, labels=list(ABL_LABELS.values()), loc='upper right', bbox_to_anchor=(0.995,0.985), ncol=2, frameon=False, title='Ablation')
    fig.savefig(outdir/'Fig2_combined_performance_robustness.png', dpi=600)
    fig.savefig(outdir/'Fig2_combined_performance_robustness.pdf')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', default='results/official_csv/summary.csv')
    ap.add_argument('--sensitivity', default='results/official_csv/sensitivity.csv')
    ap.add_argument('--out', default='results/manuscript_figs')
    ap.add_argument('--sigma', type=float, default=12.0)
    ap.add_argument('--speed', type=float, default=30.0)
    args = ap.parse_args()
    create(Path(args.summary), Path(args.sensitivity), Path(args.out), args.sigma, args.speed)
