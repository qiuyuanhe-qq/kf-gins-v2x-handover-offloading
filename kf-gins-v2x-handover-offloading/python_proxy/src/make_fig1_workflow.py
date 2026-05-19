"""Generate a clean Fig. 1 workflow diagram for the IEEE Networking Letters manuscript."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Arc, FancyArrowPatch
from matplotlib.lines import Line2D


def add_box(ax, xy, w, h, text, fc="#f7fbff", ec="#2a5c8a", lw=1.2, fs=8.0,
            weight="normal", color="#111111", radius=0.035, ha="center"):
    x, y = xy
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.012,rounding_size={radius}",
        linewidth=lw, edgecolor=ec, facecolor=fc,
    )
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2, text, ha=ha, va="center", fontsize=fs,
            color=color, fontweight=weight, linespacing=1.16)
    return box


def add_arrow(ax, p0, p1, color="#3a6f9e", lw=1.1, ms=10, style="-|>"):
    arr = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms,
                          lw=lw, color=color, shrinkA=1, shrinkB=1)
    ax.add_patch(arr)
    return arr


def panel_header(ax, x, y, num, title):
    ax.add_patch(Circle((x + 0.025, y + 0.04), 0.018, facecolor="#1d5f99", edgecolor="#1d5f99"))
    ax.text(x + 0.025, y + 0.04, str(num), ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    ax.text(x + 0.055, y + 0.04, title, ha="left", va="center", fontsize=8.8, fontweight="bold", color="#18364f")


def generate(output_pdf: Path, output_png: Path | None = None) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
    })

    fig, ax = plt.subplots(figsize=(15.4, 5.15), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    panel_fc = "#f8fbff"
    panel_ec = "#235d89"
    p_y, p_h = 0.11, 0.80
    x0s = [0.02, 0.345, 0.67]
    p_w = 0.31
    for i, x in enumerate(x0s):
        add_box(ax, (x, p_y), p_w, p_h, "", fc=panel_fc, ec=panel_ec, lw=1.45, radius=0.02)
    panel_header(ax, x0s[0] + 0.01, 0.83, 1, "Mobility-coupled V2X edge scenario")
    panel_header(ax, x0s[1] + 0.01, 0.83, 2, "Coverage window and task completion")
    panel_header(ax, x0s[2] + 0.01, 0.83, 3, "KF-GINS-aided admission rule")

    # Panel 1: road, vehicle, APs, coverage.
    x = x0s[0]
    ax.add_line(Line2D([x+0.035, x+p_w-0.035], [0.31, 0.31], lw=10, color="#e7eef5", solid_capstyle="round"))
    ax.add_line(Line2D([x+0.035, x+p_w-0.035], [0.31, 0.31], lw=1.0, color="#8fa6b8", linestyle="--"))
    # car
    car_x, car_y = x + 0.07, 0.30
    ax.add_patch(Rectangle((car_x, car_y), 0.052, 0.030, facecolor="#4a90c2", edgecolor="#173d5c", lw=1.0))
    ax.add_patch(Circle((car_x+0.012, car_y-0.004), 0.006, facecolor="#263238"))
    ax.add_patch(Circle((car_x+0.042, car_y-0.004), 0.006, facecolor="#263238"))
    ax.text(car_x+0.026, car_y-0.036, "Vehicle\n(KF-GINS)", ha="center", va="top", fontsize=7.6, color="#114a78")

    ap_positions = [x+0.09, x+0.16, x+0.23]
    for idx, apx in enumerate(ap_positions, start=1):
        ax.add_line(Line2D([apx, apx], [0.39, 0.56], lw=1.4, color="#415a6b"))
        ax.add_patch(Circle((apx, 0.58), 0.012, facecolor="#f1f7ff", edgecolor="#1c5d91", lw=1.1))
        ax.text(apx, 0.615, f"Edge {idx}\n(MEC)", ha="center", va="bottom", fontsize=7.2)
        ax.add_patch(Arc((apx, 0.34), 0.19, 0.36, theta1=205, theta2=335, lw=1.1, color="#4aa0cf"))
        ax.add_patch(Arc((apx, 0.34), 0.26, 0.49, theta1=205, theta2=335, lw=0.75, color="#8ec9e8", linestyle=":"))
        add_arrow(ax, (car_x+0.052, car_y+0.02), (apx-0.008, 0.56), color="#3297c9", lw=0.9, ms=8)
    ax.text(x+0.036, 0.50, "Road /\nmobility\ncorridor", ha="left", va="center", fontsize=7.5, color="#335")
    ax.text(x+0.155, 0.165, "Berlin V2X measured rows:\nGPS, RSRP, SINR, throughput, ping",
            ha="center", va="center", fontsize=7.8, color="#18364f",
            bbox=dict(boxstyle="round,pad=0.25", fc="#edf6ff", ec="#8ab6d6", lw=0.8))

    # Panel 2: timeline and task decomposition.
    x = x0s[1]
    ax.text(x+0.025, 0.73, "Coverage window (serving edge remains available)", fontsize=8.0, ha="left", va="center")
    ax.add_line(Line2D([x+0.04, x+0.265], [0.64, 0.64], lw=1.5, color="#111"))
    add_arrow(ax, (x+0.04, 0.64), (x+0.265, 0.64), color="#111", lw=1.2, ms=9)
    ax.text(x+0.04, 0.61, "Now", ha="center", va="top", fontsize=7.0)
    ax.text(x+0.195, 0.61, "Usable residence", ha="center", va="top", fontsize=7.0, color="#2b7a52")
    ax.text(x+0.265, 0.61, "HO", ha="center", va="top", fontsize=7.0)
    ax.add_patch(Rectangle((x+0.065, 0.665), 0.15, 0.055, facecolor="#dff3e8", edgecolor="#4b9b6a", hatch="///", lw=0.9))
    ax.add_patch(Rectangle((x+0.215, 0.665), 0.04, 0.055, facecolor="#fff1df", edgecolor="#c7722e", hatch="\\\\", lw=0.9))
    ax.text(x+0.235, 0.736, "Guard\nmargin", ha="center", va="bottom", fontsize=7.0, color="#a05519")

    # Task completion pipeline.
    y0 = 0.43
    task_labels = ["Upload", "Queue", "Compute", "Return"]
    for i, lab in enumerate(task_labels):
        bx = x + 0.04 + i*0.057
        ax.add_patch(Rectangle((bx, y0), 0.049, 0.075, facecolor="#ffffff", edgecolor="#57758b", lw=0.85))
        ax.text(bx+0.0245, y0+0.038, lab, ha="center", va="center", fontsize=7.4)
        if i < len(task_labels)-1:
            add_arrow(ax, (bx+0.05, y0+0.038), (bx+0.057, y0+0.038), color="#57758b", lw=0.8, ms=7)
    ax.text(x+0.155, 0.365, r"$T_n^{\mathrm{edge}} = T_n^{\mathrm{up}}+T_n^q+T_n^{\mathrm{comp}}+T_n^{\mathrm{down}}$",
            ha="center", va="center", fontsize=8.8)
    ax.text(x+0.155, 0.275, "Successful edge completion requires",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color="#18364f")
    add_box(ax, (x+0.035, 0.19), 0.25, 0.055,
            r"$T_n^{\mathrm{edge}}+T_n^{\mathrm{guard}} \leq \hat{\tau}_n^{\mathrm{HO}}$",
            fc="#fff8e8", ec="#c58b31", fs=10.0, radius=0.012)
    add_box(ax, (x+0.035, 0.125), 0.25, 0.055,
            r"$T_n^{\mathrm{edge}} \leq D_n$",
            fc="#eef8ff", ec="#4b87ad", fs=10.0, radius=0.012)

    # Panel 3: KF-GINS rule.
    x = x0s[2]
    step_boxes = [
        ("KF-GINS state\n" + r"$\hat{\mathbf{x}}_n=(\hat{\mathbf{p}}_n,\hat{\mathbf{v}}_n),\mathbf{P}_n$", 0.70),
        ("Predict to horizon\n" + r"$\Delta=T_n^{\mathrm{edge}}$", 0.59),
        ("Closest-boundary\nprojection", 0.48),
        ("Final admission test\n" + r"$A_n=1$ iff all tests hold", 0.31),
    ]
    for text, y in step_boxes:
        add_box(ax, (x+0.035, y), 0.12, 0.075, text, fc="#ffffff", ec="#657d8f", fs=7.6, radius=0.012)
    for p0, p1 in [((x+0.095, 0.70), (x+0.095, 0.665)), ((x+0.095, 0.59), (x+0.095, 0.555)), ((x+0.095, 0.48), (x+0.095, 0.415))]:
        add_arrow(ax, p0, p1, color="#657d8f", lw=0.9, ms=7)

    test_x = x+0.185
    add_box(ax, (test_x, 0.685), 0.10, 0.075,
            "Chance residence\nmargin\n" + r"$\mathrm{CCRM}_n\geq 0$",
            fc="#fff6d8", ec="#c69a2e", fs=7.15, radius=0.012)
    add_box(ax, (test_x, 0.565), 0.10, 0.075,
            "Handover guard\n" + r"$T_n^{\mathrm{edge}}+T_n^{\mathrm{guard}}\leq\hat{\tau}_n^{\mathrm{HO}}$",
            fc="#fff6d8", ec="#c69a2e", fs=7.15, radius=0.012)
    add_box(ax, (test_x, 0.445), 0.10, 0.075,
            "Deadline\nfeasibility\n" + r"$T_n^{\mathrm{edge}}\leq D_n$",
            fc="#fff6d8", ec="#c69a2e", fs=7.25, radius=0.012)
    for yp in [0.722, 0.602, 0.482]:
        add_arrow(ax, (x+0.155, yp), (test_x, yp), color="#497c9c", lw=0.9, ms=8)
    for yp in [0.685, 0.565, 0.445]:
        add_arrow(ax, (test_x+0.05, yp), (x+0.095, 0.386), color="#497c9c", lw=0.75, ms=7)

    add_box(ax, (x+0.035, 0.195), 0.115, 0.06, r"$A_n=1$: admit edge", fc="#e4f4e8", ec="#5d9b6a", fs=8.4, radius=0.012)
    add_box(ax, (x+0.17, 0.195), 0.115, 0.06, r"$A_n=0$: local fallback", fc="#fdeceb", ec="#bc7370", fs=8.4, radius=0.012)
    add_arrow(ax, (x+0.095, 0.31), (x+0.092, 0.256), color="#647f60", lw=0.9, ms=8)
    add_arrow(ax, (x+0.095, 0.31), (x+0.225, 0.256), color="#8a5d5b", lw=0.9, ms=8)
    ax.text(x+0.155, 0.145, "Outputs: task success ratio, effective p95 latency",
            ha="center", va="center", fontsize=7.8, color="#18364f",
            bbox=dict(boxstyle="round,pad=0.20", fc="#eef5ff", ec="#8ab6d6", lw=0.8))

    # Feedback arrow across panels.
    ax.add_patch(FancyArrowPatch((0.80, 0.08), (0.19, 0.08), arrowstyle="<|-|>",
                                 mutation_scale=9, lw=0.8, color="#5b89a9"))
    ax.text(0.495, 0.048, "Latency, reliability, rate and queue feedback",
            ha="center", va="center", fontsize=8.0, color="#2d5f83")

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_pdf, bbox_inches="tight", pad_inches=0.015)
    if output_png is not None:
        output_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_png, dpi=300, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-pdf", type=Path, required=True)
    parser.add_argument("--output-png", type=Path, default=None)
    args = parser.parse_args()
    generate(args.output_pdf, args.output_png)
