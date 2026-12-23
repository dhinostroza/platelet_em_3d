#!/usr/bin/env python3
"""
Generate a clean, single-panel, square Graphical Abstract (5.5 x 5.5 in, 300 dpi)
for Cell Press / iScience submission:
  figures/Graphical_Abstract_iScience.png
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_PATH = Path(__file__).resolve().parent / "figures" / "Graphical_Abstract_iScience.png"


def draw_box(ax, x, y, w, h, fc, ec, title, body, title_color="#FFFFFF", header_h=None, lw=1.6, body_fs=8.4, title_fs=9.6):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.022",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
    )
    ax.add_patch(box)
    if header_h:
        hdr = FancyBboxPatch(
            (x, y + h - header_h), w, header_h,
            boxstyle="round,pad=0.0,rounding_size=0.022",
            facecolor=ec, edgecolor=ec, linewidth=lw, zorder=3
        )
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - header_h / 2, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + (h - header_h) / 2, body, ha="center", va="center",
                fontsize=body_fs, color="#1F2328", linespacing=1.35, zorder=4)
    else:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                fontsize=body_fs, color="#1F2328", linespacing=1.30, zorder=4)


def arrow(ax, x0, y0, x1, y1, color="#44546A", lw=2.0):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=6.5,head_width=4.2",
        color=color, linewidth=lw, mutation_scale=1.0, zorder=5
    )
    ax.add_patch(arr)


def main():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"]})
    fig, ax = plt.subplots(figsize=(5.5, 5.5), dpi=300, facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Subtle outer frame
    frame = FancyBboxPatch((0.02, 0.02), 0.96, 0.96, boxstyle="round,pad=0.0,rounding_size=0.025",
                           facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.2, zorder=0)
    ax.add_patch(frame)

    # Top Title Banner
    ax.text(0.5, 0.925, "Supervised vs. Promptable 3D Platelet SBF-SEM",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color="#1B365D")
    ax.text(0.5, 0.882, "When does zero-shot 3D nnInteractive help nnU-Net v2 ResEncM?",
            ha="center", va="center", fontsize=8.5, color="#475569")

    # Row 1: Input -> ResEncM
    draw_box(
        ax, 0.07, 0.67, 0.36, 0.145,
        fc="#FFFFFF", ec="#334155", header_h=0.052,
        title="Input: Platelet SBF-SEM",
        body="Guay et al. (Subject 1)\n10 × 10 × 50 nm voxels\n5 organelle classes + cytoplasm",
        body_fs=7.8, title_fs=8.8
    )
    arrow(ax, 0.448, 0.742, 0.542, 0.742, color="#334155")
    draw_box(
        ax, 0.56, 0.67, 0.37, 0.145,
        fc="#FFF7ED", ec="#C2410C", header_h=0.052,
        title="nnU-Net v2 ResEncM",
        body=r"$\mathbf{MIoU^{(org)} = 0.590}$" + "\n(95% CI: 0.446–0.656)\n4/5 δ-granules detected",
        body_fs=7.8, title_fs=8.8
    )

    # Branching arrows down to two workflows
    arrow(ax, 0.66, 0.652, 0.275, 0.545, color="#DC2626", lw=2.0)
    arrow(ax, 0.80, 0.652, 0.725, 0.545, color="#15803D", lw=2.0)

    # Row 2: Two workflows (Left = Click-Free, Right = Proofreading)
    draw_box(
        ax, 0.055, 0.255, 0.42, 0.275,
        fc="#FEF2F2", ec="#DC2626", header_h=0.058,
        title="Click-Free Refinement",
        body="Zero-shot nnInteractive v1.0\non every ResEncM seed\n\n"
             + r"$\mathbf{MIoU^{(org)} = 0.585}$" + "\n(Δ = −0.005; CI −0.026 to +0.014)\n\n"
             + "No overall gain on ResEncM\n(helps only weak iso seeds:\n0.415 → 0.505)",
        body_fs=7.5, title_fs=8.8
    )

    draw_box(
        ax, 0.525, 0.255, 0.42, 0.275,
        fc="#F0FDF4", ec="#15803D", header_h=0.058,
        title="Interactive Proofreading",
        body="ResEncM mask loaded into\nprevious-prediction channel\n\n"
             + "2 clicks (v2.1: 6) recover δ-granule\n"
             + r"$\mathbf{F1:\ 0.727 \rightarrow 0.833\ (5/5\ TP)}$" + "\n\n"
             + "DSC: 81.9% → 85.4% (+3.5 pp)\nVol. recovery: 82.5% → 89.3%\n(once user locates missed object)",
        body_fs=7.5, title_fs=8.8
    )

    # Bottom takeaway strip
    strip = FancyBboxPatch((0.06, 0.115), 0.88, 0.10, boxstyle="round,pad=0.01,rounding_size=0.02",
                           facecolor="#1B365D", edgecolor="#1B365D", linewidth=1.0, zorder=2)
    ax.add_patch(strip)
    ax.text(0.5, 0.178, "Take-home: Use ResEncM for automated segmentation",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#FFFFFF", zorder=3)
    ax.text(0.5, 0.142, "and nnInteractive for targeted whole-volume proofreading, not click-free post-processing.",
            ha="center", va="center", fontsize=7.6, color="#E2E8F0", zorder=3)

    # Scope footer
    ax.text(0.5, 0.058, "Methodological benchmark  •  Single donor (Subject 1)  •  Simulated clicks  •  Not for clinical diagnostic use",
            ha="center", va="center", fontsize=6.7, color="#64748B", style="italic")

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"[OK] Saved {OUT_PATH}")


if __name__ == "__main__":
    main()

