#!/usr/bin/env python3
"""
Generate UI-free, 300-DPI publication figures directly from saved 3D masks and JSON results:
  1. figures/Figure5_3D_Comparison_Clean.png — 2x3 physical-scale 3D surface-mesh comparison
     (Expert Reference vs. nnU-Net 3D error map vs. nnInteractive 3D error map)
     for Class 5 (Whole dense granule) and Class 4 (Branching OCS).
  2. figures/Figure6_Hybrid_Stats_Jitter.png — 3-panel statistical summary of Tables 7-9:
     (A) Whole-volume click-free hybrid DSC & volume recovery,
     (B) All-object paired evaluation across N=75 compact organelles with Wilcoxon p-values,
     (C) Monte Carlo prompt-jitter robustness.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import scipy.ndimage as ndi
from skimage.measure import marching_cubes

WORKSPACE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = WORKSPACE_DIR / "results"
FIGURES_DIR = WORKSPACE_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

PROJECT_DIR = Path(
    "/Users/dhinostroza/Desktop/Clientes/2026-08-26 U Indoamérica/"
    "2026-09-29 Clases Hematología/2026-10-30 Clase 8 Segment/"
    "Plaquetas_microsc_electr"
)
NNUNET_PRED_PATH = PROJECT_DIR / "eval_results" / "pred_platelet24_tta.npy"

SPACING_UM = (0.05, 0.01, 0.01)  # (Z, Y, X) in micrometers (50, 10, 10 nm)
VOX_VOL_UM3 = 5e-6


def dice_score(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = pred.astype(bool), gt.astype(bool)
    denom = int(p.sum() + g.sum())
    return (2.0 * int((p & g).sum()) / denom) if denom > 0 else 1.0


def best_nnunet_component(nnunet_pred: np.ndarray, gt_mask: np.ndarray, class_id: int) -> np.ndarray:
    if class_id == 5:
        nn_mask = (nnunet_pred == 5) | (nnunet_pred == 6)
    else:
        nn_mask = nnunet_pred == class_id
    lbl, n = ndi.label(nn_mask, structure=np.ones((3, 3, 3)))
    ov = np.bincount(lbl[gt_mask], minlength=n + 1)
    ov[0] = 0
    return (lbl == int(ov.argmax())) if ov.max() > 0 else np.zeros_like(gt_mask, dtype=bool)


def crop_to_union(masks: list[np.ndarray], pad_z: int = 1, pad_yx: int = 8) -> tuple[slice, slice, slice]:
    union = np.zeros_like(masks[0], dtype=bool)
    for m in masks:
        union |= m.astype(bool)
    zs, ys, xs = np.where(union)
    Z, Y, X = union.shape
    return (
        slice(max(0, int(zs.min()) - pad_z), min(Z, int(zs.max()) + 1 + pad_z)),
        slice(max(0, int(ys.min()) - pad_yx), min(Y, int(ys.max()) + 1 + pad_yx)),
        slice(max(0, int(xs.min()) - pad_yx), min(X, int(xs.max()) + 1 + pad_yx)),
    )


def add_mesh(ax, mask: np.ndarray, color: str, alpha: float = 0.85, step_size: int = 1):
    if int(mask.sum()) < 8:
        return
    # Pad by 1 voxel so boundary faces close cleanly
    padded = np.pad(mask.astype(np.float32), 1, mode="constant", constant_values=0.0)
    verts, faces, _, _ = marching_cubes(padded, level=0.5, spacing=SPACING_UM, step_size=step_size)
    # Shift back by 1 voxel spacing
    verts -= np.array(SPACING_UM)
    # Reorder (Z, Y, X) -> (X, Y, Z) for intuitive 3D plotting
    verts_xyz = verts[:, [2, 1, 0]]
    poly = Poly3DCollection(
        verts_xyz[faces],
        facecolors=color,
        linewidths=0,
        alpha=alpha,
        shade=True,
    )
    ax.add_collection3d(poly)


def style_3d_axis(ax, shape_zyx: tuple[int, int, int], title: str, subtitle: str, elev: float = 24, azim: float = -52):
    z_max = shape_zyx[0] * SPACING_UM[0]
    y_max = shape_zyx[1] * SPACING_UM[1]
    x_max = shape_zyx[2] * SPACING_UM[2]
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, y_max)
    ax.set_zlim(0, z_max)
    ax.set_box_aspect((x_max, y_max, z_max))
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("X (µm)", fontsize=8, labelpad=2)
    ax.set_ylabel("Y (µm)", fontsize=8, labelpad=2)
    ax.set_zlabel("Z (µm)", fontsize=8, labelpad=2)
    ax.tick_params(labelsize=7, pad=1)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor("#E0E0E0")
    ax.yaxis.pane.set_edgecolor("#E0E0E0")
    ax.zaxis.pane.set_edgecolor("#E0E0E0")
    ax.grid(True, linestyle=":", linewidth=0.4, color="#CCCCCC")
    ax.set_title(f"{title}\n{subtitle}", fontsize=9.5, fontweight="bold", pad=4)


def generate_figure5_3d_comparison():
    base_npz = np.load(RESULTS_DIR / "benchmark_volumes.npz")
    adv_npz = np.load(RESULTS_DIR / "advanced_volumes.npz")
    nnunet_pred = np.load(NNUNET_PRED_PATH)

    fig = plt.figure(figsize=(13.5, 8.2), dpi=300, facecolor="white")

    configs = [
        {
            "row": 0,
            "cid": 5,
            "gt": base_npz["c5_gt"].astype(bool),
            "nni": adv_npz["c5_iso5x"].astype(bool),
            "gt_color": "#E67E22",
            "label_prefix": ("A", "B", "C"),
            "obj_name": "Whole δ-Dense Granule (Class 5)",
            "step": 1,
            "elev": 26,
            "azim": -50,
        },
        {
            "row": 1,
            "cid": 4,
            "gt": base_npz["c4_gt"].astype(bool),
            "nni": base_npz["c4_ref"].astype(bool),
            "gt_color": "#8E44AD",
            "label_prefix": ("D", "E", "F"),
            "obj_name": "Open Canalicular System (OCS, Class 4)",
            "step": 2,
            "elev": 28,
            "azim": -58,
        },
    ]

    for cfg in configs:
        gt = cfg["gt"]
        nn = best_nnunet_component(nnunet_pred, gt, cfg["cid"])
        nni = cfg["nni"]

        sl = crop_to_union([gt, nn, nni], pad_z=1, pad_yx=6)
        gt_c, nn_c, nni_c = gt[sl], nn[sl], nni[sl]

        d_nn = dice_score(nn, gt) * 100.0
        d_nni = dice_score(nni, gt) * 100.0
        vol_gt = gt.sum() * VOX_VOL_UM3
        vol_nn = nn.sum() * VOX_VOL_UM3
        vol_nni = nni.sum() * VOX_VOL_UM3

        p1, p2, p3 = cfg["label_prefix"]
        row_offset = cfg["row"] * 3

        # Col 1: Expert GT
        ax1 = fig.add_subplot(2, 3, row_offset + 1, projection="3d")
        add_mesh(ax1, gt_c, color=cfg["gt_color"], alpha=0.90, step_size=cfg["step"])
        style_3d_axis(
            ax1,
            gt_c.shape,
            f"({p1}) {cfg['obj_name']}",
            f"Expert Reference  |  Vol = {vol_gt:.4f} µm³",
            elev=cfg["elev"],
            azim=cfg["azim"],
        )

        # Col 2: nnU-Net 3D Error Map
        ax2 = fig.add_subplot(2, 3, row_offset + 2, projection="3d")
        add_mesh(ax2, nn_c & gt_c, color="#27AE60", alpha=0.88, step_size=cfg["step"])
        add_mesh(ax2, nn_c & ~gt_c, color="#E74C3C", alpha=0.72, step_size=cfg["step"])
        add_mesh(ax2, gt_c & ~nn_c, color="#2980B9", alpha=0.55, step_size=cfg["step"])
        style_3d_axis(
            ax2,
            gt_c.shape,
            f"({p2}) nnU-Net v2.8.1",
            f"DSC = {d_nn:.1f}%  |  Vol = {vol_nn:.4f} µm³",
            elev=cfg["elev"],
            azim=cfg["azim"],
        )

        # Col 3: nnInteractive 3D Error Map
        ax3 = fig.add_subplot(2, 3, row_offset + 3, projection="3d")
        add_mesh(ax3, nni_c & gt_c, color="#27AE60", alpha=0.88, step_size=cfg["step"])
        add_mesh(ax3, nni_c & ~gt_c, color="#E74C3C", alpha=0.72, step_size=cfg["step"])
        add_mesh(ax3, gt_c & ~nni_c, color="#2980B9", alpha=0.55, step_size=cfg["step"])
        style_3d_axis(
            ax3,
            gt_c.shape,
            f"({p3}) nnInteractive v1.0",
            f"DSC = {d_nni:.1f}%  |  Vol = {vol_nni:.4f} µm³",
            elev=cfg["elev"],
            azim=cfg["azim"],
        )

    legend_handles = [
        Patch(facecolor="#27AE60", label="True Positive (TP)"),
        Patch(facecolor="#E74C3C", label="False Positive (FP)"),
        Patch(facecolor="#2980B9", label="False Negative (FN)"),
        Patch(facecolor="#E67E22", label="Reference: Dense Granule"),
        Patch(facecolor="#8E44AD", label="Reference: OCS"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=5,
        frameon=True,
        facecolor="#F8F9FA",
        edgecolor="#D0D7DE",
        fontsize=9,
        bbox_to_anchor=(0.5, 0.01),
    )
    plt.subplots_adjust(left=0.03, right=0.98, top=0.93, bottom=0.09, wspace=0.14, hspace=0.22)
    out_path = FIGURES_DIR / "Figure5_3D_Comparison_Clean.png"
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def generate_figure6_stats():
    with open(RESULTS_DIR / "hybrid_and_stats_results.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=300, facecolor="white")

    # --- Panel A: Experiment 1 Whole-Volume Click-Free Hybrid ---
    ax = axes[0]
    exp1 = data["experiment_1_whole_volume_hybrid"]
    cids = ["5", "6", "2", "3"]
    labels = ["Whole dense\ngranules", "Dense\ncores", "Mito-\nchondria", "α-\ngranules"]
    nn_vals = [exp1[c]["nnunet_dice"] * 100 for c in cids]
    nat_vals = [exp1[c]["hybrid_native_dice"] * 100 for c in cids]
    iso_vals = [exp1[c]["hybrid_5x_iso_dice"] * 100 for c in cids]

    x = np.arange(len(cids))
    w = 0.25
    b1 = ax.bar(x - w, nn_vals, width=w, color="#7F8C8D", label="nnU-Net v2.8.1 alone")
    b2 = ax.bar(x, nat_vals, width=w, color="#2980B9", label="Click-free hybrid (native)")
    b3 = ax.bar(x + w, iso_vals, width=w, color="#1ABC9C", label="Click-free hybrid (5× iso Z)")

    gains = ["+22.7 pp", "+18.4 pp", "+5.2 pp", "−11.9 pp"]
    for i, g in enumerate(gains):
        top_y = max(nn_vals[i], nat_vals[i], iso_vals[i]) + 2.2
        col = "#1E8449" if g.startswith("+") else "#C0392B"
        ax.text(x[i], top_y, g, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=col)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Whole-Volume 3D DSC (%)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 88)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("(A) Whole-Volume Click-Free Hybrid\n(Zero Reference Labels)", fontsize=10, fontweight="bold", pad=8)
    ax.legend(fontsize=7.8, loc="upper right", frameon=True, facecolor="white")

    # --- Panel B: Experiment 2 All-Object Paired Evaluation (N = 75) ---
    ax = axes[1]
    exp2 = data["experiment_2_expanded_per_object_stats"]
    cids2 = ["5", "6", "2", "3"]
    labels2 = ["Dense gran.\n(n = 5)", "Dense cores\n(n = 5)", "Mitochondria\n(n = 18)", "α-granules\n(n = 47)"]
    p_labels = [
        "p = 0.0625\n(5/5 wins)",
        "p = 0.125",
        r"$p = 1.5 \times 10^{-5}$" + "\n***",
        r"$p = 1.0 \times 10^{-9}$" + "\n***",
    ]

    rng = np.random.default_rng(7)
    positions_nn = np.arange(len(cids2)) - 0.18
    positions_nni = np.arange(len(cids2)) + 0.18

    nn_lists = [[v * 100 for v in exp2[c]["per_object_nnunet"]] for c in cids2]
    nni_lists = [[v * 100 for v in exp2[c]["per_object_nni_box2"]] for c in cids2]

    bp1 = ax.boxplot(
        nn_lists,
        positions=positions_nn,
        widths=0.28,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#2C3E50", "linewidth": 1.6},
        boxprops={"facecolor": "#BDC3C7", "edgecolor": "#5D6D7E", "alpha": 0.75},
        whiskerprops={"color": "#5D6D7E"},
        capprops={"color": "#5D6D7E"},
    )
    bp2 = ax.boxplot(
        nni_lists,
        positions=positions_nni,
        widths=0.28,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#145A32", "linewidth": 1.6},
        boxprops={"facecolor": "#58D68D", "edgecolor": "#1E8449", "alpha": 0.75},
        whiskerprops={"color": "#1E8449"},
        capprops={"color": "#1E8449"},
    )

    for i in range(len(cids2)):
        xj1 = positions_nn[i] + rng.uniform(-0.06, 0.06, size=len(nn_lists[i]))
        xj2 = positions_nni[i] + rng.uniform(-0.06, 0.06, size=len(nni_lists[i]))
        ax.scatter(xj1, nn_lists[i], s=14, color="#566573", alpha=0.75, zorder=3)
        ax.scatter(xj2, nni_lists[i], s=14, color="#196F3D", alpha=0.80, zorder=3)
        ax.text(i, 102, p_labels[i], ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1B365D")

    ax.set_xticks(np.arange(len(cids2)))
    ax.set_xticklabels(labels2, fontsize=8.5)
    ax.set_ylabel("Per-Object 3D DSC (%)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(-5, 117)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("(B) All-Object Paired Comparison\n(N = 75 Organelles, Wilcoxon Test)", fontsize=10, fontweight="bold", pad=8)
    ax.legend(
        handles=[
            Patch(facecolor="#BDC3C7", edgecolor="#5D6D7E", label="nnU-Net v2.8.1"),
            Patch(facecolor="#58D68D", edgecolor="#1E8449", label="nnInteractive (box + 2 clicks)"),
        ],
        fontsize=7.8,
        loc="lower right",
        frameon=True,
        facecolor="white",
    )

    # --- Panel C: Experiment 3 Prompt-Jitter Robustness ---
    ax = axes[2]
    exp3 = data["experiment_3_prompt_jitter"]
    xs = [0, 1, 2]
    x_labels = ["Clean\nprompt", "±10% box\n+ ±3 px click", "±15% box\n+ ±3 px click"]
    series = [
        ("5", "Whole dense granules", "#E67E22", "o"),
        ("2", "Mitochondria", "#27AE60", "s"),
        ("6", "Dense granule cores", "#C0392B", "^"),
        ("3", "α-granules (unsplit)", "#2980B9", "D"),
    ]
    for cid, lbl, col, mk in series:
        r = exp3[cid]
        means = [r["clean_mean"] * 100, r["jitter_10pct_mean"] * 100, r["jitter_15pct_mean"] * 100]
        sds = [r["clean_sd"] * 100, r["jitter_10pct_sd"] * 100, r["jitter_15pct_sd"] * 100]
        ax.errorbar(xs, means, yerr=sds, marker=mk, linewidth=2.0, markersize=6, capsize=4, color=col, label=lbl)

    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels, fontsize=8.5)
    ax.set_ylabel("Per-Object 3D DSC (%, Mean ± SD)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(30, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("(C) Monte Carlo Prompt-Jitter\nRobustness (5 Trials / Object)", fontsize=10, fontweight="bold", pad=8)
    ax.legend(fontsize=7.8, loc="lower left", frameon=True, facecolor="white")

    plt.tight_layout(w_pad=2.2)
    out_path = FIGURES_DIR / "Figure6_Hybrid_Stats_Jitter.png"
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


if __name__ == "__main__":
    generate_figure5_3d_comparison()
    generate_figure6_stats()

