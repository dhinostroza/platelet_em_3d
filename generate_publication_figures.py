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
from matplotlib.patches import Patch, Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import scipy.ndimage as ndi
from skimage.measure import marching_cubes
import tifffile

WORKSPACE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = WORKSPACE_DIR / "results"
FIGURES_DIR = WORKSPACE_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

PROJECT_DIR = Path(
    "/Users/dhinostroza/Desktop/Clientes/2026-08-26 U Indoamérica/"
    "2026-09-29 Clases Hematología/2026-10-30 Clase 8 Segment/"
    "Plaquetas_microsc_electr"
)
DATA_DIR = PROJECT_DIR / "data"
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
    resencm_pred = np.load(RESULTS_DIR / "resencm_aniso" / "pred_platelet24_resencm_aniso.npy")

    fig = plt.figure(figsize=(13.5, 8.2), dpi=600, facecolor="white")

    configs = [
        {
            "row": 0,
            "cid": 5,
            "gt": base_npz["c5_gt"].astype(bool),
            "nni": adv_npz["c5_iso5x"].astype(bool),
            "gt_color": "#E67E22",
            "label_prefix": ("A", "B", "C"),
            "obj_name": r"Whole $\delta$-Dense Granule (Class $5 \cup 6$)",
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
        nn = best_nnunet_component(resencm_pred, gt, cfg["cid"])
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

        # Col 2: ResEncM 3D Error Map
        ax2 = fig.add_subplot(2, 3, row_offset + 2, projection="3d")
        fn_alpha = 0.15 if cfg["row"] == 0 else 0.55
        tp_alpha = 1.0 if cfg["row"] == 0 else 0.88
        fp_alpha = 0.92 if cfg["row"] == 0 else 0.72
        add_mesh(ax2, nn_c & gt_c, color="#27AE60", alpha=tp_alpha, step_size=cfg["step"])
        add_mesh(ax2, nn_c & ~gt_c, color="#E74C3C", alpha=fp_alpha, step_size=cfg["step"])
        add_mesh(ax2, gt_c & ~nn_c, color="#2980B9", alpha=fn_alpha, step_size=cfg["step"])
        style_3d_axis(
            ax2,
            gt_c.shape,
            f"({p2}) nnU-Net v2 ResEncM (Ep 56)",
            f"DSC = {d_nn:.1f}%  |  Vol = {vol_nn:.4f} µm³",
            elev=cfg["elev"],
            azim=cfg["azim"],
        )

        # Col 3: nnInteractive 3D Error Map
        ax3 = fig.add_subplot(2, 3, row_offset + 3, projection="3d")
        add_mesh(ax3, nni_c & gt_c, color="#27AE60", alpha=tp_alpha, step_size=cfg["step"])
        add_mesh(ax3, nni_c & ~gt_c, color="#E74C3C", alpha=fp_alpha, step_size=cfg["step"])
        add_mesh(ax3, gt_c & ~nni_c, color="#2980B9", alpha=fn_alpha, step_size=cfg["step"])
        style_3d_axis(
            ax3,
            gt_c.shape,
            f"({p3}) nnInteractive v1.0",
            f"DSC = {d_nni:.1f}%  |  Vol = {vol_nni:.4f} µm³",
            elev=cfg["elev"],
            azim=cfg["azim"],
        )

        # For the nearly-complete dense granule (row 0), place a 2D mid-slice inset
        # cleanly in the empty upper-right corner (zero axis-label overlap) with a
        # 200 nm scale bar and native slice index.
        if cfg["row"] == 0:
            z_mid = int(np.argmax(gt_c.sum(axis=(1, 2))))
            z_native = sl[0].start + z_mid
            for parent_ax, pred_c in [(ax2, nn_c), (ax3, nni_c)]:
                ins = parent_ax.inset_axes([0.00, 0.67, 0.26, 0.26])
                g2 = gt_c[z_mid]
                p2 = pred_c[z_mid]
                rgb = np.ones((*g2.shape, 3), dtype=np.float32) * 0.97
                rgb[p2 & g2] = matplotlib.colors.to_rgb("#27AE60")
                rgb[p2 & ~g2] = matplotlib.colors.to_rgb("#E74C3C")
                rgb[g2 & ~p2] = matplotlib.colors.to_rgb("#2980B9")
                ins.imshow(rgb, interpolation="nearest")
                ins.contour(g2.astype(float), levels=[0.5], colors=["#1F2328"], linewidths=0.8)
                # 200 nm scale bar (20 px at 10 nm/px) in dedicated white margin below granule
                sb_x, sb_y = (g2.shape[1] - 20) / 2.0, g2.shape[0] + 8
                ins.plot([sb_x, sb_x + 20], [sb_y, sb_y], color="#1F2328", linewidth=2.0)
                ins.text(g2.shape[1] / 2.0, sb_y - 2.0, "200 nm", color="#1F2328", fontsize=5.2, ha="center", va="bottom", fontweight="bold")
                ins.set_xlim(0, g2.shape[1])
                ins.set_ylim(g2.shape[0] + 12, 0)
                ins.set_xticks([])
                ins.set_yticks([])
                ins.set_title(f"Mid-slice (z={z_native})", fontsize=6.0, fontweight="bold", pad=1.5)
                for sp in ins.spines.values():
                    sp.set_edgecolor("#44546A")
                    sp.set_linewidth(0.8)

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
    out_path = FIGURES_DIR / "Figure4_3D_Comparison_Clean.png"
    fig.savefig(out_path, dpi=600, facecolor="white")
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def generate_figure6_stats():
    with open(RESULTS_DIR / "hybrid_and_stats_results.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    resencm_path = RESULTS_DIR / "resencm_aniso" / "resencm_full_evaluation.json"
    with open(resencm_path, "r", encoding="utf-8") as f:
        res_data = json.load(f)
    r2_n4_path = RESULTS_DIR / "resencm_aniso" / "round2_n2_n4_results.json"
    with open(r2_n4_path, "r", encoding="utf-8") as f:
        n4_data = json.load(f)["n4_resencm_proofreading"]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.2), dpi=600, facecolor="white")

    # --- Panel A: Whole-Volume Click-Free Hybrid (ResEncM primary + Iso ablation) ---
    ax = axes[0, 0]
    exp1 = data["experiment_1_whole_volume_hybrid"]
    hyb_res = res_data["hybrid_from_resencm"]
    cids = ["5", "6", "2", "3"]
    labels = ["Whole dense\ngranules", "Dense\ncores", "Mito-\nchondria", "α-\ngranules"]
    res_nn = [hyb_res[c]["resencm_dice"] * 100 for c in cids]
    res_hyb = [max(hyb_res[c]["hybrid_native_dice"], hyb_res[c]["hybrid_5x_iso_dice"]) * 100 for c in cids]
    iso_nn = [exp1[c]["nnunet_dice"] * 100 for c in cids]
    iso_hyb = [max(exp1[c]["hybrid_native_dice"], exp1[c]["hybrid_5x_iso_dice"]) * 100 for c in cids]

    x = np.arange(len(cids))
    w = 0.20
    ax.bar(x - 1.5 * w, res_nn, width=w, color="#E67E22", label="ResEncM (Ep 56)")
    ax.bar(x - 0.5 * w, res_hyb, width=w, color="#1ABC9C", label="ResEncM + Hybrid (best)")
    ax.bar(x + 0.5 * w, iso_nn, width=w, color="#BDC3C7", label="Iso ablation (51 ep)")
    ax.bar(x + 1.5 * w, iso_hyb, width=w, color="#5DADE2", label="Iso + Hybrid (best)")

    for i in range(len(cids)):
        diff_res = res_hyb[i] - res_nn[i]
        g = f"+{diff_res:.1f}" if diff_res >= 0 else f"−{abs(diff_res):.1f}"
        top_y = max(res_nn[i], res_hyb[i]) + 2.0
        col = "#1E8449" if diff_res >= 0 else "#C0392B"
        ax.text(x[i] - w, top_y, f"{g} pp", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel("Whole-Volume 3D DSC (%)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 98)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("(A) Click-Free Hybrid vs. Supervised Alone\n(Zero Reference Labels; Iso Shown as Ablation)", fontsize=10, fontweight="bold", pad=8)
    ax.legend(fontsize=7.8, loc="upper right", ncol=1, frameon=True, facecolor="white")

    # --- Panel B: Standalone Interactive Upper Bound (N = 75; ResEncM vs. nnI v1.0) ---
    ax = axes[0, 1]
    exp2 = data["experiment_2_expanded_per_object_stats"]
    res_po = res_data["per_object_vs_nni_v1"]
    cids2 = ["5", "6", "2", "3"]
    labels2 = ["Dense gran.\n(n = 5)", "Dense cores\n(n = 5)", "Mitochondria\n(n = 18)", "α-granules\n(n = 47)"]

    rng = np.random.default_rng(7)
    positions_res = np.arange(len(cids2)) - 0.18
    positions_nni = np.arange(len(cids2)) + 0.18

    res_lists = [[v * 100 for v in res_po[c]["per_object_resencm"]] for c in cids2]
    nni_lists = [[v * 100 for v in exp2[c]["per_object_nni_box2"]] for c in cids2]

    ax.boxplot(
        res_lists,
        positions=positions_res,
        widths=0.28,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#935116", "linewidth": 1.6},
        boxprops={"facecolor": "#F5B041", "edgecolor": "#B9770E", "alpha": 0.78},
        whiskerprops={"color": "#B9770E"},
        capprops={"color": "#B9770E"},
    )
    ax.boxplot(
        nni_lists,
        positions=positions_nni,
        widths=0.28,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#145A32", "linewidth": 1.6},
        boxprops={"facecolor": "#58D68D", "edgecolor": "#1E8449", "alpha": 0.78},
        whiskerprops={"color": "#1E8449"},
        capprops={"color": "#1E8449"},
    )

    for i, c in enumerate(cids2):
        xj1 = positions_res[i] + rng.uniform(-0.05, 0.05, size=len(res_lists[i]))
        xj2 = positions_nni[i] + rng.uniform(-0.05, 0.05, size=len(nni_lists[i]))
        ax.scatter(xj1, res_lists[i], s=14, color="#B9770E", alpha=0.75, zorder=3)
        ax.scatter(xj2, nni_lists[i], s=14, color="#196F3D", alpha=0.80, zorder=3)
        wins = res_po[c]["nni_wins"]
        n_obj = res_po[c]["n_objects"]
        ax.text(i, 102, f"{wins}/{n_obj} higher\n(oracle upper bound)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1B365D")

    ax.set_xticks(np.arange(len(cids2)))
    ax.set_xticklabels(labels2, fontsize=8.8)
    ax.set_ylabel("Per-Object 3D DSC (%)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(-5, 118)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("(B) Standalone Interactive Upper Bound\n(N = 75 Organelles; Automatic ResEncM vs. Oracle nnI)", fontsize=10, fontweight="bold", pad=8)
    ax.legend(
        handles=[
            Patch(facecolor="#F5B041", edgecolor="#B9770E", label="Automatic ResEncM"),
            Patch(facecolor="#58D68D", edgecolor="#1E8449", label="nnInteractive v1.0 (oracle box+2)"),
        ],
        fontsize=7.8,
        loc="lower right",
        frameon=True,
        facecolor="white",
    )

    # --- Panel C: N4 Interactive Proofreading Starting from ResEncM Output ---
    ax = axes[1, 0]
    w_dg = n4_data["whole_volume_dense_granules_5u6"]
    ks_w = [r["k_clicks"] for r in w_dg]
    dsc_w = [r["dice"] * 100.0 for r in w_dg]
    ax.plot(ks_w, dsc_w, marker="o", linewidth=2.2, markersize=6, color="#8E44AD", label=r"Whole-vol. dense gran. ($5 \cup 6$)")
    ax.annotate(
        "k=2: 5/5 TP\n(F1 0.833)",
        xy=(2, dsc_w[2]),
        xytext=(3.2, 89.8),
        fontsize=7.8,
        fontweight="bold",
        color="#6C3483",
        arrowprops=dict(arrowstyle="->", color="#6C3483", lw=1.1),
    )

    po = n4_data["per_object_proofreading"]
    ks_o = [0, 1, 2, 3, 4, 5]
    po_series = [
        ("5", "Per-obj. dense gran. (n=5)", "#E67E22", "s"),
        ("2", "Per-obj. mitochondria (n=18)", "#27AE60", "^"),
        ("6", "Per-obj. dense cores (n=5)", "#C0392B", "D"),
    ]
    for cid, lbl, col, mk in po_series:
        ys = [po[cid]["mean_dsc_by_k"][str(k)] * 100.0 for k in ks_o]
        ax.plot(ks_o, ys, marker=mk, linewidth=1.9, markersize=5.5, linestyle="--", color=col, label=lbl)

    ax.set_xticks(range(0, 11))
    ax.set_xlabel("Error-Guided Proofreading Clicks (k)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("3D DSC (%)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(45, 95)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("(C) Interactive Proofreading from ResEncM Output\n(nnInteractive v1.0 Previous-Prediction Channel)", fontsize=10, fontweight="bold", pad=8)
    ax.legend(fontsize=7.6, loc="lower right", frameon=True, facecolor="white")

    # --- Panel D: Monte Carlo Prompt-Jitter Robustness (20 trials/object) ---
    ax = axes[1, 1]
    r2_path = RESULTS_DIR / "reviewer2_phase1_metrics.json"
    if r2_path.exists():
        with open(r2_path, "r", encoding="utf-8") as f:
            exp3 = json.load(f)["prompt_jitter_20_trials"]
        trial_lbl = "20 Trials / Object"
    else:
        exp3 = data["experiment_3_prompt_jitter"]
        trial_lbl = "5 Trials / Object"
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
    ax.set_xticklabels(x_labels, fontsize=8.8)
    ax.set_ylabel("Per-Object 3D DSC (%, Mean ± SD)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(30, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title(f"(D) Monte Carlo Prompt-Jitter\nRobustness ({trial_lbl})", fontsize=10, fontweight="bold", pad=8)
    ax.legend(fontsize=7.8, loc="lower left", frameon=True, facecolor="white")

    plt.tight_layout(w_pad=2.4, h_pad=2.4)
    out_path = FIGURES_DIR / "Figure5_Hybrid_Stats_Jitter.png"
    fig.savefig(out_path, dpi=600, facecolor="white")
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def generate_figure1_2d_overlay():
    img_vol = tifffile.imread(str(DATA_DIR / "platelet-24.tif"))
    base_npz = np.load(RESULTS_DIR / "benchmark_volumes.npz")

    gt = base_npz["c2_gt"].astype(bool)
    pred_pt = base_npz["c2_pt"].astype(bool)
    pred_box = base_npz["c2_box"].astype(bool)
    pred_ref = base_npz["c2_ref"].astype(bool)
    z_slice = int(base_npz["c2_z_best"])
    bbox2d = base_npz["c2_bbox2d"]  # [[z0, z1], [y0, y1], [x0, x1]]
    pt_coord = base_npz["c2_pt_coord"]  # [z, y, x]

    # Crop nicely around the mitochondrion with context
    ys, xs = np.where(gt[z_slice] | pred_ref[z_slice])
    pad = 95
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(img_vol.shape[1], int(ys.max()) + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(img_vol.shape[2], int(xs.max()) + pad)

    raw_crop = img_vol[z_slice, y0:y1, x0:x1].astype(np.float32)
    p1, p99 = np.percentile(raw_crop, [1, 99])
    gray = np.clip((raw_crop - p1) / max(1e-6, p99 - p1), 0.0, 1.0)

    d_pt = dice_score(pred_pt, gt) * 100.0
    d_box = dice_score(pred_box, gt) * 100.0
    d_ref = dice_score(pred_ref, gt) * 100.0

    fig, axes = plt.subplots(1, 5, figsize=(16.0, 3.8), dpi=600, facecolor="white")
    panels = [
        ("(A) Original SBF-SEM\n+ Prompts (Z = 10)", None, None),
        ("(B) Expert Reference\n(3D Ground Truth)", gt[z_slice, y0:y1, x0:x1], "#2ECC71"),
        (f"(C) nnInteractive: 1-Click\n3D DSC = {d_pt:.1f}%", pred_pt[z_slice, y0:y1, x0:x1], "#E74C3C"),
        (f"(D) nnInteractive: 2D Box\n3D DSC = {d_box:.1f}%", pred_box[z_slice, y0:y1, x0:x1], "#F39C12"),
        (f"(E) nnInteractive: Box + 2 Clicks\n3D DSC = {d_ref:.1f}%", pred_ref[z_slice, y0:y1, x0:x1], "#00B4D8"),
    ]

    gt_2d = gt[z_slice, y0:y1, x0:x1]
    for idx, (title, mask_2d, col) in enumerate(panels):
        ax = axes[idx]
        ax.imshow(gray, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        if idx == 0:
            by0, by1 = int(bbox2d[1][0]) - y0, int(bbox2d[1][1]) - y0
            bx0, bx1 = int(bbox2d[2][0]) - x0, int(bbox2d[2][1]) - x0
            ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, edgecolor="#00E5FF", linewidth=1.8))
            ax.scatter([int(pt_coord[2]) - x0], [int(pt_coord[1]) - y0], c="#FF3B30", s=45, marker="o", edgecolors="white", linewidths=0.8, zorder=5)
            # 500 nm scale bar (50 px at 10 nm/px)
            bar_x = 14
            bar_y = gray.shape[0] - 16
            ax.plot([bar_x, bar_x + 50], [bar_y, bar_y], color="white", linewidth=3.0)
            ax.text(bar_x + 25, bar_y - 7, "500 nm", color="white", fontsize=8, fontweight="bold", ha="center", va="bottom",
                    bbox=dict(facecolor="black", alpha=0.45, edgecolor="none", pad=1.2))
        else:
            if mask_2d is not None and mask_2d.any():
                rgba = np.zeros((*mask_2d.shape, 4), dtype=np.float32)
                rgb = matplotlib.colors.to_rgb(col)
                rgba[mask_2d, :3] = rgb
                rgba[mask_2d, 3] = 0.50
                ax.imshow(rgba, interpolation="nearest")
            if idx >= 2 and gt_2d.any():
                ax.contour(gt_2d.astype(float), levels=[0.5], colors=["#7CFC00"], linewidths=1.1)

        ax.set_title(title, fontsize=9.2, fontweight="bold", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CCCCCC")
            sp.set_linewidth(0.8)

    legend_handles = [
        Patch(facecolor="none", edgecolor="#00E5FF", linewidth=1.6, label="2D BBox prompt"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#FF3B30", markeredgecolor="black", markersize=6.5, label="3D click prompt"),
        Line2D([0], [0], color="#7CFC00", linewidth=1.8, label="Expert GT contour"),
        Patch(facecolor="#2ECC71", alpha=0.6, label="Reference mask"),
        Patch(facecolor="#00B4D8", alpha=0.6, label="Box + 2 clicks prediction"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=5, frameon=True, facecolor="#F8F9FA", edgecolor="#D0D7DE", fontsize=8.5, bbox_to_anchor=(0.5, 0.01))
    plt.subplots_adjust(left=0.015, right=0.985, top=0.84, bottom=0.14, wspace=0.06)
    out_path = FIGURES_DIR / "Figure1_2D_Overlay_Clean.png"
    fig.savefig(out_path, dpi=600, facecolor="white")
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def generate_figure2_3d_reconstruction():
    lbl_vol = tifffile.imread(str(DATA_DIR / "platelet-24-labels.tif"))
    resencm_pred = np.load(RESULTS_DIR / "resencm_aniso" / "pred_platelet24_resencm_aniso.npy")

    # Subvolume containing BOTH a detected dense granule (DG #1) and the single dense granule missed by ResEncM (DG #5: z=19-22, y=458-488, x=59-90)
    sl = (slice(None), slice(300, 650), slice(0, 350))
    gt_sub = lbl_vol[sl]
    res_sub = resencm_pred[sl]

    fig = plt.figure(figsize=(13.0, 6.0), dpi=600, facecolor="white")

    panels = [
        (
            1,
            "(A) Expert Reference Standard",
            "platelet-24-labels.tif (Y: 300–650, X: 0–350; includes missed DG)",
            {
                "cell": gt_sub > 0,
                "mito": gt_sub == 2,
                "alpha": gt_sub == 3,
                "ocs": gt_sub == 4,
                "dg": (gt_sub == 5) | (gt_sub == 6),
                "core": gt_sub == 6,
            },
        ),
        (
            2,
            "(B) Supervised nnU-Net v2 ResEncM",
            "Epoch 56 (Fold 0, 50×10×10 nm spacing; MIoU^(org) = 0.590)",
            {
                "cell": res_sub > 0,
                "mito": res_sub == 2,
                "alpha": res_sub == 3,
                "ocs": res_sub == 4,
                "dg": (res_sub == 5) | (res_sub == 6),
                "core": res_sub == 6,
            },
        ),
    ]

    for col_idx, title, subtitle, mdict in panels:
        ax = fig.add_subplot(1, 2, col_idx, projection="3d")
        add_mesh(ax, mdict["cell"], color="#5DADE2", alpha=0.10, step_size=3)
        add_mesh(ax, mdict["ocs"], color="#8E44AD", alpha=0.35, step_size=2)
        add_mesh(ax, mdict["alpha"], color="#F4D03F", alpha=0.48, step_size=2)
        add_mesh(ax, mdict["mito"], color="#27AE60", alpha=0.72, step_size=2)
        add_mesh(ax, mdict["dg"], color="#E67E22", alpha=0.95, step_size=1)
        add_mesh(ax, mdict["core"], color="#C0392B", alpha=1.0, step_size=1)
        style_3d_axis(ax, gt_sub.shape, title, subtitle, elev=28, azim=-52)
        # Annotate DG #5 (the single dense granule missed by ResEncM: z=19-22, y=458-488, x=59-90)
        # Crop origin is (z=0, y=300, x=0) -> in µm: x=0.75, y=1.73, z=1.05
        if col_idx == 1:
            ax.text(0.75, 1.73, 1.24, "DG #5\n(GT present)", color="#A04000", fontsize=7.5, fontweight="bold", ha="center", va="bottom")
        else:
            ax.text(0.75, 1.73, 1.24, "DG #5\n(missed)", color="#C0392B", fontsize=7.5, fontweight="bold", ha="center", va="bottom")
            ax.scatter([0.75], [1.73], [1.05], s=95, facecolors="none", edgecolors="#C0392B", linewidths=1.6, linestyle="--")

    legend_handles = [
        Patch(facecolor="#5DADE2", alpha=0.4, label="Cytoplasm (Class 1)"),
        Patch(facecolor="#27AE60", label="Mitochondria (Class 2)"),
        Patch(facecolor="#F4D03F", label="α-granules (Class 3)"),
        Patch(facecolor="#8E44AD", alpha=0.7, label="OCS (Class 4)"),
        Patch(facecolor="#E67E22", label="Dense granules (5 ∪ 6)"),
        Patch(facecolor="#C0392B", label="Dense cores (Class 6, inside granules)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=6, frameon=True, facecolor="#F8F9FA", edgecolor="#D0D7DE", fontsize=8.5, bbox_to_anchor=(0.5, 0.015))
    plt.subplots_adjust(left=0.03, right=0.98, top=0.90, bottom=0.11, wspace=0.10)
    out_path = FIGURES_DIR / "Figure2_3D_Reconstruction_Clean.png"
    fig.savefig(out_path, dpi=600, facecolor="white")
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def generate_figure3_benchmark():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    classes = ["Mito-\nchondria", "α-\ngranules", "OCS", "Whole dense\ngranules", "Dense\ncores"]
    x = np.arange(len(classes))

    with open(RESULTS_DIR / "metrics_summary.json", "r", encoding="utf-8") as f:
        m_sum = json.load(f)["classes"]
    with open(RESULTS_DIR / "advanced_improvements.json", "r", encoding="utf-8") as f:
        adv_sum = json.load(f)["classes"]
    with open(RESULTS_DIR / "resencm_aniso" / "resencm_full_evaluation.json", "r", encoding="utf-8") as f:
        res_sum = json.load(f)["largest_object_boundary_morpho"]

    cids_org = ["2", "3", "4", "5", "6"]
    # Table 3: nnInteractive per-object mean DSC (top-3 per class on platelet-24)
    c1_click = [round(m_sum[c]["mean_dice_1click"] * 100.0, 1) for c in cids_org]
    c2_box = [round(m_sum[c]["mean_dice_bbox2d"] * 100.0, 1) for c in cids_org]
    c3_box2 = [round(m_sum[c]["mean_dice_bbox_plus_2clicks"] * 100.0, 1) for c in cids_org]

    # Table 4: Direct same-object comparison (largest object per class: ResEncM vs nnInteractive v1.0)
    nn_same = [round(res_sum[c]["dice"] * 100.0, 1) for c in cids_org]
    nni_same = [round(adv_sum[c]["baseline_bbox_plus_2clicks_dice"] * 100.0, 1) for c in cids_org]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=600, facecolor="white")

    # Panel A: Prompt ablation
    ax = axes[0]
    w = 0.25
    ax.bar(x - w, c1_click, width=w, color="#BDC3C7", label="1-Click")
    ax.bar(x, c2_box, width=w, color="#5DADE2", label="2D Box")
    ax.bar(x + w, c3_box2, width=w, color="#1F618D", label="2D Box + 2 Clicks")
    ax.axhline(85.0, color="#7F8C8D", linestyle="--", linewidth=1.0, label="85% target")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=8.5)
    ax.set_ylabel("Mean Per-Object 3D DSC (%)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 102)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("(A) nnInteractive v1.0 Prompt Ablation\n(3 Largest Objects / Class, platelet-24)", fontsize=10, fontweight="bold", pad=8)
    ax.legend(fontsize=8, loc="upper left", ncol=2, frameon=True, facecolor="white")

    # Panel B: Direct same-object comparison (ResEncM vs nnInteractive v1.0)
    ax = axes[1]
    w2 = 0.34
    b1 = ax.bar(x - w2 / 2, nn_same, width=w2, color="#E67E22", label="nnU-Net v2 ResEncM (same object)")
    b2 = ax.bar(x + w2 / 2, nni_same, width=w2, color="#27AE60", label="nnInteractive v1.0 (box + 2 clicks)")
    for i in range(len(classes)):
        diff = nni_same[i] - nn_same[i]
        col = "#1E8449" if diff >= 0 else "#D35400"
        top = max(nn_same[i], nni_same[i]) + 2.0
        ax.text(x[i], top, f"{diff:+.1f} pp", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=8.5)
    ax.set_ylabel("Single-Object 3D DSC (%)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 106)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("(B) Head-to-Head Same-Object Comparison\n(Largest Object / Class; Δ = nnInteractive − ResEncM)", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(fontsize=8, loc="upper left", frameon=True, facecolor="white")

    plt.tight_layout(w_pad=2.5)
    out_path = FIGURES_DIR / "Figure3_Benchmark_Clean.png"
    fig.savefig(out_path, dpi=600, facecolor="white")
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def generate_figure_s2_interaction_curve():
    r2_path = RESULTS_DIR / "reviewer2_phase1_metrics.json"
    if not r2_path.exists():
        return
    with open(r2_path, "r", encoding="utf-8") as f:
        curve = json.load(f)["interaction_curve_1_to_10_clicks"]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=600, facecolor="white")
    xs = [0, 1, 2, 3, 5, 8, 10]
    series = [
        ("5", "Whole dense granules (n = 3)", "#E67E22", "o"),
        ("2", "Mitochondria (n = 3)", "#27AE60", "s"),
        ("6", "Dense granule cores (n = 3)", "#C0392B", "^"),
        ("3", "α-granules, unsplit clusters (n = 3)", "#2980B9", "D"),
    ]
    for cid, lbl, col, mk in series:
        r = curve[cid]
        means = [r["mean_dsc_by_clicks"][str(k)] * 100.0 for k in xs]
        sds = [r["sd_dsc_by_clicks"][str(k)] * 100.0 for k in xs]
        ax.errorbar(xs, means, yerr=sds, marker=mk, linewidth=2.0, markersize=6, capsize=3.5, color=col, label=lbl)

    ax.set_xticks(xs)
    ax.set_xticklabels(["Box"] + [f"+{k}" for k in xs[1:]], fontsize=9)
    ax.set_xlabel("Interactive Prompts (2D Bounding Box + Corrective 3D Clicks)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Mean Per-Object 3D DSC (%, Mean ± SD)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(35, 98)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("nnInteractive v1.0 Interaction Curve (platelet-24.tif)", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(fontsize=8.5, loc="lower right", frameon=True, facecolor="white")
    plt.tight_layout()
    out_path = FIGURES_DIR / "FigureS1_Interaction_Curve.png"
    fig.savefig(out_path, dpi=600, facecolor="white")
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


if __name__ == "__main__":
    generate_figure1_2d_overlay()
    generate_figure2_3d_reconstruction()
    generate_figure3_benchmark()
    generate_figure5_3d_comparison()
    generate_figure6_stats()
    generate_figure_s2_interaction_curve()

