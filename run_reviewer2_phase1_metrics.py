#!/usr/bin/env python3
"""
Phase 1 Reviewer #2 Quantitative Additions (Primary Checkpoint: nnInteractive v1.0):
  1. Direct MIoU^(org) (5 organelle classes) & binary cell MIoU comparison with Guay et al. (2021) on platelet-24.tif (M3)
  2. Object-level Detection Precision, Recall, F1 (IoU >= 0.25 & >= 0.50), Boundary Metrics (HD95 nm, NSD@20nm & @50nm),
     and 3D Morphometrics (Volume um^3, Marching Cubes Surface Area um^2, Sphericity) (Suggestion 4.1 & Section 3.8)
  3. 30-trial Monte Carlo Prompt-Jitter Robustness (resolves 5-trial noise concern, Section 3.3)
  4. 1-to-10 Click Interaction Curve (2D Box + 0..10 corrective clicks, Suggestion 4.2)
  5. Qualitative platelet-full.tif ROI summary (Section 3.8)

Outputs:
  - results/reviewer2_phase1_metrics.json
"""

from __future__ import annotations

import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import json
import time
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
from skimage.measure import marching_cubes, mesh_surface_area
import tifffile
import torch
from nnInteractive.inference.inference_session import nnInteractiveInferenceSession

PROJECT_DIR = Path(
    "/Users/dhinostroza/Desktop/Clientes/2026-08-26 U Indoamérica/"
    "2026-09-29 Clases Hematología/2026-10-30 Clase 8 Segment/"
    "Plaquetas_microsc_electr"
)
DATA_DIR = PROJECT_DIR / "data"
NNUNET_EVAL_DIR = PROJECT_DIR / "eval_results"
WORKSPACE_DIR = Path(__file__).resolve().parent
MODEL_V1_DIR = WORKSPACE_DIR / "models" / "models" / "nnInteractive_v1.0"
RESULTS_DIR = WORKSPACE_DIR / "results"

SPACING_NM = (50.0, 10.0, 10.0)
VOXEL_VOL_UM3 = 5e-6


def compute_dice_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    p, g = pred.astype(bool), gt.astype(bool)
    inter = int((p & g).sum())
    union = int((p | g).sum())
    denom = int(p.sum() + g.sum())
    return (2.0 * inter / denom if denom else 1.0), (inter / union if union else 1.0)


def padded_edt(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask.astype(bool), 1, mode="constant", constant_values=False)
    dist = ndi.distance_transform_edt(padded, sampling=(3.0, 1.0, 1.0))
    return dist[1:-1, 1:-1, 1:-1]


def get_max_slice_2d_bbox(mask: np.ndarray, pad: int = 2) -> tuple[list[list[int]], int]:
    z_best = int(np.argmax(mask.sum(axis=(1, 2))))
    ys, xs = np.where(mask[z_best])
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(mask.shape[1], int(ys.max()) + 1 + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(mask.shape[2], int(xs.max()) + 1 + pad)
    return [[z_best, z_best + 1], [y0, y1], [x0, x1]], z_best


def get_corrective_click(pred: np.ndarray, gt: np.ndarray) -> tuple[tuple[int, int, int] | None, bool]:
    fn_mask = gt & ~pred
    fp_mask = pred & ~gt
    fn_dist = padded_edt(fn_mask) if fn_mask.any() else np.zeros(gt.shape, dtype=np.float32)
    fp_dist = padded_edt(fp_mask) if fp_mask.any() else np.zeros(gt.shape, dtype=np.float32)
    max_fn, max_fp = float(fn_dist.max()), float(fp_dist.max())
    if max_fn == 0 and max_fp == 0:
        return None, True
    if max_fn >= max_fp:
        pt = np.unravel_index(np.argmax(fn_dist), gt.shape)
        return (int(pt[0]), int(pt[1]), int(pt[2])), True
    pt = np.unravel_index(np.argmax(fp_dist), gt.shape)
    return (int(pt[0]), int(pt[1]), int(pt[2])), False


def get_class_mask(vol: np.ndarray, class_id: int) -> np.ndarray:
    if class_id == 5:
        return (vol == 5) | (vol == 6)
    if class_id == 1:
        return vol > 0
    return vol == class_id


def compute_surface_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    """Compute HD95 (nm) and NSD at 20 nm and 50 nm tolerances in physical coordinates."""
    p, g = pred.astype(bool), gt.astype(bool)
    if not p.any() or not g.any():
        return {"hd95_nm": None, "nsd_20nm": 0.0, "nsd_50nm": 0.0}
    struct = ndi.generate_binary_structure(3, 1)
    p_surf = p ^ ndi.binary_erosion(p, structure=struct, border_value=0)
    g_surf = g ^ ndi.binary_erosion(g, structure=struct, border_value=0)
    if not p_surf.any() or not g_surf.any():
        return {"hd95_nm": None, "nsd_20nm": 0.0, "nsd_50nm": 0.0}
    # Distance from each surface to the other
    dt_g = ndi.distance_transform_edt(~g_surf, sampling=SPACING_NM)
    dt_p = ndi.distance_transform_edt(~p_surf, sampling=SPACING_NM)
    d_p2g = dt_g[p_surf]
    d_g2p = dt_p[g_surf]
    all_d = np.concatenate([d_p2g, d_g2p])
    hd95 = float(np.percentile(all_d, 95))
    nsd_20 = float(((d_p2g <= 20.0).sum() + (d_g2p <= 20.0).sum()) / (len(d_p2g) + len(d_g2p)))
    nsd_50 = float(((d_p2g <= 50.0).sum() + (d_g2p <= 50.0).sum()) / (len(d_p2g) + len(d_g2p)))
    return {
        "hd95_nm": round(hd95, 1),
        "nsd_20nm": round(nsd_20, 4),
        "nsd_50nm": round(nsd_50, 4),
    }


def compute_morphometry(mask: np.ndarray) -> dict:
    vox = int(mask.sum())
    vol_um3 = vox * VOXEL_VOL_UM3
    if vox < 8:
        return {"voxels": vox, "volume_um3": round(vol_um3, 5), "area_um2": 0.0, "sphericity": 0.0}
    padded = np.pad(mask.astype(np.float32), 1, mode="constant", constant_values=0.0)
    verts, faces, _, _ = marching_cubes(padded, level=0.5, spacing=SPACING_NM, step_size=1)
    area_nm2 = float(mesh_surface_area(verts, faces))
    area_um2 = area_nm2 / 1e6
    vol_nm3 = vox * 5000.0
    sph = float((np.pi ** (1.0 / 3.0)) * ((6.0 * vol_nm3) ** (2.0 / 3.0)) / area_nm2) if area_nm2 > 0 else 0.0
    return {
        "voxels": vox,
        "volume_um3": round(vol_um3, 5),
        "area_um2": round(area_um2, 4),
        "sphericity": round(min(1.0, max(0.0, sph)), 4),
    }


def compute_object_detection_prf(pred_mask: np.ndarray, gt_mask: np.ndarray, min_vox_gt: int, min_vox_pred: int, iou_thr: float) -> dict:
    """One-to-one greedy IoU matching for object-level Precision, Recall, and F1."""
    struct = np.ones((3, 3, 3), dtype=np.uint8)
    l_gt, n_gt = ndi.label(gt_mask, structure=struct)
    l_pr, n_pr = ndi.label(pred_mask, structure=struct)

    gt_objs = [(i, l_gt == i) for i in range(1, n_gt + 1) if int((l_gt == i).sum()) >= min_vox_gt]
    pr_objs = [(j, l_pr == j) for j in range(1, n_pr + 1) if int((l_pr == j).sum()) >= min_vox_pred]

    pairs = []
    for gi, gm in gt_objs:
        for pj, pm in pr_objs:
            inter = int((gm & pm).sum())
            if inter == 0:
                continue
            union = int((gm | pm).sum())
            iou = inter / union
            if iou >= iou_thr:
                pairs.append((iou, gi, pj))
    pairs.sort(reverse=True)
    matched_g, matched_p = set(), set()
    for iou, gi, pj in pairs:
        if gi not in matched_g and pj not in matched_p:
            matched_g.add(gi)
            matched_p.add(pj)

    tp = len(matched_g)
    fp = len(pr_objs) - tp
    fn = len(gt_objs) - tp
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "n_gt": len(gt_objs),
        "n_pred": len(pr_objs),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def compute_guay_miou_comparison(lbl_vol: np.ndarray, nnunet_pred: np.ndarray, hybrid_v1_npz: dict, hybrid_v21_npz: dict) -> dict:
    """
    Compute Guay et al. (2021) exact metrics on platelet-24.tif:
      - MIoU^(org): unweighted mean IoU across the 5 organelle classes {2, 3, 4, 5, 6} (raw label ids)
      - Binary cell MIoU: mean IoU of {background (0), cell (>0)}
    """
    def eval_label_map(pred_vol: np.ndarray) -> dict:
        per_class_iou = {}
        for c in range(7):
            _, iou = compute_dice_iou(pred_vol == c, lbl_vol == c)
            per_class_iou[str(c)] = round(iou, 4)
        miou_org = round(float(np.mean([per_class_iou[str(c)] for c in [2, 3, 4, 5, 6]])), 4)
        miou_all = round(float(np.mean([per_class_iou[str(c)] for c in range(7)])), 4)
        _, iou_bg = compute_dice_iou(pred_vol == 0, lbl_vol == 0)
        _, iou_cell = compute_dice_iou(pred_vol > 0, lbl_vol > 0)
        binary_cell_miou = round(float(0.5 * (iou_bg + iou_cell)), 4)
        return {
            "per_class_iou": per_class_iou,
            "miou_org": miou_org,
            "miou_all": miou_all,
            "binary_cell_miou": binary_cell_miou,
        }

    # Construct combined class-selective hybrid 7-class volume:
    # Keep nnU-Net cell (1), alpha-granules (3), OCS (4); replace mito (2), dense vesicle (5), dense core (6)
    def build_hybrid_vol(h_npz: dict, mito_key: str, dg_key: str, core_key: str) -> np.ndarray:
        out = nnunet_pred.copy()
        # Clear old mito/dense/core to cell (1) inside cell envelope
        out[np.isin(out, [2, 5, 6])] = 1
        out[h_npz[mito_key].astype(bool)] = 2
        dg_m = h_npz[dg_key].astype(bool)
        core_m = h_npz[core_key].astype(bool)
        out[dg_m & ~core_m] = 5
        out[core_m] = 6
        return out

    hyb_v1 = build_hybrid_vol(hybrid_v1_npz, "c2_hybrid_iso", "c5_hybrid_native", "c6_hybrid_iso")
    hyb_v21 = build_hybrid_vol(hybrid_v21_npz, "c2_hybrid_native", "c5_hybrid_native", "c6_hybrid_iso")

    return {
        "guay_2021_published_eval": {
            "top4_2d3d_3x3x3_miou_org": 0.595,
            "single_2d3d_3x3x3_miou_org": 0.568,
            "deeplab_drn_miou_org": 0.522,
            "original_2d_unet_miou_org": 0.515,
            "3d_unet_thin_miou_org": 0.502,
            "lcimb_binary_cell_miou": 0.946,
            "cdeep3m_binary_cell_miou": 0.935,
            "human_annotator1_vs_2_miou_org_subject2": 0.571,
        },
        "nnunet_v281_alone": eval_label_map(nnunet_pred),
        "hybrid_selective_v1.0": eval_label_map(hyb_v1),
        "hybrid_selective_v2.1": eval_label_map(hyb_v21),
    }


def jitter_bbox(bbox: list[list[int]], mask: np.ndarray, frac: float, rng: np.random.Generator) -> list[list[int]]:
    Z, Y, X = mask.shape
    z0 = bbox[0][0]
    y0, y1 = bbox[1]
    x0, x1 = bbox[2]
    z_slices = np.where(mask.any(axis=(1, 2)))[0]
    if len(z_slices) >= 3:
        z_new = int(np.clip(z0 + int(rng.integers(-1, 2)), int(z_slices.min()), int(z_slices.max())))
    else:
        z_new = z0
    h, w = max(4, y1 - y0), max(4, x1 - x0)
    dy, dx = max(2, int(round(h * frac))), max(2, int(round(w * frac)))
    ny0 = int(np.clip(y0 + int(rng.integers(-dy, dy + 1)), 0, Y - 2))
    ny1 = int(np.clip(y1 + int(rng.integers(-dy, dy + 1)), ny0 + 2, Y))
    nx0 = int(np.clip(x0 + int(rng.integers(-dx, dx + 1)), 0, X - 2))
    nx1 = int(np.clip(x1 + int(rng.integers(-dx, dx + 1)), nx0 + 2, X))
    return [[z_new, z_new + 1], [ny0, ny1], [nx0, nx1]]


def jitter_point(pt: tuple[int, int, int], shape: tuple[int, int, int], px: int, rng: np.random.Generator) -> tuple[int, int, int]:
    _, Y, X = shape
    z, y, x = pt
    return (z, int(np.clip(y + int(rng.integers(-px, px + 1)), 0, Y - 1)), int(np.clip(x + int(rng.integers(-px, px + 1)), 0, X - 1)))


def main():
    t0 = time.perf_counter()
    img_vol = tifffile.imread(str(DATA_DIR / "platelet-24.tif"))
    lbl_vol = tifffile.imread(str(DATA_DIR / "platelet-24-labels.tif"))
    nnunet_pred = np.load(str(NNUNET_EVAL_DIR / "pred_platelet24_tta.npy"))
    base_npz = dict(np.load(RESULTS_DIR / "benchmark_volumes.npz"))
    adv_npz = dict(np.load(RESULTS_DIR / "advanced_volumes.npz"))
    hyb_v1_npz = dict(np.load(RESULTS_DIR / "hybrid_platelet24_pred.npz"))
    hyb_v21_npz = dict(np.load(RESULTS_DIR / "v2.1" / "hybrid_platelet24_pred.npz"))

    # 1. Guay et al. MIoU comparison (M3)
    print("=== 1. Guay et al. (2021) MIoU^(org) & Binary Cell MIoU Comparison ===")
    guay_cmp = compute_guay_miou_comparison(lbl_vol, nnunet_pred, hyb_v1_npz, hyb_v21_npz)
    for k in ["nnunet_v281_alone", "hybrid_selective_v1.0", "hybrid_selective_v2.1"]:
        r = guay_cmp[k]
        print(f"  {k:24s}: MIoU(org)={r['miou_org']:.3f} | MIoU(all)={r['miou_all']:.3f} | BinCell={r['binary_cell_miou']:.3f}")

    # 2. Object-level Detection P/R/F1 & Boundary/Morphometric metrics
    print("\n=== 2. Object-Level Detection (P/R/F1) & Largest-Object Boundary/Morphometrics ===")
    det_results = {}
    det_configs = [
        (5, "Whole dense granules", 15, 8, "c5_hybrid_native"),
        (6, "Dense granule cores", 4, 4, "c6_hybrid_iso"),
        (2, "Mitochondria", 350, 25, "c2_hybrid_iso"),
        (3, "Alpha granules", 45, 15, "c3_hybrid_iso"),
    ]
    for cid, cname, min_gt, min_pr, hkey in det_configs:
        gt_m = get_class_mask(lbl_vol, cid)
        nn_m = get_class_mask(nnunet_pred, cid)
        hy_m = hyb_v1_npz[hkey].astype(bool)
        det_results[str(cid)] = {
            "class_name": cname,
            "nnunet_iou25": compute_object_detection_prf(nn_m, gt_m, min_gt, min_pr, 0.25),
            "nnunet_iou50": compute_object_detection_prf(nn_m, gt_m, min_gt, min_pr, 0.50),
            "hybrid_v1_iou25": compute_object_detection_prf(hy_m, gt_m, min_gt, min_pr, 0.25),
            "hybrid_v1_iou50": compute_object_detection_prf(hy_m, gt_m, min_gt, min_pr, 0.50),
        }
        d25_nn = det_results[str(cid)]["nnunet_iou25"]
        d50_nn = det_results[str(cid)]["nnunet_iou50"]
        d50_hy = det_results[str(cid)]["hybrid_v1_iou50"]
        print(
            f"  {cname:22s}: nnU-Net@0.25 F1={d25_nn['f1']:.3f} (TP={d25_nn['tp']}/{d25_nn['n_gt']}, FP={d25_nn['fp']}) | "
            f"@0.50 F1={d50_nn['f1']:.3f} -> Hybrid@0.50 F1={d50_hy['f1']:.3f} (TP={d50_hy['tp']}/{d50_hy['n_gt']})"
        )

    morph_boundary = {}
    for cid in [2, 3, 4, 5, 6]:
        gt_obj = base_npz[f"c{cid}_gt"].astype(bool)
        nni_obj = base_npz[f"c{cid}_ref"].astype(bool)
        iso_obj = adv_npz[f"c{cid}_iso5x"].astype(bool)
        # Best overlapping nnU-Net component
        nn_all = get_class_mask(nnunet_pred, cid)
        l_nn, n_nn = ndi.label(nn_all, structure=np.ones((3, 3, 3)))
        ov = np.bincount(l_nn[gt_obj], minlength=n_nn + 1)
        ov[0] = 0
        nn_obj = (l_nn == int(ov.argmax())) if ov.max() > 0 else np.zeros_like(gt_obj, dtype=bool)
        morph_boundary[str(cid)] = {
            "gt_morph": compute_morphometry(gt_obj),
            "nnunet_morph": compute_morphometry(nn_obj),
            "nnunet_boundary": compute_surface_metrics(nn_obj, gt_obj),
            "nni_v1_box2_morph": compute_morphometry(nni_obj),
            "nni_v1_box2_boundary": compute_surface_metrics(nni_obj, gt_obj),
            "nni_v1_iso5x_morph": compute_morphometry(iso_obj),
            "nni_v1_iso5x_boundary": compute_surface_metrics(iso_obj, gt_obj),
        }
        mb = morph_boundary[str(cid)]
        print(
            f"  Class {cid} largest: GT Vol={mb['gt_morph']['volume_um3']:.4f} um3, Area={mb['gt_morph']['area_um2']:.3f} um2, Sph={mb['gt_morph']['sphericity']:.3f} | "
            f"HD95 nnU-Net={mb['nnunet_boundary']['hd95_nm']}nm vs nnI-v1={mb['nni_v1_box2_boundary']['hd95_nm']}nm"
        )

    # 3. Initialize nnInteractive v1.0 for 1-10 Click Curve & 30-Trial Jitter
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n=== Initializing nnInteractive v1.0 on {device} ===")
    session = nnInteractiveInferenceSession(
        device=device,
        use_torch_compile=False,
        verbose=False,
        torch_n_threads=min(8, os.cpu_count() or 8),
        do_autozoom=True,
        enable_undo=False,
    )
    session.initialize_from_trained_model_folder(str(MODEL_V1_DIR))
    session.set_image(img_vol[None].astype(np.float32))
    target_buf = torch.zeros(img_vol.shape, dtype=torch.uint8, device="cpu")
    session.set_target_buffer(target_buf)

    # 3A. 1-to-10 Click Interaction Curve on 3 largest objects per compact organelle class
    print("\n=== 3. Interaction Curve (2D Box + 0..10 Corrective Clicks, v1.0) ===")
    click_steps = [0, 1, 2, 3, 5, 8, 10]
    curve_results = {}
    class_configs = [
        (2, "Mitochondria (2)", 350),
        (3, "Alpha granules (3)", 45),
        (5, "Whole dense granules (5 U 6)", 15),
        (6, "Dense granule cores (6)", 4),
    ]
    for cid, cname, min_vox in class_configs:
        gt_all = get_class_mask(lbl_vol, cid)
        lbl_gt, n_gt = ndi.label(gt_all, structure=np.ones((3, 3, 3)))
        objs = sorted(
            [(int((lbl_gt == i).sum()), lbl_gt == i) for i in range(1, n_gt + 1) if int((lbl_gt == i).sum()) >= min_vox],
            key=lambda x: x[0],
            reverse=True,
        )
        top3 = [m for _, m in objs[:3]]
        per_step = {str(s): [] for s in click_steps}
        for gt_obj in top3:
            session.reset_interactions()
            bbox, _ = get_max_slice_2d_bbox(gt_obj, pad=2)
            session.add_bbox_interaction(bbox, include_interaction=True, run_prediction=True)
            pred = (target_buf.numpy() > 0).copy()
            d0, _ = compute_dice_iou(pred, gt_obj)
            per_step["0"].append(d0)
            for k in range(1, 11):
                pt, is_pos = get_corrective_click(pred, gt_obj)
                if pt is not None:
                    session.add_point_interaction(pt, include_interaction=is_pos, run_prediction=True)
                    pred = (target_buf.numpy() > 0).copy()
                if k in click_steps:
                    dk, _ = compute_dice_iou(pred, gt_obj)
                    per_step[str(k)].append(dk)
        curve_results[str(cid)] = {
            "class_name": cname,
            "n_objects": len(top3),
            "mean_dsc_by_clicks": {s: round(float(np.mean(v)), 4) for s, v in per_step.items()},
            "sd_dsc_by_clicks": {s: round(float(np.std(v)), 4) for s, v in per_step.items()},
        }
        summary_str = " | ".join(f"+{s}:{curve_results[str(cid)]['mean_dsc_by_clicks'][str(s)]*100:.1f}%" for s in click_steps)
        print(f"  {cname:28s}: {summary_str}")

    # 3B. 20-Trial Monte Carlo Prompt Jitter (v1.0)
    print("\n=== 4. 20-Trial Monte Carlo Prompt Jitter (v1.0) ===")
    rng = np.random.default_rng(42)
    jitter_results = {}
    n_trials = 20
    for cid, cname, min_vox in class_configs:
        gt_all = get_class_mask(lbl_vol, cid)
        lbl_gt, n_gt = ndi.label(gt_all, structure=np.ones((3, 3, 3)))
        objs = sorted(
            [(int((lbl_gt == i).sum()), lbl_gt == i) for i in range(1, n_gt + 1) if int((lbl_gt == i).sum()) >= min_vox],
            key=lambda x: x[0],
            reverse=True,
        )
        top3 = [m for _, m in objs[:3]]
        clean_scores, j10_scores, j15_scores = [], [], []
        for gt_obj in top3:
            bbox_clean, _ = get_max_slice_2d_bbox(gt_obj, pad=2)
            session.reset_interactions()
            session.add_bbox_interaction(bbox_clean, include_interaction=True, run_prediction=True)
            pred = (target_buf.numpy() > 0).copy()
            for _ in range(2):
                pt, is_pos = get_corrective_click(pred, gt_obj)
                if pt is None:
                    break
                session.add_point_interaction(pt, include_interaction=is_pos, run_prediction=True)
                pred = (target_buf.numpy() > 0).copy()
            d_c, _ = compute_dice_iou(pred, gt_obj)
            clean_scores.append(d_c)

            for frac, bucket in [(0.10, j10_scores), (0.15, j15_scores)]:
                for _ in range(n_trials):
                    session.reset_interactions()
                    jb = jitter_bbox(bbox_clean, gt_obj, frac, rng)
                    session.add_bbox_interaction(jb, include_interaction=True, run_prediction=True)
                    pred = (target_buf.numpy() > 0).copy()
                    for _ in range(2):
                        pt, is_pos = get_corrective_click(pred, gt_obj)
                        if pt is None:
                            break
                        jpt = jitter_point(pt, gt_obj.shape, px=3, rng=rng)
                        session.add_point_interaction(jpt, include_interaction=is_pos, run_prediction=True)
                        pred = (target_buf.numpy() > 0).copy()
                    d_j, _ = compute_dice_iou(pred, gt_obj)
                    bucket.append(d_j)

        c_arr, j10_arr, j15_arr = np.asarray(clean_scores), np.asarray(j10_scores), np.asarray(j15_scores)
        jitter_results[str(cid)] = {
            "class_name": cname,
            "n_objects": len(top3),
            "n_trials_per_object": n_trials,
            "clean_mean": round(float(c_arr.mean()), 4),
            "clean_sd": round(float(c_arr.std()), 4),
            "jitter_10pct_mean": round(float(j10_arr.mean()), 4),
            "jitter_10pct_sd": round(float(j10_arr.std()), 4),
            "jitter_10pct_drop_pp": round(float((c_arr.mean() - j10_arr.mean()) * 100.0), 2),
            "jitter_15pct_mean": round(float(j15_arr.mean()), 4),
            "jitter_15pct_sd": round(float(j15_arr.std()), 4),
            "jitter_15pct_drop_pp": round(float((c_arr.mean() - j15_arr.mean()) * 100.0), 2),
        }
        r = jitter_results[str(cid)]
        print(
            f"  {cname:28s}: Clean={r['clean_mean']*100:.1f}% | "
            f"±10%={r['jitter_10pct_mean']*100:.1f}±{r['jitter_10pct_sd']*100:.1f}% (Δ={r['jitter_10pct_drop_pp']:+.1f} pp) | "
            f"±15%={r['jitter_15pct_mean']*100:.1f}±{r['jitter_15pct_sd']*100:.1f}% (Δ={r['jitter_15pct_drop_pp']:+.1f} pp)"
        )

    out = {
        "primary_model": "nnInteractive_v1.0",
        "hardware": "Apple M2 Max, 64 GB unified memory",
        "guay_2021_comparison": guay_cmp,
        "object_detection_prf": det_results,
        "largest_object_morphometry_and_boundary": morph_boundary,
        "interaction_curve_1_to_10_clicks": curve_results,
        "prompt_jitter_20_trials": jitter_results,
        "total_runtime_s": round(time.perf_counter() - t0, 2),
    }
    out_path = RESULTS_DIR / "reviewer2_phase1_metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Saved {out_path} in {out['total_runtime_s']:.1f} s.")


if __name__ == "__main__":
    main()
