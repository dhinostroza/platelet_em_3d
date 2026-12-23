#!/usr/bin/env python3
"""
Comprehensive evaluation of the properly configured anisotropic 3D nnU-Net v2
ResEncM baseline (Dataset002_PlateletsAniso, 50x10x10 nm spacing, Fold 0,
checkpoint_best from Epoch 56) on platelet-24.tif:

  1. Whole-volume DSC, IoU, MIoU^(org), binary cell MIoU (vs. old isotropic nnU-Net & Guay et al.)
  2. Object-level Detection Precision, Recall, F1 at IoU >= 0.25 and >= 0.50
  3. All-object per-object DSC (75 compact organelles) paired against nnInteractive v1.0 (Box+2)
     with 95% bootstrap CIs, win counts, and two-sided Wilcoxon signed-rank tests
  4. Largest-object Boundary Metrics (HD95 nm, NSD@20nm, NSD@50nm) & 3D Morphometrics
  5. Click-free Hybrid Pipeline (ResEncM seeds -> nnInteractive v1.0, native & 5x isotropic Z)
     and combined selective hybrid MIoU^(org)

Outputs:
  - results/resencm_aniso/resencm_full_evaluation.json
  - results/resencm_aniso/hybrid_from_resencm_pred.npz
"""

from __future__ import annotations

import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import json
import time
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
from scipy.stats import wilcoxon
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
NNUNET_OLD_DIR = PROJECT_DIR / "eval_results"
WORKSPACE_DIR = Path(__file__).resolve().parent
MODEL_V1_DIR = WORKSPACE_DIR / "models" / "models" / "nnInteractive_v1.0"
RESULTS_DIR = WORKSPACE_DIR / "results"
OUT_DIR = RESULTS_DIR / "resencm_aniso"

SPACING_NM = (50.0, 10.0, 10.0)
VOXEL_VOL_UM3 = 5e-6


def compute_dice_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    p, g = pred.astype(bool), gt.astype(bool)
    inter = int((p & g).sum())
    union = int((p | g).sum())
    denom = int(p.sum() + g.sum())
    return (2.0 * inter / denom if denom else 1.0), (inter / union if union else 1.0)


def get_class_mask(vol: np.ndarray, class_id: int) -> np.ndarray:
    if class_id == 5:
        return (vol == 5) | (vol == 6)
    if class_id == 1:
        return vol > 0
    return vol == class_id


def padded_edt(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask.astype(bool), 1, mode="constant", constant_values=False)
    dist = ndi.distance_transform_edt(padded, sampling=(3.0, 1.0, 1.0))
    return dist[1:-1, 1:-1, 1:-1]


def get_interior_point(mask: np.ndarray) -> tuple[int, int, int]:
    dist = padded_edt(mask)
    idx = np.unravel_index(np.argmax(dist), mask.shape)
    return int(idx[0]), int(idx[1]), int(idx[2])


def get_max_slice_2d_bbox(mask: np.ndarray, pad: int = 2) -> tuple[list[list[int]], int]:
    z_best = int(np.argmax(mask.sum(axis=(1, 2))))
    ys, xs = np.where(mask[z_best])
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(mask.shape[1], int(ys.max()) + 1 + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(mask.shape[2], int(xs.max()) + 1 + pad)
    return [[z_best, z_best + 1], [y0, y1], [x0, x1]], z_best


def bootstrap_ci(values: list[float], n_boot: int = 10000, seed: int = 42) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) < 2:
        v = float(arr[0]) if len(arr) == 1 else 0.0
        return v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def compute_surface_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    p, g = pred.astype(bool), gt.astype(bool)
    if not p.any() or not g.any():
        return {"hd95_nm": None, "nsd_20nm": 0.0, "nsd_50nm": 0.0}
    struct = ndi.generate_binary_structure(3, 1)
    p_surf = p ^ ndi.binary_erosion(p, structure=struct, border_value=0)
    g_surf = g ^ ndi.binary_erosion(g, structure=struct, border_value=0)
    if not p_surf.any() or not g_surf.any():
        return {"hd95_nm": None, "nsd_20nm": 0.0, "nsd_50nm": 0.0}
    dt_g = ndi.distance_transform_edt(~g_surf, sampling=SPACING_NM)
    dt_p = ndi.distance_transform_edt(~p_surf, sampling=SPACING_NM)
    d_p2g = dt_g[p_surf]
    d_g2p = dt_p[g_surf]
    all_d = np.concatenate([d_p2g, d_g2p])
    hd95 = float(np.percentile(all_d, 95))
    nsd_20 = float(((d_p2g <= 20.0).sum() + (d_g2p <= 20.0).sum()) / (len(d_p2g) + len(d_g2p)))
    nsd_50 = float(((d_p2g <= 50.0).sum() + (d_g2p <= 50.0).sum()) / (len(d_p2g) + len(d_g2p)))
    return {"hd95_nm": round(hd95, 1), "nsd_20nm": round(nsd_20, 4), "nsd_50nm": round(nsd_50, 4)}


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


def compute_object_detection_prf(
    pred_mask: np.ndarray, gt_mask: np.ndarray, min_vox_gt: int, min_vox_pred: int, iou_thr: float
) -> dict:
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


def eval_7class_label_map(pred_vol: np.ndarray, lbl_vol: np.ndarray) -> dict:
    per_class_dice, per_class_iou = {}, {}
    for c in range(7):
        d, iou = compute_dice_iou(pred_vol == c, lbl_vol == c)
        per_class_dice[str(c)] = round(d, 4)
        per_class_iou[str(c)] = round(iou, 4)
    d_dg, iou_dg = compute_dice_iou((pred_vol == 5) | (pred_vol == 6), (lbl_vol == 5) | (lbl_vol == 6))
    miou_org = round(float(np.mean([per_class_iou[str(c)] for c in [2, 3, 4, 5, 6]])), 4)
    miou_all = round(float(np.mean([per_class_iou[str(c)] for c in range(7)])), 4)
    _, iou_bg = compute_dice_iou(pred_vol == 0, lbl_vol == 0)
    _, iou_cell = compute_dice_iou(pred_vol > 0, lbl_vol > 0)
    binary_cell_miou = round(float(0.5 * (iou_bg + iou_cell)), 4)
    return {
        "per_class_dice": per_class_dice,
        "per_class_iou": per_class_iou,
        "whole_dense_granule_5u6_dice": round(d_dg, 4),
        "whole_dense_granule_5u6_iou": round(iou_dg, 4),
        "miou_org": miou_org,
        "miou_all": miou_all,
        "binary_cell_miou": binary_cell_miou,
    }


def refine_seed_native(
    session: nnInteractiveInferenceSession, target_buffer: torch.Tensor, seed_mask: np.ndarray
) -> np.ndarray:
    session.reset_interactions()
    bbox, _ = get_max_slice_2d_bbox(seed_mask, pad=2)
    pt = get_interior_point(seed_mask)
    session.add_bbox_interaction(bbox, include_interaction=True, run_prediction=True)
    session.add_point_interaction(pt, include_interaction=True, run_prediction=True)
    pred = (target_buffer.numpy() > 0).copy()
    lbl, n_c = ndi.label(pred, structure=np.ones((3, 3, 3)))
    if n_c > 1:
        ov = np.unique(lbl[seed_mask])
        ov = ov[ov > 0]
        if len(ov) > 0:
            pred = np.isin(lbl, ov)
    return pred


def refine_seed_5x_iso(
    session: nnInteractiveInferenceSession, img_vol: np.ndarray, seed_mask: np.ndarray, pad_yx: int = 48
) -> np.ndarray:
    _, ys, xs = np.where(seed_mask)
    y0 = max(0, int(ys.min()) - pad_yx)
    y1 = min(img_vol.shape[1], int(ys.max()) + pad_yx)
    x0 = max(0, int(xs.min()) - pad_yx)
    x1 = min(img_vol.shape[2], int(xs.max()) + pad_yx)

    crop_img = img_vol[:, y0:y1, x0:x1]
    crop_seed = seed_mask[:, y0:y1, x0:x1]
    crop_img_iso = ndi.zoom(crop_img, (5, 1, 1), order=1)
    crop_seed_iso = ndi.zoom(crop_seed.astype(np.uint8), (5, 1, 1), order=0).astype(bool)

    session.set_image(crop_img_iso[None].astype(np.float32))
    iso_buf = torch.zeros(crop_img_iso.shape, dtype=torch.uint8, device="cpu")
    session.set_target_buffer(iso_buf)

    bbox_iso, _ = get_max_slice_2d_bbox(crop_seed_iso, pad=2)
    pt_iso = get_interior_point(crop_seed_iso)
    session.add_bbox_interaction(bbox_iso, include_interaction=True, run_prediction=True)
    session.add_point_interaction(pt_iso, include_interaction=True, run_prediction=True)
    pred_iso = (iso_buf.numpy() > 0).copy()

    pred_native_crop = ndi.zoom(pred_iso.astype(np.uint8), (0.2, 1, 1), order=0).astype(bool)
    full_pred = np.zeros_like(seed_mask, dtype=bool)
    full_pred[:, y0:y1, x0:x1] = pred_native_crop[: seed_mask.shape[0]]

    lbl, n_c = ndi.label(full_pred, structure=np.ones((3, 3, 3)))
    if n_c > 1:
        ov = np.unique(lbl[seed_mask])
        ov = ov[ov > 0]
        if len(ov) > 0:
            full_pred = np.isin(lbl, ov)
    return full_pred


def main() -> None:
    t0 = time.perf_counter()
    img_vol = tifffile.imread(DATA_DIR / "platelet-24.tif")
    lbl_vol = tifffile.imread(DATA_DIR / "platelet-24-labels.tif")
    pred_resencm = np.load(OUT_DIR / "pred_platelet24_resencm_aniso.npy")
    pred_old = np.load(NNUNET_OLD_DIR / "pred_platelet24_tta.npy")
    base_npz = dict(np.load(RESULTS_DIR / "benchmark_volumes.npz"))
    with open(RESULTS_DIR / "hybrid_and_stats_results.json") as f:
        v1_stats = json.load(f)

    assert pred_resencm.shape == lbl_vol.shape, f"Shape mismatch: {pred_resencm.shape} vs {lbl_vol.shape}"
    out: dict = {}

    # 1. Whole-volume 7-class metrics
    print("\n=== 1. WHOLE-VOLUME METRICS ===")
    out["whole_volume_old_iso"] = eval_7class_label_map(pred_old, lbl_vol)
    out["whole_volume_resencm_aniso"] = eval_7class_label_map(pred_resencm, lbl_vol)
    print(f"Old iso nnU-Net MIoU^(org): {out['whole_volume_old_iso']['miou_org']:.4f}")
    print(f"ResEncM aniso   MIoU^(org): {out['whole_volume_resencm_aniso']['miou_org']:.4f}")

    # 2. Object-level detection P/R/F1
    print("\n=== 2. OBJECT-LEVEL DETECTION P/R/F1 ===")
    det_configs = [
        (5, "Whole dense granules (5 U 6)", 15, 8),
        (6, "Dense granule cores (6)", 4, 4),
        (2, "Mitochondria (2)", 350, 25),
        (3, "Alpha granules (3)", 45, 15),
    ]
    out["detection_prf"] = {}
    for cid, cname, min_gt, min_pr in det_configs:
        gt_m = get_class_mask(lbl_vol, cid)
        res_m = get_class_mask(pred_resencm, cid)
        old_m = get_class_mask(pred_old, cid)
        out["detection_prf"][str(cid)] = {
            "class_name": cname,
            "old_iso_iou25": compute_object_detection_prf(old_m, gt_m, min_gt, min_pr, 0.25),
            "old_iso_iou50": compute_object_detection_prf(old_m, gt_m, min_gt, min_pr, 0.50),
            "resencm_iou25": compute_object_detection_prf(res_m, gt_m, min_gt, min_pr, 0.25),
            "resencm_iou50": compute_object_detection_prf(res_m, gt_m, min_gt, min_pr, 0.50),
        }
        r50 = out["detection_prf"][str(cid)]["resencm_iou50"]
        o50 = out["detection_prf"][str(cid)]["old_iso_iou50"]
        print(
            f"  {cname:28s} | F1@0.50: {o50['f1']:.3f} -> {r50['f1']:.3f} "
            f"(P={r50['precision']:.3f}, R={r50['recall']:.3f}, TP={r50['tp']}/{r50['n_gt']})"
        )

    # 3. All-object per-object DSC & paired Wilcoxon vs nnInteractive v1.0 (Box+2)
    print("\n=== 3. ALL-OBJECT PAIRED COMPARISON (ResEncM vs nnInteractive v1.0 Box+2) ===")
    out["per_object_vs_nni_v1"] = {}
    for cid, cname, min_gt, _ in det_configs:
        gt_all = get_class_mask(lbl_vol, cid)
        res_all = get_class_mask(pred_resencm, cid)
        lbl_gt, n_gt = ndi.label(gt_all, structure=np.ones((3, 3, 3)))
        lbl_res, n_res = ndi.label(res_all, structure=np.ones((3, 3, 3)))

        objects = []
        for idx in range(1, n_gt + 1):
            m = lbl_gt == idx
            vox = int(m.sum())
            if vox >= min_gt:
                objects.append((vox, m))
        objects.sort(key=lambda x: x[0], reverse=True)

        res_dices = []
        for _, gt_obj in objects:
            ov = np.bincount(lbl_res[gt_obj], minlength=n_res + 1)
            ov[0] = 0
            res_obj = (lbl_res == int(ov.argmax())) if ov.max() > 0 else np.zeros_like(gt_obj, dtype=bool)
            d_res, _ = compute_dice_iou(res_obj, gt_obj)
            res_dices.append(d_res)

        nni_dices = v1_stats["experiment_2_expanded_per_object_stats"][str(cid)]["per_object_nni_box2"]
        assert len(nni_dices) == len(res_dices), f"Object count mismatch for class {cid}"

        res_arr = np.asarray(res_dices)
        nni_arr = np.asarray(nni_dices)
        diffs = nni_arr - res_arr
        nni_wins = int((diffs > 0).sum())
        res_wins = int((diffs < 0).sum())
        stat, p_val = wilcoxon(nni_arr, res_arr, alternative="two-sided") if np.any(diffs != 0) else (None, None)
        ci_res = bootstrap_ci(res_dices)
        ci_nni = bootstrap_ci(nni_dices)
        ci_diff = bootstrap_ci(diffs.tolist())

        out["per_object_vs_nni_v1"][str(cid)] = {
            "class_name": cname,
            "n_objects": len(objects),
            "resencm_mean": round(float(res_arr.mean()), 4),
            "resencm_sd": round(float(res_arr.std()), 4),
            "resencm_median": round(float(np.median(res_arr)), 4),
            "resencm_ci95": [round(ci_res[0], 4), round(ci_res[1], 4)],
            "nni_v1_box2_mean": round(float(nni_arr.mean()), 4),
            "nni_v1_box2_ci95": [round(ci_nni[0], 4), round(ci_nni[1], 4)],
            "mean_diff_nni_minus_resencm": round(float(diffs.mean()), 4),
            "diff_ci95": [round(ci_diff[0], 4), round(ci_diff[1], 4)],
            "nni_wins": nni_wins,
            "resencm_wins": res_wins,
            "wilcoxon_stat": float(stat) if stat is not None else None,
            "wilcoxon_p": float(p_val) if p_val is not None else None,
            "per_object_resencm": [round(x, 4) for x in res_dices],
        }
        print(
            f"  {cname:28s} (n={len(objects):2d}) | ResEncM: {res_arr.mean()*100:.1f}% "
            f"(CI {ci_res[0]*100:.1f}–{ci_res[1]*100:.1f}%) vs nnI v1.0: {nni_arr.mean()*100:.1f}% "
            f"| nnI wins {nni_wins}/{len(objects)} | p={p_val:.3g}"
        )

    # 4. Largest-object Boundary Metrics & 3D Morphometrics
    print("\n=== 4. LARGEST-OBJECT BOUNDARY & MORPHOMETRICS (ResEncM) ===")
    out["largest_object_boundary_morpho"] = {}
    for cid, cname in [(2, "Mitochondrion"), (3, "Alpha granule"), (4, "OCS"), (5, "Whole dense granule"), (6, "Dense core")]:
        gt_obj = base_npz[f"c{cid}_gt"].astype(bool)
        res_all = get_class_mask(pred_resencm, cid)
        lbl_res, n_res = ndi.label(res_all, structure=np.ones((3, 3, 3)))
        ov = np.bincount(lbl_res[gt_obj], minlength=n_res + 1)
        ov[0] = 0
        res_obj = (lbl_res == int(ov.argmax())) if ov.max() > 0 else np.zeros_like(gt_obj, dtype=bool)

        d_res, _ = compute_dice_iou(res_obj, gt_obj)
        surf = compute_surface_metrics(res_obj, gt_obj)
        morph = compute_morphometry(res_obj)
        out["largest_object_boundary_morpho"][str(cid)] = {
            "class_name": cname,
            "dice": round(d_res, 4),
            "surface": surf,
            "morphometry": morph,
        }
        print(
            f"  {cname:20s} | DSC={d_res*100:.1f}% | HD95={surf['hd95_nm']} nm | "
            f"NSD@50nm={surf['nsd_50nm']*100:.1f}% | Vol={morph['volume_um3']:.4f} um3 | Sph={morph['sphericity']:.3f}"
        )

    # 5. Click-free Hybrid Pipeline seeded from Anisotropic ResEncM -> nnInteractive v1.0
    print("\n=== 5. CLICK-FREE HYBRID SEEDED FROM ANISOTROPIC ResEncM (nnInteractive v1.0) ===")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    session = nnInteractiveInferenceSession(
        device=device,
        use_torch_compile=False,
        verbose=False,
        torch_n_threads=min(8, os.cpu_count() or 8),
        do_autozoom=True,
        enable_undo=False,
    )
    session.initialize_from_trained_model_folder(str(MODEL_V1_DIR))

    cell_envelope = ndi.binary_fill_holes(pred_resencm > 0)
    hybrid_results = {}
    saved_masks: dict[str, np.ndarray] = {}

    for cid, cname, min_gt, min_seed in det_configs:
        gt_mask = get_class_mask(lbl_vol, cid)
        seed_all = get_class_mask(pred_resencm, cid)
        lbl_s, n_s = ndi.label(seed_all, structure=np.ones((3, 3, 3)))
        seeds = [lbl_s == i for i in range(1, n_s + 1) if int((lbl_s == i).sum()) >= min_seed]
        print(f"\n  {cname}: {len(seeds)} ResEncM seeds (min {min_seed} vox)")

        session.set_image(img_vol[None].astype(np.float32))
        target_buf = torch.zeros(img_vol.shape, dtype=torch.uint8, device="cpu")
        session.set_target_buffer(target_buf)

        t_nat0 = time.perf_counter()
        hyb_nat = np.zeros_like(gt_mask, dtype=bool)
        for comp in seeds:
            ref = refine_seed_native(session, target_buf, comp)
            hyb_nat |= ndi.binary_fill_holes(ref) & cell_envelope
        t_nat = time.perf_counter() - t_nat0

        t_iso0 = time.perf_counter()
        hyb_iso = np.zeros_like(gt_mask, dtype=bool)
        for comp in seeds:
            ref_iso = refine_seed_5x_iso(session, img_vol, comp, pad_yx=48)
            hyb_iso |= ndi.binary_fill_holes(ref_iso) & cell_envelope
        t_iso = time.perf_counter() - t_iso0

        d_res, iou_res = compute_dice_iou(seed_all, gt_mask)
        d_nat, iou_nat = compute_dice_iou(hyb_nat, gt_mask)
        d_iso, iou_iso = compute_dice_iou(hyb_iso, gt_mask)

        gt_vox = int(gt_mask.sum())
        hybrid_results[str(cid)] = {
            "class_name": cname,
            "n_resencm_seeds": len(seeds),
            "gt_voxels": gt_vox,
            "resencm_dice": round(d_res, 4),
            "resencm_iou": round(iou_res, 4),
            "resencm_vol_ratio_pct": round(100.0 * int(seed_all.sum()) / gt_vox, 1),
            "hybrid_native_dice": round(d_nat, 4),
            "hybrid_native_iou": round(iou_nat, 4),
            "hybrid_native_vol_ratio_pct": round(100.0 * int(hyb_nat.sum()) / gt_vox, 1),
            "hybrid_native_time_s": round(t_nat, 2),
            "hybrid_5x_iso_dice": round(d_iso, 4),
            "hybrid_5x_iso_iou": round(iou_iso, 4),
            "hybrid_5x_iso_vol_ratio_pct": round(100.0 * int(hyb_iso.sum()) / gt_vox, 1),
            "hybrid_5x_iso_time_s": round(t_iso, 2),
        }
        saved_masks[f"c{cid}_hybrid_native"] = hyb_nat.astype(np.uint8)
        saved_masks[f"c{cid}_hybrid_iso"] = hyb_iso.astype(np.uint8)
        print(
            f"    ResEncM: {d_res*100:.1f}% | Hybrid native: {d_nat*100:.1f}% ({t_nat:.1f}s) | "
            f"Hybrid 5x iso: {d_iso*100:.1f}% ({t_iso:.1f}s)"
        )

    out["hybrid_from_resencm"] = hybrid_results
    # Also compute selective hybrid 7-class MIoU^(org) (replacing any class that improved over ResEncM)
    hyb_vol_best = pred_resencm.copy()
    improved_classes = []
    for cid, mkey_nat, mkey_iso in [(2, "c2_hybrid_native", "c2_hybrid_iso"), (5, "c5_hybrid_native", "c5_hybrid_iso"), (6, "c6_hybrid_native", "c6_hybrid_iso")]:
        hr = hybrid_results[str(cid)]
        best_hyb_d = max(hr["hybrid_native_dice"], hr["hybrid_5x_iso_dice"])
        if best_hyb_d > hr["resencm_dice"]:
            improved_classes.append(cid)
            best_mask = saved_masks[mkey_nat if hr["hybrid_native_dice"] >= hr["hybrid_5x_iso_dice"] else mkey_iso].astype(bool)
            if cid == 2:
                hyb_vol_best[hyb_vol_best == 2] = 1
                hyb_vol_best[best_mask] = 2
            elif cid == 5:
                hyb_vol_best[np.isin(hyb_vol_best, [5, 6])] = 1
                hyb_vol_best[best_mask] = 5
                hyb_vol_best[pred_resencm == 6] = 6
            elif cid == 6:
                hyb_vol_best[hyb_vol_best == 6] = 5
                hyb_vol_best[best_mask] = 6
    out["hybrid_from_resencm_selective_7class"] = {
        "improved_classes": improved_classes,
        "metrics": eval_7class_label_map(hyb_vol_best, lbl_vol),
    }
    out["total_time_s"] = round(time.perf_counter() - t0, 2)

    np.savez_compressed(OUT_DIR / "hybrid_from_resencm_pred.npz", **saved_masks)
    with open(OUT_DIR / "resencm_full_evaluation.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Saved to {OUT_DIR / 'resencm_full_evaluation.json'} in {out['total_time_s']}s")


if __name__ == "__main__":
    main()

