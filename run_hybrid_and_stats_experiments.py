#!/usr/bin/env python3
"""
Sequential Experiments 1, 2, and 3 for platelet_em_3d (platelet-24.tif):
  1. Whole-Volume Automated Click-Free Hybrid Pipeline (nnU-Net v2.8.1 seeds -> nnInteractive v2.1)
     comparing nnU-Net alone vs. Hybrid (native) vs. Hybrid (5x isotropic Z) on full-volume DSC & volume recovery.
  2. Expanded Per-Object Evaluation across ALL compact organelle objects in platelet-24.tif
     with 95% bootstrap CIs and paired Wilcoxon signed-rank tests (nnInteractive vs. nnU-Net).
  3. Human-Like Prompt Jitter / Robustness Test (±10% and ±15% bbox margin jitter + ±1 Z-slice + ±3 px click jitter).

Outputs:
  - results/hybrid_and_stats_results.json
  - results/hybrid_platelet24_pred.npz
"""

from __future__ import annotations

import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
from scipy.stats import wilcoxon
import tifffile
import torch
from nnInteractive.inference.inference_session import nnInteractiveInferenceSession

# Paths
PROJECT_DIR = Path(
    "/Users/dhinostroza/Desktop/Clientes/2026-08-26 U Indoamérica/"
    "2026-09-29 Clases Hematología/2026-10-30 Clase 8 Segment/"
    "Plaquetas_microsc_electr"
)
DATA_DIR = PROJECT_DIR / "data"
NNUNET_EVAL_DIR = PROJECT_DIR / "eval_results"
WORKSPACE_DIR = Path(__file__).resolve().parent
MODEL_DIR = WORKSPACE_DIR / "models" / "models" / "nnInteractive_v2.1"
RESULTS_DIR = WORKSPACE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

VOXEL_VOLUME_UM3 = 5e-6  # 50 x 10 x 10 nm^3 = 5000 nm^3 = 5e-6 um^3


def compute_dice_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    p = pred.astype(bool)
    g = gt.astype(bool)
    inter = int(np.logical_and(p, g).sum())
    union = int(np.logical_or(p, g).sum())
    denom = int(p.sum() + g.sum())
    dice = (2.0 * inter / denom) if denom > 0 else 1.0
    iou = (inter / union) if union > 0 else 1.0
    return float(dice), float(iou)


def padded_edt(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask.astype(bool), pad_width=1, mode="constant", constant_values=False)
    dist = ndi.distance_transform_edt(padded, sampling=(3.0, 1.0, 1.0))
    return dist[1:-1, 1:-1, 1:-1]


def get_interior_point(mask: np.ndarray) -> tuple[int, int, int]:
    dist = padded_edt(mask)
    idx = np.unravel_index(np.argmax(dist), mask.shape)
    return int(idx[0]), int(idx[1]), int(idx[2])


def get_max_slice_2d_bbox(mask: np.ndarray, pad: int = 2) -> tuple[list[list[int]], int]:
    area_per_z = mask.sum(axis=(1, 2))
    z_best = int(np.argmax(area_per_z))
    ys, xs = np.where(mask[z_best])
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(mask.shape[1], int(ys.max()) + 1 + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(mask.shape[2], int(xs.max()) + 1 + pad)
    return [[z_best, z_best + 1], [y0, y1], [x0, x1]], z_best


def get_corrective_click(pred: np.ndarray, gt: np.ndarray) -> tuple[tuple[int, int, int] | None, bool]:
    fn_mask = np.logical_and(gt, ~pred)
    fp_mask = np.logical_and(pred, ~gt)
    fn_dist = padded_edt(fn_mask) if fn_mask.any() else np.zeros_like(gt, dtype=np.float32)
    fp_dist = padded_edt(fp_mask) if fp_mask.any() else np.zeros_like(gt, dtype=np.float32)
    max_fn, max_fp = float(fn_dist.max()), float(fp_dist.max())
    if max_fn == 0 and max_fp == 0:
        return None, True
    if max_fn >= max_fp:
        pt = np.unravel_index(np.argmax(fn_dist), gt.shape)
        return (int(pt[0]), int(pt[1]), int(pt[2])), True
    pt = np.unravel_index(np.argmax(fp_dist), gt.shape)
    return (int(pt[0]), int(pt[1]), int(pt[2])), False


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


def get_class_mask(vol: np.ndarray, class_id: int) -> np.ndarray:
    if class_id == 5:
        return (vol == 5) | (vol == 6)
    if class_id == 1:
        return vol > 0
    return vol == class_id


def init_session(model_dir: Path = MODEL_DIR) -> nnInteractiveInferenceSession:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[INFO] Initializing {model_dir.name} on device={device} from {model_dir}")
    session = nnInteractiveInferenceSession(
        device=device,
        use_torch_compile=False,
        verbose=False,
        torch_n_threads=min(8, os.cpu_count() or 8),
        do_autozoom=True,
        enable_undo=False,
    )
    session.initialize_from_trained_model_folder(str(model_dir))
    return session


def refine_seed_native(
    session: nnInteractiveInferenceSession,
    target_buffer: torch.Tensor,
    seed_mask: np.ndarray,
) -> np.ndarray:
    session.reset_interactions()
    bbox, _ = get_max_slice_2d_bbox(seed_mask, pad=2)
    pt = get_interior_point(seed_mask)
    session.add_bbox_interaction(bbox, include_interaction=True, run_prediction=True)
    session.add_point_interaction(pt, include_interaction=True, run_prediction=True)
    pred = (target_buffer.numpy() > 0).copy()
    # Keep only component(s) overlapping the seed to prevent runaway leakage
    lbl, n_c = ndi.label(pred, structure=np.ones((3, 3, 3)))
    if n_c > 1:
        ov = np.unique(lbl[seed_mask])
        ov = ov[ov > 0]
        if len(ov) > 0:
            pred = np.isin(lbl, ov)
    return pred


def refine_seed_5x_iso(
    session: nnInteractiveInferenceSession,
    img_vol: np.ndarray,
    seed_mask: np.ndarray,
    pad_yx: int = 48,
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


def run_experiment_1_whole_volume_hybrid(
    session: nnInteractiveInferenceSession,
    img_vol: np.ndarray,
    lbl_vol: np.ndarray,
    nnunet_pred: np.ndarray,
) -> tuple[dict, dict[str, np.ndarray]]:
    print("\n" + "=" * 72)
    print("EXPERIMENT 1: Whole-Volume Automated Click-Free Hybrid Pipeline")
    print("=" * 72)
    t_start = time.perf_counter()

    cell_envelope = ndi.binary_fill_holes(nnunet_pred > 0)
    class_configs = [
        (5, "Whole dense granules (5 U 6)", 8),
        (6, "Dense granule cores (6)", 4),
        (2, "Mitochondria (2)", 25),
        (3, "Alpha granules (3)", 15),
    ]

    results = {}
    saved_masks: dict[str, np.ndarray] = {}

    for class_id, cname, min_vox in class_configs:
        gt_mask = get_class_mask(lbl_vol, class_id)
        nn_mask = get_class_mask(nnunet_pred, class_id)

        lbl_nn, n_nn = ndi.label(nn_mask, structure=np.ones((3, 3, 3)))
        seeds = []
        for comp_id in range(1, n_nn + 1):
            comp = lbl_nn == comp_id
            if int(comp.sum()) >= min_vox:
                seeds.append(comp)

        print(f"\n[Exp 1] {cname}: {len(seeds)} nnU-Net candidate seeds (min {min_vox} vox)")

        # 1a. Native-resolution zero-click hybrid
        session.set_image(img_vol[None].astype(np.float32))
        target_buf = torch.zeros(img_vol.shape, dtype=torch.uint8, device="cpu")
        session.set_target_buffer(target_buf)

        t0 = time.perf_counter()
        hybrid_native = np.zeros_like(gt_mask, dtype=bool)
        for comp in seeds:
            ref = refine_seed_native(session, target_buf, comp)
            ref = ndi.binary_fill_holes(ref) & cell_envelope
            hybrid_native |= ref
        t_native = time.perf_counter() - t0

        # 1b. 5x isotropic Z zero-click hybrid (dense granules, cores, mitochondria — fast & high impact)
        t1 = time.perf_counter()
        hybrid_iso = np.zeros_like(gt_mask, dtype=bool)
        for comp in seeds:
            ref_iso = refine_seed_5x_iso(session, img_vol, comp, pad_yx=48)
            ref_iso = ndi.binary_fill_holes(ref_iso) & cell_envelope
            hybrid_iso |= ref_iso
        t_iso = time.perf_counter() - t1

        d_nn, iou_nn = compute_dice_iou(nn_mask, gt_mask)
        d_nat, iou_nat = compute_dice_iou(hybrid_native, gt_mask)
        d_iso, iou_iso = compute_dice_iou(hybrid_iso, gt_mask)

        gt_vox = int(gt_mask.sum())
        nn_vox = int(nn_mask.sum())
        nat_vox = int(hybrid_native.sum())
        iso_vox = int(hybrid_iso.sum())

        results[str(class_id)] = {
            "class_name": cname,
            "n_nnunet_seeds": len(seeds),
            "gt_voxels": gt_vox,
            "gt_volume_um3": round(gt_vox * VOXEL_VOLUME_UM3, 5),
            "nnunet_dice": round(d_nn, 4),
            "nnunet_iou": round(iou_nn, 4),
            "nnunet_voxels": nn_vox,
            "nnunet_vol_ratio_pct": round(100.0 * nn_vox / gt_vox, 1) if gt_vox else 0.0,
            "hybrid_native_dice": round(d_nat, 4),
            "hybrid_native_iou": round(iou_nat, 4),
            "hybrid_native_voxels": nat_vox,
            "hybrid_native_vol_ratio_pct": round(100.0 * nat_vox / gt_vox, 1) if gt_vox else 0.0,
            "hybrid_native_time_s": round(t_native, 2),
            "hybrid_5x_iso_dice": round(d_iso, 4),
            "hybrid_5x_iso_iou": round(iou_iso, 4),
            "hybrid_5x_iso_voxels": iso_vox,
            "hybrid_5x_iso_vol_ratio_pct": round(100.0 * iso_vox / gt_vox, 1) if gt_vox else 0.0,
            "hybrid_5x_iso_time_s": round(t_iso, 2),
        }
        saved_masks[f"c{class_id}_hybrid_native"] = hybrid_native.astype(np.uint8)
        saved_masks[f"c{class_id}_hybrid_iso"] = hybrid_iso.astype(np.uint8)

        print(
            f"  nnU-Net:       DSC={d_nn*100:.1f}% | Vol={100.0*nn_vox/gt_vox:.1f}% ({nn_vox}/{gt_vox} vox)"
        )
        print(
            f"  Hybrid native: DSC={d_nat*100:.1f}% | Vol={100.0*nat_vox/gt_vox:.1f}% ({nat_vox}/{gt_vox} vox) [{t_native:.1f}s]"
        )
        print(
            f"  Hybrid 5x iso: DSC={d_iso*100:.1f}% | Vol={100.0*iso_vox/gt_vox:.1f}% ({iso_vox}/{gt_vox} vox) [{t_iso:.1f}s]"
        )

    results["total_time_s"] = round(time.perf_counter() - t_start, 2)
    return results, saved_masks


def run_experiment_2_expanded_per_object_stats(
    session: nnInteractiveInferenceSession,
    img_vol: np.ndarray,
    lbl_vol: np.ndarray,
    nnunet_pred: np.ndarray,
) -> dict:
    print("\n" + "=" * 72)
    print("EXPERIMENT 2: Expanded Per-Object Evaluation + Paired Statistics")
    print("=" * 72)
    t_start = time.perf_counter()

    session.set_image(img_vol[None].astype(np.float32))
    target_buf = torch.zeros(img_vol.shape, dtype=torch.uint8, device="cpu")
    session.set_target_buffer(target_buf)

    # Match Table 6 connectivity thresholds for all compact organelle classes
    class_configs = [
        (5, "Whole dense granules (5 U 6)", 15),
        (6, "Dense granule cores (6)", 4),
        (2, "Mitochondria (2)", 350),
        (3, "Alpha granules (3)", 45),
    ]

    results = {}
    for class_id, cname, min_vox in class_configs:
        gt_all = get_class_mask(lbl_vol, class_id)
        nn_all = get_class_mask(nnunet_pred, class_id)

        lbl_gt, n_gt = ndi.label(gt_all, structure=np.ones((3, 3, 3)))
        lbl_nn, n_nn = ndi.label(nn_all, structure=np.ones((3, 3, 3)))

        objects = []
        for cid in range(1, n_gt + 1):
            m = lbl_gt == cid
            vox = int(m.sum())
            if vox >= min_vox:
                objects.append((vox, m))
        objects.sort(key=lambda x: x[0], reverse=True)

        print(f"\n[Exp 2] {cname}: evaluating ALL {len(objects)} objects (min {min_vox} vox)")

        nn_dices, box_dices, box2_dices, vox_list = [], [], [], []
        for idx, (vox, gt_obj) in enumerate(objects):
            # Paired nnU-Net best-overlapping 3D component
            ov = np.bincount(lbl_nn[gt_obj], minlength=n_nn + 1)
            ov[0] = 0
            nn_obj = (lbl_nn == int(ov.argmax())) if ov.max() > 0 else np.zeros_like(gt_obj, dtype=bool)
            d_nn, _ = compute_dice_iou(nn_obj, gt_obj)

            # nnInteractive: 2D box
            session.reset_interactions()
            bbox, _ = get_max_slice_2d_bbox(gt_obj, pad=2)
            session.add_bbox_interaction(bbox, include_interaction=True, run_prediction=True)
            pred_box = (target_buf.numpy() > 0).copy()
            d_box, _ = compute_dice_iou(pred_box, gt_obj)

            # nnInteractive: + 2 corrective clicks
            pred_cur = pred_box
            for _ in range(2):
                pt, is_pos = get_corrective_click(pred_cur, gt_obj)
                if pt is None:
                    break
                session.add_point_interaction(pt, include_interaction=is_pos, run_prediction=True)
                pred_cur = (target_buf.numpy() > 0).copy()
            d_box2, _ = compute_dice_iou(pred_cur, gt_obj)

            nn_dices.append(d_nn)
            box_dices.append(d_box)
            box2_dices.append(d_box2)
            vox_list.append(vox)

        nn_arr = np.asarray(nn_dices)
        box_arr = np.asarray(box_dices)
        box2_arr = np.asarray(box2_dices)
        diffs = box2_arr - nn_arr

        if len(objects) >= 5 and np.any(diffs != 0):
            stat, p_val = wilcoxon(box2_arr, nn_arr, alternative="two-sided")
            p_val = float(p_val)
            stat = float(stat)
        else:
            stat, p_val = None, None

        ci_nn = bootstrap_ci(nn_dices)
        ci_box = bootstrap_ci(box_dices)
        ci_box2 = bootstrap_ci(box2_dices)

        results[str(class_id)] = {
            "class_name": cname,
            "n_objects": len(objects),
            "nnunet_mean": round(float(nn_arr.mean()), 4),
            "nnunet_sd": round(float(nn_arr.std()), 4),
            "nnunet_median": round(float(np.median(nn_arr)), 4),
            "nnunet_iqr": [round(float(np.percentile(nn_arr, 25)), 4), round(float(np.percentile(nn_arr, 75)), 4)],
            "nnunet_ci95": [round(ci_nn[0], 4), round(ci_nn[1], 4)],
            "nni_box_mean": round(float(box_arr.mean()), 4),
            "nni_box_sd": round(float(box_arr.std()), 4),
            "nni_box_ci95": [round(ci_box[0], 4), round(ci_box[1], 4)],
            "nni_box2_mean": round(float(box2_arr.mean()), 4),
            "nni_box2_sd": round(float(box2_arr.std()), 4),
            "nni_box2_median": round(float(np.median(box2_arr)), 4),
            "nni_box2_iqr": [round(float(np.percentile(box2_arr, 25)), 4), round(float(np.percentile(box2_arr, 75)), 4)],
            "nni_box2_ci95": [round(ci_box2[0], 4), round(ci_box2[1], 4)],
            "wilcoxon_stat": stat,
            "wilcoxon_p": p_val,
            "per_object_voxels": vox_list,
            "per_object_nnunet": [round(x, 4) for x in nn_dices],
            "per_object_nni_box": [round(x, 4) for x in box_dices],
            "per_object_nni_box2": [round(x, 4) for x in box2_dices],
        }

        p_str = f"p={p_val:.4g}" if p_val is not None else "n<5"
        print(
            f"  n={len(objects):2d} | nnU-Net: {nn_arr.mean()*100:.1f}% (95% CI {ci_nn[0]*100:.1f}–{ci_nn[1]*100:.1f}%) "
            f"| nnI Box+2: {box2_arr.mean()*100:.1f}% (95% CI {ci_box2[0]*100:.1f}–{ci_box2[1]*100:.1f}%) | Wilcoxon {p_str}"
        )

    results["total_time_s"] = round(time.perf_counter() - t_start, 2)
    return results


def jitter_bbox(bbox: list[list[int]], mask: np.ndarray, frac: float, rng: np.random.Generator) -> list[list[int]]:
    Z, Y, X = mask.shape
    z0 = bbox[0][0]
    y0, y1 = bbox[1]
    x0, x1 = bbox[2]

    # Shift Z by -1, 0, or +1 if object spans multiple Z slices
    z_slices = np.where(mask.any(axis=(1, 2)))[0]
    if len(z_slices) >= 3:
        z_new = int(np.clip(z0 + int(rng.integers(-1, 2)), int(z_slices.min()), int(z_slices.max())))
    else:
        z_new = z0

    h = max(4, y1 - y0)
    w = max(4, x1 - x0)
    dy = max(2, int(round(h * frac)))
    dx = max(2, int(round(w * frac)))

    ny0 = int(np.clip(y0 + int(rng.integers(-dy, dy + 1)), 0, Y - 2))
    ny1 = int(np.clip(y1 + int(rng.integers(-dy, dy + 1)), ny0 + 2, Y))
    nx0 = int(np.clip(x0 + int(rng.integers(-dx, dx + 1)), 0, X - 2))
    nx1 = int(np.clip(x1 + int(rng.integers(-dx, dx + 1)), nx0 + 2, X))
    return [[z_new, z_new + 1], [ny0, ny1], [nx0, nx1]]


def jitter_point(pt: tuple[int, int, int], shape: tuple[int, int, int], px: int, rng: np.random.Generator) -> tuple[int, int, int]:
    Z, Y, X = shape
    z, y, x = pt
    ny = int(np.clip(y + int(rng.integers(-px, px + 1)), 0, Y - 1))
    nx = int(np.clip(x + int(rng.integers(-px, px + 1)), 0, X - 1))
    return (z, ny, nx)


def run_experiment_3_prompt_jitter(
    session: nnInteractiveInferenceSession,
    img_vol: np.ndarray,
    lbl_vol: np.ndarray,
    n_trials: int = 5,
) -> dict:
    print("\n" + "=" * 72)
    print("EXPERIMENT 3: Human-Like Prompt Jitter / Robustness Test")
    print("=" * 72)
    t_start = time.perf_counter()

    session.set_image(img_vol[None].astype(np.float32))
    target_buf = torch.zeros(img_vol.shape, dtype=torch.uint8, device="cpu")
    session.set_target_buffer(target_buf)

    rng = np.random.default_rng(42)
    class_configs = [
        (2, "Mitochondria (2)", 350),
        (3, "Alpha granules (3)", 45),
        (5, "Whole dense granules (5 U 6)", 15),
        (6, "Dense granule cores (6)", 4),
    ]

    results = {}
    for class_id, cname, min_vox in class_configs:
        gt_all = get_class_mask(lbl_vol, class_id)
        lbl_gt, n_gt = ndi.label(gt_all, structure=np.ones((3, 3, 3)))
        objs = []
        for cid in range(1, n_gt + 1):
            m = lbl_gt == cid
            v = int(m.sum())
            if v >= min_vox:
                objs.append((v, m))
        objs.sort(key=lambda x: x[0], reverse=True)
        top3 = [m for _, m in objs[:3]]

        clean_scores, j10_scores, j15_scores = [], [], []
        for gt_obj in top3:
            bbox_clean, _ = get_max_slice_2d_bbox(gt_obj, pad=2)

            # Clean baseline (box + 2 clicks)
            session.reset_interactions()
            session.add_bbox_interaction(bbox_clean, include_interaction=True, run_prediction=True)
            pred = (target_buf.numpy() > 0).copy()
            for _ in range(2):
                pt, is_pos = get_corrective_click(pred, gt_obj)
                if pt is None:
                    break
                session.add_point_interaction(pt, include_interaction=is_pos, run_prediction=True)
                pred = (target_buf.numpy() > 0).copy()
            d_clean, _ = compute_dice_iou(pred, gt_obj)
            clean_scores.append(d_clean)

            # Perturbed trials: ±10% and ±15% bbox + ±1 Z + ±3 px click jitter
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

        c_arr = np.asarray(clean_scores)
        j10_arr = np.asarray(j10_scores)
        j15_arr = np.asarray(j15_scores)
        results[str(class_id)] = {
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
        print(
            f"[Exp 3] {cname}: Clean={c_arr.mean()*100:.1f}% | "
            f"±10% Jitter={j10_arr.mean()*100:.1f}±{j10_arr.std()*100:.1f}% (Δ={results[str(class_id)]['jitter_10pct_drop_pp']:+.1f} pp) | "
            f"±15% Jitter={j15_arr.mean()*100:.1f}±{j15_arr.std()*100:.1f}% (Δ={results[str(class_id)]['jitter_15pct_drop_pp']:+.1f} pp)"
        )

    results["total_time_s"] = round(time.perf_counter() - t_start, 2)
    return results


def main():
    parser = argparse.ArgumentParser(description="Run Experiments 1-3 for platelet_em_3d")
    parser.add_argument(
        "--model",
        default="nnInteractive_v2.1",
        help="Model folder name under models/models/ (e.g. nnInteractive_v1.0 or nnInteractive_v2.1)",
    )
    parser.add_argument(
        "--out-suffix",
        default="",
        help="Optional suffix for output files (e.g. _v2.0 -> hybrid_and_stats_results_v2.0.json)",
    )
    parser.add_argument(
        "--only-exp1",
        action="store_true",
        help="Re-run only Experiment 1 and update the existing output JSON/NPZ (preserving Exp 2 & 3).",
    )
    args = parser.parse_args()

    model_dir = WORKSPACE_DIR / "models" / "models" / args.model
    t_all = time.perf_counter()
    img_vol = tifffile.imread(str(DATA_DIR / "platelet-24.tif"))
    lbl_vol = tifffile.imread(str(DATA_DIR / "platelet-24-labels.tif"))
    nnunet_pred = np.load(str(NNUNET_EVAL_DIR / "pred_platelet24_tta.npy"))
    print(f"[INFO] Loaded platelet-24: img={img_vol.shape}, lbl={lbl_vol.shape}, nnunet={nnunet_pred.shape}")

    session = init_session(model_dir)

    suffix = args.out_suffix
    json_path = RESULTS_DIR / f"hybrid_and_stats_results{suffix}.json"
    npz_path = RESULTS_DIR / f"hybrid_platelet24_pred{suffix}.npz"

    exp1, saved_masks = run_experiment_1_whole_volume_hybrid(session, img_vol, lbl_vol, nnunet_pred)

    if args.only_exp1 and json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            out = json.load(f)
        out["model"] = args.model
        out["experiment_1_whole_volume_hybrid"] = exp1
        out["exp1_rerun_runtime_s"] = round(time.perf_counter() - t_all, 2)
    else:
        exp2 = run_experiment_2_expanded_per_object_stats(session, img_vol, lbl_vol, nnunet_pred)
        exp3 = run_experiment_3_prompt_jitter(session, img_vol, lbl_vol, n_trials=5)
        out = {
            "model": args.model,
            "experiment_1_whole_volume_hybrid": exp1,
            "experiment_2_expanded_per_object_stats": exp2,
            "experiment_3_prompt_jitter": exp3,
            "total_runtime_s": round(time.perf_counter() - t_all, 2),
        }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    np.savez_compressed(npz_path, **saved_masks)

    print(f"\n[DONE] Finished in {time.perf_counter() - t_all:.1f} s.")
    print(f"       JSON: {json_path}")
    print(f"       NPZ:  {npz_path}")


if __name__ == "__main__":
    main()

