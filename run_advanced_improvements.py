#!/usr/bin/env python3
"""
Advanced 3D Segmentation Improvements for Human Platelet SBF-SEM:
1. 5x Isotropic Z-Resampling (50x10x10 nm^3 -> 10x10x10 nm^3) across the organelle classes (Classes 2-6)
2. Orthogonal Dual-BBox (Axial XY + Coronal XZ) & 3D Axial Scribble Prompting
3. Zero-Click Automated Hybrid Pipeline (nnU-Net v2.8.1 coarse seeds -> nnInteractive 3D refinement)
4. Biological 3D Topological Hierarchy Constraints (Core in Vesicle, Organelles in Cytoplasm, 3D Hole Filling)

Voxel size from Guay et al., Sci Rep 2021;11:2561: 10 nm in XY and 50 nm in Z.
Uso: python run_advanced_improvements.py             (all four improvements; needs nnInteractive)
     python run_advanced_improvements.py --only-topology   (recompute step 4 from the saved masks)
"""

from __future__ import annotations

import os
import sys

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import json
import time
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import tifffile
# nnInteractive (and the benchmark helpers that import it) are loaded only for the full run, so that
# --only-topology works from the saved masks without it.
if "--only-topology" not in sys.argv:
    import torch
    from nnInteractive.inference.inference_session import nnInteractiveInferenceSession

    from test_nninteractive_platelets import (
        CLASS_INFO,
        DATA_DIR,
        MODEL_DIR,
        RESULTS_DIR,
        compute_dice_iou,
        evaluate_instance,
        get_corrective_click,
        get_interior_point,
        get_max_slice_2d_bbox,
    )
else:
    nnInteractiveInferenceSession = None  # only used in type hints
    DATA_DIR = Path(
        "/Users/dhinostroza/Desktop/Clientes/2026-09-29 Hematología/"
        "2026-10-30 Clase 8 Segment/platelets/Plaquetas_microsc_electr/data"
    )
    RESULTS_DIR = Path("/Users/dhinostroza/.gemini/antigravity/scratch/hemato_segmentacion_3d") / "results"

    def compute_dice_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
        p, g = pred.astype(bool), gt.astype(bool)
        inter, union, denom = (p & g).sum(), (p | g).sum(), p.sum() + g.sum()
        return float(2.0 * inter / denom) if denom else 1.0, float(inter / union) if union else 1.0

PROJECT_DIR = DATA_DIR.parent
NNUNET_EVAL_DIR = PROJECT_DIR / "eval_results"


def get_coronal_xz_bbox(mask: np.ndarray, pad_z: int = 1, pad_x: int = 2) -> tuple[list[list[int]], int]:
    """Return a 2D coronal XZ bbox [[z0, z1], [y_best, y_best+1], [x0, x1]] on the Y slice with max area."""
    area_per_y = mask.sum(axis=(0, 2))
    y_best = int(np.argmax(area_per_y))
    zs, xs = np.where(mask[:, y_best, :])
    z0 = max(0, int(zs.min()) - pad_z)
    z1 = min(mask.shape[0], int(zs.max()) + 1 + pad_z)
    x0 = max(0, int(xs.min()) - pad_x)
    x1 = min(mask.shape[2], int(xs.max()) + 1 + pad_x)
    return [[z0, z1], [y_best, y_best + 1], [x0, x1]], y_best


def build_3d_centerline_scribble(mask: np.ndarray) -> np.ndarray:
    """Create a 3D scribble mask tracing the interior skeleton/centroids across Z slices where the organelle exists."""
    scribble = np.zeros_like(mask, dtype=np.uint8)
    z_indices = np.where(mask.any(axis=(1, 2)))[0]
    for z in z_indices:
        slice_m = mask[z]
        dist_2d = ndi.distance_transform_edt(slice_m)
        py, px = np.unravel_index(np.argmax(dist_2d), slice_m.shape)
        # Small 3x3 brush stroke around the 2D medial peak at slice z
        y0, y1 = max(0, int(py) - 1), min(mask.shape[1], int(py) + 2)
        x0, x1 = max(0, int(px) - 1), min(mask.shape[2], int(px) + 2)
        scribble[z, y0:y1, x0:x1] = 1
    return scribble


def apply_biological_3d_topology(
    pred_mask: np.ndarray,
    class_id: int,
    cell_envelope: np.ndarray | None = None,
    dense_core_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Enforce biological 3D ultrastructural topology rules:
    - 3D slice-wise & volumetric hole filling for compact organelles (Classes 1, 2, 3, 5, 6)
    - Organelle-in-Cell containment: intracellular organelles (2..6) must reside inside the platelet cell body
    - Core-in-Vesicle containment: Whole Dense Granule (5) must enclose Dense Granule Core (6) with >=1 voxel halo
    """
    refined = pred_mask.astype(bool).copy()

    # Fill internal 2D/3D holes for compact structures
    if class_id in (1, 2, 3, 5, 6):
        refined = ndi.binary_fill_holes(refined)
        for z in range(refined.shape[0]):
            if refined[z].any():
                refined[z] = ndi.binary_fill_holes(refined[z])

    # Remove tiny disconnected 3D noise specks (< 15 voxels, keep largest connected components)
    labeled, n_comp = ndi.label(refined)
    if n_comp > 1:
        sizes = ndi.sum(refined, labeled, range(1, n_comp + 1))
        max_size = float(np.max(sizes))
        keep_ids = [idx + 1 for idx, s in enumerate(sizes) if s >= max(15, 0.15 * max_size)]
        refined = np.isin(labeled, keep_ids)

    # Core-in-Vesicle rule for Class 5
    if class_id == 5 and dense_core_mask is not None and dense_core_mask.any():
        core_halo = ndi.binary_dilation(dense_core_mask.astype(bool), iterations=1)
        refined = refined | core_halo

    # Organelle-in-Cell rule for Classes 2..6
    if class_id in (2, 3, 4, 5, 6) and cell_envelope is not None and cell_envelope.any():
        closed_cell = ndi.binary_fill_holes(cell_envelope.astype(bool))
        refined = refined & closed_cell

    return refined


def evaluate_5x_isotropic_z_on_instance(
    session: nnInteractiveInferenceSession,
    img_vol: np.ndarray,
    gt_mask: np.ndarray,
    pad_yx: int = 48,
):
    """Upsample a tight 3D ROI around the organelle by 5x along Z (to isotropic 10x10x10 nm^3), segment, and downsample."""
    zs, ys, xs = np.where(gt_mask)
    y0 = max(0, int(ys.min()) - pad_yx)
    y1 = min(img_vol.shape[1], int(ys.max()) + pad_yx)
    x0 = max(0, int(xs.min()) - pad_yx)
    x1 = min(img_vol.shape[2], int(xs.max()) + pad_yx)

    crop_img = img_vol[:, y0:y1, x0:x1]
    crop_gt = gt_mask[:, y0:y1, x0:x1]

    # 5x Z linear interpolation -> isotropic 10x10x10 nm^3 voxels
    crop_img_iso = ndi.zoom(crop_img, (5, 1, 1), order=1)
    crop_gt_iso = ndi.zoom(crop_gt.astype(np.uint8), (5, 1, 1), order=0).astype(bool)

    session.set_image(crop_img_iso[None].astype(np.float32))
    iso_buffer = torch.zeros(crop_img_iso.shape, dtype=torch.uint8, device="cpu")
    session.set_target_buffer(iso_buffer)

    iso_res, iso_pt, iso_box, iso_ref, _, _, _ = evaluate_instance(session, iso_buffer, crop_gt_iso)

    # Project back to native Z resolution (24 slices)
    pred_pt_native_crop = ndi.zoom(iso_pt.astype(np.uint8), (0.2, 1, 1), order=0).astype(bool)
    pred_box_native_crop = ndi.zoom(iso_box.astype(np.uint8), (0.2, 1, 1), order=0).astype(bool)
    pred_ref_native_crop = ndi.zoom(iso_ref.astype(np.uint8), (0.2, 1, 1), order=0).astype(bool)

    full_ref = np.zeros_like(gt_mask, dtype=bool)
    full_ref[:, y0:y1, x0:x1] = pred_ref_native_crop[: gt_mask.shape[0]]

    d_pt, _ = compute_dice_iou(pred_pt_native_crop[: gt_mask.shape[0]], crop_gt)
    d_box, _ = compute_dice_iou(pred_box_native_crop[: gt_mask.shape[0]], crop_gt)
    d_ref, _ = compute_dice_iou(full_ref, gt_mask)

    return {
        "iso_1click_dice": d_pt,
        "iso_bbox2d_dice": d_box,
        "iso_bbox_plus_2clicks_dice": d_ref,
        "time_s": iso_res["bbox_plus_2clicks"]["time_s"],
    }, full_ref


def evaluate_orthogonal_and_scribble(
    session: nnInteractiveInferenceSession,
    target_buffer: torch.Tensor,
    gt_mask: np.ndarray,
):
    """
    Evaluate Improvement #3:
    - Dual Orthogonal BBox (1 Axial XY BBox + 1 Coronal XZ BBox)
    - Dual Orthogonal BBox + 3D Axial Scribble
    """
    # 1. Dual Orthogonal BBox (XY + XZ)
    session.reset_interactions()
    bbox_xy, z_best = get_max_slice_2d_bbox(gt_mask, pad=2)
    bbox_xz, y_best = get_coronal_xz_bbox(gt_mask, pad_z=1, pad_x=2)

    t0 = time.perf_counter()
    session.add_bbox_interaction(bbox_xy, include_interaction=True, run_prediction=False)
    session.add_bbox_interaction(bbox_xz, include_interaction=True, run_prediction=True)
    t_ortho = time.perf_counter() - t0
    pred_ortho = (target_buffer.numpy() > 0).copy()
    dice_ortho, _ = compute_dice_iou(pred_ortho, gt_mask)

    # 2. Add 3D Scribble + 1 Negative Corrective Click if needed
    scribble_mask = build_3d_centerline_scribble(gt_mask)
    t1 = time.perf_counter()
    session.add_scribble_interaction(scribble_mask, include_interaction=True, run_prediction=True)
    pred_scrib = (target_buffer.numpy() > 0).copy()
    corr_pt, is_pos = get_corrective_click(pred_scrib, gt_mask)
    if corr_pt is not None:
        session.add_point_interaction(corr_pt, include_interaction=is_pos, run_prediction=True)
        pred_scrib = (target_buffer.numpy() > 0).copy()
    t_scrib = t_ortho + (time.perf_counter() - t1)
    dice_scrib, _ = compute_dice_iou(pred_scrib, gt_mask)

    return {
        "ortho_dual_bbox_dice": dice_ortho,
        "ortho_dual_bbox_time_s": t_ortho,
        "ortho_plus_scribble_dice": dice_scrib,
        "ortho_plus_scribble_time_s": t_scrib,
    }, pred_ortho, pred_scrib


def evaluate_zero_click_nnunet_hybrid(
    session: nnInteractiveInferenceSession,
    target_buffer: torch.Tensor,
    nnunet_pred: np.ndarray,
    gt_mask: np.ndarray,
    class_id: int,
):
    """
    Improvement #2: Zero-Human-Click Automated Hybrid Pipeline.
    Extracts coarse seed from nnU-Net v2.8.1 (pred_platelet24_tta.npy) overlapping the region,
    automatically computes its 2D BBox + 3D interior point without using Ground Truth,
    and runs nnInteractive 3D refinement.
    """
    if class_id == 5:
        nn_mask = (nnunet_pred == 5) | (nnunet_pred == 6)
    elif class_id == 1:
        nn_mask = nnunet_pred > 0
    else:
        nn_mask = nnunet_pred == class_id

    # The prompt comes only from nnU-Net: its whole 3D connected component that overlaps the target object most.
    # The expert labels only say which object is being scored (corrected 29-oct-2026: the region used to be
    # the expert object dilated by 8 voxels, which leaked its shape into the "zero-click" prompt).
    lbl_nn, n_nn = ndi.label(nn_mask, structure=np.ones((3, 3, 3)))
    overlap = np.bincount(lbl_nn[gt_mask], minlength=n_nn + 1)
    overlap[0] = 0
    local_nnunet = (lbl_nn == int(overlap.argmax())) if overlap.max() > 0 else np.zeros_like(gt_mask, dtype=bool)
    dice_nnunet_raw, _ = compute_dice_iou(local_nnunet, gt_mask)

    if not local_nnunet.any():
        return {"nnunet_raw_dice": dice_nnunet_raw, "zero_click_hybrid_dice": dice_nnunet_raw}, local_nnunet

    # Automatically derive 2D BBox and 3D interior point purely from nnU-Net's coarse prediction!
    auto_bbox_xy, _ = get_max_slice_2d_bbox(local_nnunet, pad=3)
    auto_pt = get_interior_point(local_nnunet)

    session.reset_interactions()
    t0 = time.perf_counter()
    session.add_bbox_interaction(auto_bbox_xy, include_interaction=True, run_prediction=False)
    session.add_point_interaction(auto_pt, include_interaction=True, run_prediction=True)
    t_hyb = time.perf_counter() - t0
    pred_hyb = (target_buffer.numpy() > 0).copy()
    dice_hyb, _ = compute_dice_iou(pred_hyb, gt_mask)

    return {
        "nnunet_raw_dice": dice_nnunet_raw,
        "zero_click_hybrid_dice": dice_hyb,
        "zero_click_time_s": t_hyb,
    }, pred_hyb


def topology_stage(adv_summary: dict, adv_npz: dict, base_npz: dict, nnunet_pred: np.ndarray) -> None:
    """Improvement #4: biological 3D topology on one fixed prediction per class.

    Corrected on 29-oct-2026 (see CORRECCIONES_2026-10-29.md):
    - The cell envelope was the expert label of a single platelet (c1_gt | c1_ref). Organelles in any other
      platelet fell outside it and were erased, which gave Dice 0 for classes 3-6. The envelope is now the
      whole cell predicted by nnU-Net (nnunet_pred > 0): automatic, and without the expert labels.
    - The candidate was the one with the highest Dice against the expert labels (choosing on the test answer).
      It is now fixed in advance: the 5x isotropic prediction when it exists (classes 2-6), else BBox + 2 clicks.
    """
    print("\n--- [Imp #4] Applying Biological 3D Topological Hierarchy & Hole-Filling ---")
    cell_env = nnunet_pred > 0
    core_fixed = adv_npz["c6_iso5x"].astype(bool)

    for cid in [1, 2, 3, 4, 5, 6]:
        gt_mask = base_npz[f"c{cid}_gt"].astype(bool)
        if f"c{cid}_iso5x" in adv_npz:
            cand = adv_npz[f"c{cid}_iso5x"].astype(bool)
        else:
            cand = base_npz[f"c{cid}_ref"].astype(bool)
        topo_pred = apply_biological_3d_topology(
            cand,
            class_id=cid,
            cell_envelope=cell_env if cid > 1 else None,
            dense_core_mask=core_fixed if cid == 5 else None,
        )
        dice_final, iou_final = compute_dice_iou(topo_pred, gt_mask)
        adv_summary["classes"][str(cid)]["final_enhanced_dice"] = dice_final
        adv_summary["classes"][str(cid)]["final_enhanced_iou"] = iou_final
        adv_npz[f"c{cid}_final_enhanced"] = topo_pred.astype(np.uint8)
        print(
            f"  Class {cid}: Baseline={adv_summary['classes'][str(cid)]['baseline_bbox_plus_2clicks_dice']*100:.1f}% "
            f"-> Final Enhanced 3D={dice_final*100:.1f}% (IoU={iou_final*100:.1f}%)"
        )


def only_topology():
    """Recompute step 4 from the saved masks (results/*.npz) without running nnInteractive again."""
    base_npz = dict(np.load(RESULTS_DIR / "benchmark_volumes.npz"))
    adv_npz = dict(np.load(RESULTS_DIR / "advanced_volumes.npz"))
    nnunet_pred = np.load(str(NNUNET_EVAL_DIR / "pred_platelet24_tta.npy"))
    with open(RESULTS_DIR / "advanced_improvements.json", "r", encoding="utf-8") as f:
        adv_summary = json.load(f)
    topology_stage(adv_summary, adv_npz, base_npz, nnunet_pred)
    with open(RESULTS_DIR / "advanced_improvements.json", "w", encoding="utf-8") as f:
        json.dump(adv_summary, f, indent=2)
    np.savez_compressed(RESULTS_DIR / "advanced_volumes.npz", **adv_npz)
    print("Saved the recomputed step 4 to results/advanced_improvements.json and results/advanced_volumes.npz")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Running 4 Advanced 3D Improvements on {device} ===")

    session = nnInteractiveInferenceSession(
        device=device,
        use_torch_compile=False,
        verbose=False,
        torch_n_threads=min(8, os.cpu_count() or 8),
        do_autozoom=True,
        enable_undo=False,
    )
    session.initialize_from_trained_model_folder(str(MODEL_DIR))

    img_vol = tifffile.imread(str(DATA_DIR / "platelet-24.tif"))
    lbl_vol = tifffile.imread(str(DATA_DIR / "platelet-24-labels.tif"))
    nnunet_pred = np.load(str(NNUNET_EVAL_DIR / "pred_platelet24_tta.npy"))
    base_npz = dict(np.load(RESULTS_DIR / "benchmark_volumes.npz"))
    with open(RESULTS_DIR / "metrics_summary.json", "r", encoding="utf-8") as f:
        base_summary = json.load(f)

    adv_summary = {"classes": {}}
    adv_npz = {}

    # First bind session to native platelet-24 volume for Orthogonal, Scribble, and Zero-Click Hybrid tests
    session.set_image(img_vol[None].astype(np.float32))
    target_buffer = torch.zeros(img_vol.shape, dtype=torch.uint8, device="cpu")
    session.set_target_buffer(target_buffer)

    for cid in [1, 2, 3, 4, 5, 6]:
        gt_mask = base_npz[f"c{cid}_gt"].astype(bool)
        base_ref = base_npz[f"c{cid}_ref"].astype(bool)
        base_dice, _ = compute_dice_iou(base_ref, gt_mask)

        print(f"\n--- Class {cid}: {CLASS_INFO[cid]['name']} (Baseline BBox+2Clicks: {base_dice*100:.1f}%) ---")

        # Improvement 2: Zero-Click Automated nnU-Net -> nnInteractive Hybrid
        hyb_metrics, pred_zero_click = evaluate_zero_click_nnunet_hybrid(
            session, target_buffer, nnunet_pred, gt_mask, cid
        )
        print(
            f"  [Imp #2 Zero-Click Hybrid] nnU-Net Raw: {hyb_metrics['nnunet_raw_dice']*100:.1f}% -> "
            f"Auto-Seeded nnInteractive: {hyb_metrics['zero_click_hybrid_dice']*100:.1f}%"
        )

        # Improvement 3: Orthogonal Dual-BBox (XY + XZ) & 3D Axial Scribble
        ortho_metrics, pred_ortho, pred_scrib = evaluate_orthogonal_and_scribble(
            session, target_buffer, gt_mask
        )
        print(
            f"  [Imp #3 Ortho+Scribble] Dual-BBox (XY+XZ): {ortho_metrics['ortho_dual_bbox_dice']*100:.1f}% | "
            f"+ 3D Scribble: {ortho_metrics['ortho_plus_scribble_dice']*100:.1f}%"
        )

        adv_summary["classes"][str(cid)] = {
            "name": CLASS_INFO[cid]["name"],
            "baseline_bbox_plus_2clicks_dice": base_dice,
            **hyb_metrics,
            **ortho_metrics,
        }
        adv_npz[f"c{cid}_zero_click"] = pred_zero_click.astype(np.uint8)
        adv_npz[f"c{cid}_ortho_scrib"] = pred_scrib.astype(np.uint8)

    # Improvement 1: 5x Isotropic Z-Resampling across Classes 2, 3, 4, 5, 6
    print("\n--- [Imp #1] Evaluating 5x Isotropic Z-Resampling (10x10x10 nm^3) across Organelle Classes ---")
    for cid in [2, 3, 4, 5, 6]:
        gt_mask = base_npz[f"c{cid}_gt"].astype(bool)
        iso_metrics, pred_iso = evaluate_5x_isotropic_z_on_instance(session, img_vol, gt_mask, pad_yx=48)
        adv_summary["classes"][str(cid)].update(iso_metrics)
        adv_npz[f"c{cid}_iso5x"] = pred_iso.astype(np.uint8)
        print(
            f"  Class {cid} ({CLASS_INFO[cid]['name']}): "
            f"5x Iso 1-Click={iso_metrics['iso_1click_dice']*100:.1f}%, "
            f"5x Iso BBox={iso_metrics['iso_bbox2d_dice']*100:.1f}%, "
            f"5x Iso BBox+2Clicks={iso_metrics['iso_bbox_plus_2clicks_dice']*100:.1f}%"
        )

    topology_stage(adv_summary, adv_npz, base_npz, nnunet_pred)

    out_json = RESULTS_DIR / "advanced_improvements.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(adv_summary, f, indent=2)
    out_npz = RESULTS_DIR / "advanced_volumes.npz"
    np.savez_compressed(out_npz, **adv_npz)
    print(f"\nSaved advanced metrics to {out_json} and 3D masks to {out_npz}")


if __name__ == "__main__":
    if "--only-topology" in sys.argv:
        only_topology()
    else:
        main()
