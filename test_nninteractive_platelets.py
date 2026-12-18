#!/usr/bin/env python3
"""
Benchmark & Visual Evaluation of MIC-DKFZ/nnInteractive (v2.1) on
3D SBF-SEM Human Platelet Electron Microscopy Volumes (platelet-24.tif).

Runs on Apple Silicon GPU (MPS) with PYTORCH_ENABLE_MPS_FALLBACK=1 and evaluates:
1. 1-Click Point Prompt (true 3D interior distance-transform peak)
2. 2D Bounding Box Prompt (slice with maximum organelle cross-section)
3. 2D BBox + 2 Corrective Clicks (interactive refinement at max error peak)
4. Anisotropic Native (50x10x10 nm) vs. Isotropic Z-Resampled (10x10x10 nm) comparison

Voxel size from Guay et al., Sci Rep 2021;11:2561 (10 nm in XY, 50 nm in Z).
"""

import os

# Must be set before importing torch so MPS falls back cleanly for aten::_adaptive_avg_pool3d
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage as ndi
import tifffile
import torch
from skimage.segmentation import watershed
from nnInteractive.inference.inference_session import nnInteractiveInferenceSession

# Paths
PROJECT_DIR = Path(
    "/Users/dhinostroza/Desktop/Clientes/2026-08-26 U Indoamérica/"
    "2026-09-29 Clases Hematología/2026-10-30 Clase 8 Segment/"
    "Plaquetas_microsc_electr"
)
DATA_DIR = PROJECT_DIR / "data"
WORKSPACE_DIR = Path(__file__).resolve().parent
MODEL_DIR = WORKSPACE_DIR / "models" / "models" / "nnInteractive_v2.1"
RESULTS_DIR = WORKSPACE_DIR / "results"

CLASS_INFO = {
    1: {"name": "Platelet Cell Body (Célula Plaquetaria Completa)", "min_voxels": 15000},
    2: {"name": "Mitochondria (Mitocondrias)", "min_voxels": 40},
    3: {"name": "Alpha Granules - Single Instance (Gránulos Alfa)", "min_voxels": 1500},
    4: {"name": "Canalicular System - OCS (Sistema Canalicular)", "min_voxels": 500},
    5: {"name": "Whole Dense Granule (Gránulo Denso Completo 5∪6)", "min_voxels": 500},
    6: {"name": "Dense Granule Core (Núcleo Osmiofílico - Clase 6)", "min_voxels": 100},
}


def compute_dice_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    pred_b = pred.astype(bool)
    gt_b = gt.astype(bool)
    inter = np.logical_and(pred_b, gt_b).sum()
    union = np.logical_or(pred_b, gt_b).sum()
    denom = pred_b.sum() + gt_b.sum()
    dice = (2.0 * inter / denom) if denom > 0 else 1.0
    iou = (inter / union) if union > 0 else 1.0
    return float(dice), float(iou)


def padded_edt(mask: np.ndarray) -> np.ndarray:
    """Compute 3D Euclidean Distance Transform with 1-voxel zero padding so volume borders count as boundaries."""
    padded = np.pad(mask.astype(bool), pad_width=1, mode="constant", constant_values=False)
    dist = ndi.distance_transform_edt(padded, sampling=(3.0, 1.0, 1.0))
    return dist[1:-1, 1:-1, 1:-1]


def get_interior_point(mask: np.ndarray) -> tuple[int, int, int]:
    """Return (z, y, x) point guaranteed to lie deep inside the 3D binary mask away from borders."""
    dist = padded_edt(mask)
    idx = np.unravel_index(np.argmax(dist), mask.shape)
    return int(idx[0]), int(idx[1]), int(idx[2])


def get_max_slice_2d_bbox(mask: np.ndarray, pad: int = 2) -> tuple[list[list[int]], int]:
    """Return a 2D bbox [[z, z+1], [y0, y1], [x0, x1]] on the Z slice with max area."""
    area_per_z = mask.sum(axis=(1, 2))
    z_best = int(np.argmax(area_per_z))
    ys, xs = np.where(mask[z_best])
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(mask.shape[1], int(ys.max()) + 1 + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(mask.shape[2], int(xs.max()) + 1 + pad)
    return [[z_best, z_best + 1], [y0, y1], [x0, x1]], z_best


def get_corrective_click(pred: np.ndarray, gt: np.ndarray) -> tuple[tuple[int, int, int] | None, bool]:
    """
    Find the largest error region (False Negative vs False Positive) using padded 3D distance transform.
    Returns ((z, y, x), is_positive_click).
    """
    fn_mask = np.logical_and(gt, ~pred)
    fp_mask = np.logical_and(pred, ~gt)

    fn_dist = padded_edt(fn_mask) if fn_mask.any() else np.zeros_like(gt, dtype=np.float32)
    fp_dist = padded_edt(fp_mask) if fp_mask.any() else np.zeros_like(gt, dtype=np.float32)

    max_fn = float(fn_dist.max())
    max_fp = float(fp_dist.max())

    if max_fn == 0 and max_fp == 0:
        return None, True

    if max_fn >= max_fp:
        pt = np.unravel_index(np.argmax(fn_dist), gt.shape)
        return (int(pt[0]), int(pt[1]), int(pt[2])), True
    else:
        pt = np.unravel_index(np.argmax(fp_dist), gt.shape)
        return (int(pt[0]), int(pt[1]), int(pt[2])), False


def extract_individual_platelets(labels_vol: np.ndarray, top_k: int = 3):
    """
    Separate individual platelet cells in 3D from the semantic labels.
    Each platelet body is (labels_vol > 0); touching platelets are separated via 3D distance watershed.
    """
    whole_cells = labels_vol > 0
    dist = ndi.distance_transform_edt(whole_cells, sampling=(5.0, 1.0, 1.0))
    dist_smooth = ndi.gaussian_filter(dist, sigma=(1.0, 8.0, 8.0))
    local_max = (dist_smooth == ndi.maximum_filter(dist_smooth, size=(5, 45, 45))) & (dist > 15.0)
    markers, num_markers = ndi.label(local_max)
    ws_labels = watershed(-dist_smooth, markers, mask=whole_cells)

    sizes = ndi.sum(whole_cells, ws_labels, range(1, num_markers + 1))
    order = np.argsort(sizes)[::-1]
    instances = []
    for idx in order:
        comp_id = int(idx + 1)
        vox_count = int(sizes[idx])
        if vox_count < 15000:
            continue
        cell_mask = ws_labels == comp_id
        ys, xs = np.where(cell_mask.any(axis=0))
        if (ys.max() - ys.min()) > 450 or (xs.max() - xs.min()) > 450:
            continue
        instances.append((comp_id, vox_count, cell_mask))
        if len(instances) >= top_k:
            break
    return instances


def extract_single_alpha_granules(labels_vol: np.ndarray, top_k: int = 3):
    """
    Select well-isolated individual 3D alpha granules (not multi-granule touching clusters).
    Single alpha granules measure ~3,000-14,000 voxels and have a compact 2D cross-section (<90 px).
    """
    binary = labels_vol == 3
    labeled, num_features = ndi.label(binary)
    sizes = ndi.sum(binary, labeled, range(1, num_features + 1))
    order = np.argsort(sizes)[::-1]
    instances = []
    for idx in order:
        comp_id = int(idx + 1)
        vox_count = int(sizes[idx])
        if not (3000 <= vox_count <= 16000):
            continue
        inst_mask = labeled == comp_id
        ys, xs = np.where(inst_mask.any(axis=0))
        if (ys.max() - ys.min()) > 95 or (xs.max() - xs.min()) > 95:
            continue
        instances.append((comp_id, vox_count, inst_mask))
        if len(instances) >= top_k:
            break
    return instances


def select_top_instances(labels_vol: np.ndarray, class_id: int, min_voxels: int, top_k: int = 3):
    """Extract connected 3D components for a given class and return top_k representative instances."""
    if class_id == 1:
        return extract_individual_platelets(labels_vol, top_k=top_k)
    if class_id == 3:
        return extract_single_alpha_granules(labels_vol, top_k=top_k)
    if class_id == 5:
        # Whole Dense Granule = Vesicle (5) U Core (6)
        binary = (labels_vol == 5) | (labels_vol == 6)
    else:
        binary = labels_vol == class_id

    labeled, num_features = ndi.label(binary)
    if num_features == 0:
        return []
    sizes = ndi.sum(binary, labeled, range(1, num_features + 1))
    order = np.argsort(sizes)[::-1]
    instances = []
    for idx in order:
        comp_id = int(idx + 1)
        vox_count = int(sizes[idx])
        if vox_count < min_voxels:
            continue
        inst_mask = labeled == comp_id
        instances.append((comp_id, vox_count, inst_mask))
        if len(instances) >= top_k:
            break
    return instances


def evaluate_instance(session: nnInteractiveInferenceSession, target_buffer: torch.Tensor, gt_mask: np.ndarray):
    """Evaluate 1-Click, 2D BBox, and 2D BBox + 2 Corrective Clicks on a single 3D instance."""
    results = {}

    # 1. 1-Click Point Prompt
    session.reset_interactions()
    pt = get_interior_point(gt_mask)
    t0 = time.perf_counter()
    session.add_point_interaction(pt, include_interaction=True, run_prediction=True)
    t_point = time.perf_counter() - t0
    pred_point = (target_buffer.numpy() > 0).copy()
    dice_pt, iou_pt = compute_dice_iou(pred_point, gt_mask)
    results["point_1click"] = {
        "dice": dice_pt,
        "iou": iou_pt,
        "time_s": t_point,
        "point": list(pt),
    }

    # 2. 2D BBox Prompt on max cross-section slice
    session.reset_interactions()
    bbox2d, z_best = get_max_slice_2d_bbox(gt_mask, pad=2)
    t0 = time.perf_counter()
    session.add_bbox_interaction(bbox2d, include_interaction=True, run_prediction=True)
    t_bbox = time.perf_counter() - t0
    pred_bbox = (target_buffer.numpy() > 0).copy()
    dice_bbox, iou_bbox = compute_dice_iou(pred_bbox, gt_mask)
    results["bbox_2d"] = {
        "dice": dice_bbox,
        "iou": iou_bbox,
        "time_s": t_bbox,
        "bbox": bbox2d,
        "z_slice": z_best,
    }

    # 3. 2D BBox + 2 Corrective Clicks (continuing from bbox interaction)
    t_refine_total = t_bbox
    clicks_added = []
    pred_curr = pred_bbox
    for step in range(2):
        corr_pt, is_pos = get_corrective_click(pred_curr, gt_mask)
        if corr_pt is None:
            break
        t0 = time.perf_counter()
        session.add_point_interaction(corr_pt, include_interaction=is_pos, run_prediction=True)
        t_refine_total += time.perf_counter() - t0
        pred_curr = (target_buffer.numpy() > 0).copy()
        clicks_added.append({"point": list(corr_pt), "positive": is_pos})

    dice_ref, iou_ref = compute_dice_iou(pred_curr, gt_mask)
    results["bbox_plus_2clicks"] = {
        "dice": dice_ref,
        "iou": iou_ref,
        "time_s": t_refine_total,
        "clicks": clicks_added,
    }

    return results, pred_point, pred_bbox, pred_curr, z_best, bbox2d, pt


def run_labeled_volume_benchmark(
    session: nnInteractiveInferenceSession,
    img_name: str,
    lbl_name: str,
    json_out_name: str,
    npz_out_name: str,
    fig_out_name: str | None = None,
    run_iso_experiment: bool = False,
    top_k: int = 3,
):
    img_path = DATA_DIR / img_name
    lbl_path = DATA_DIR / lbl_name
    print(f"\n==================================================================")
    print(f"Loading {img_path.name} and {lbl_path.name}...")
    img_vol = tifffile.imread(str(img_path))
    lbl_vol = tifffile.imread(str(lbl_path))
    print(f"Volume shape: {img_vol.shape}, dtype: {img_vol.dtype}, labels: {np.unique(lbl_vol)}")

    session.set_image(img_vol[None].astype(np.float32))
    target_buffer = torch.zeros(img_vol.shape, dtype=torch.uint8, device="cpu")
    session.set_target_buffer(target_buffer)

    summary = {
        "volume_name": img_name,
        "volume_shape": list(img_vol.shape),
        "classes": {},
    }
    vis_examples = {}

    for class_id, info in CLASS_INFO.items():
        print(f"\n--- [{img_name}] Evaluating Class {class_id}: {info['name']} ---")
        instances = select_top_instances(lbl_vol, class_id, min_voxels=info["min_voxels"], top_k=top_k)
        if not instances:
            print(f"No instances found for class {class_id}")
            continue

        class_metrics = []
        for idx, (comp_id, vox_count, gt_mask) in enumerate(instances):
            res, pred_pt, pred_box, pred_ref, z_best, bbox2d, pt = evaluate_instance(
                session, target_buffer, gt_mask
            )
            res["instance_rank"] = idx + 1
            res["voxel_count"] = vox_count
            class_metrics.append(res)

            print(
                f"  Instance #{idx+1} ({vox_count} vox) | "
                f"1-Click Dice: {res['point_1click']['dice']*100:.1f}% ({res['point_1click']['time_s']:.2f}s) | "
                f"2D-BBox Dice: {res['bbox_2d']['dice']*100:.1f}% ({res['bbox_2d']['time_s']:.2f}s) | "
                f"BBox+2Clicks Dice: {res['bbox_plus_2clicks']['dice']*100:.1f}% ({res['bbox_plus_2clicks']['time_s']:.2f}s)"
            )

            if idx == 0:
                vis_examples[class_id] = {
                    "name": info["name"],
                    "gt_mask": gt_mask,
                    "pred_pt": pred_pt,
                    "pred_box": pred_box,
                    "pred_ref": pred_ref,
                    "z_best": z_best,
                    "bbox2d": bbox2d,
                    "pt": pt,
                    "metrics": res,
                }

        mean_pt_dice = float(np.mean([m["point_1click"]["dice"] for m in class_metrics]))
        mean_box_dice = float(np.mean([m["bbox_2d"]["dice"] for m in class_metrics]))
        mean_ref_dice = float(np.mean([m["bbox_plus_2clicks"]["dice"] for m in class_metrics]))
        mean_pt_time = float(np.mean([m["point_1click"]["time_s"] for m in class_metrics]))
        mean_box_time = float(np.mean([m["bbox_2d"]["time_s"] for m in class_metrics]))
        mean_ref_time = float(np.mean([m["bbox_plus_2clicks"]["time_s"] for m in class_metrics]))

        summary["classes"][class_id] = {
            "name": info["name"],
            "num_instances_tested": len(class_metrics),
            "mean_dice_1click": mean_pt_dice,
            "mean_dice_bbox2d": mean_box_dice,
            "mean_dice_bbox_plus_2clicks": mean_ref_dice,
            "mean_time_1click_s": mean_pt_time,
            "mean_time_bbox2d_s": mean_box_time,
            "mean_time_bbox_plus_2clicks_s": mean_ref_time,
            "instances": class_metrics,
        }

    npz_dict = {}
    for cid, ex in vis_examples.items():
        npz_dict[f"c{cid}_gt"] = ex["gt_mask"].astype(np.uint8)
        npz_dict[f"c{cid}_pt"] = ex["pred_pt"].astype(np.uint8)
        npz_dict[f"c{cid}_box"] = ex["pred_box"].astype(np.uint8)
        npz_dict[f"c{cid}_ref"] = ex["pred_ref"].astype(np.uint8)
        npz_dict[f"c{cid}_z_best"] = np.array(ex["z_best"])
        npz_dict[f"c{cid}_bbox2d"] = np.array(ex["bbox2d"])
        npz_dict[f"c{cid}_pt_coord"] = np.array(ex["pt"])

    if run_iso_experiment and 2 in vis_examples:
        print(f"\n--- [{img_name}] Testing Native Anisotropic Z (1x) vs. Isotropic Z-Resampled (5x) on a 256x256 Crop ---")
        mito_gt = vis_examples[2]["gt_mask"]
        mz, my, mx = get_interior_point(mito_gt)
        y0, y1 = max(0, my - 128), min(img_vol.shape[1], my + 128)
        x0, x1 = max(0, mx - 128), min(img_vol.shape[2], mx + 128)

        crop_img_iso = ndi.zoom(img_vol[:, y0:y1, x0:x1], (5, 1, 1), order=1)
        crop_gt_iso = ndi.zoom(mito_gt[:, y0:y1, x0:x1].astype(np.uint8), (5, 1, 1), order=0).astype(bool)

        session.set_image(crop_img_iso[None].astype(np.float32))
        iso_buffer = torch.zeros(crop_img_iso.shape, dtype=torch.uint8, device="cpu")
        session.set_target_buffer(iso_buffer)

        iso_res, _, _, iso_pred_ref, _, _, _ = evaluate_instance(session, iso_buffer, crop_gt_iso)
        iso_pred_down = ndi.zoom(iso_pred_ref.astype(np.uint8), (1 / 5, 1, 1), order=0).astype(bool)
        dice_iso_native_eval, _ = compute_dice_iou(iso_pred_down, mito_gt[:, y0:y1, x0:x1])

        summary["anisotropy_experiment_mitochondria"] = {
            "native_z_bbox_plus_2clicks_dice": vis_examples[2]["metrics"]["bbox_plus_2clicks"]["dice"],
            "isotropic_5x_z_bbox_plus_2clicks_dice": iso_res["bbox_plus_2clicks"]["dice"],
            "isotropic_5x_downsampled_to_native_dice": dice_iso_native_eval,
            "isotropic_5x_1click_dice": iso_res["point_1click"]["dice"],
            "native_z_1click_dice": vis_examples[2]["metrics"]["point_1click"]["dice"],
        }
        npz_dict["mito_iso_pred_down"] = iso_pred_down.astype(np.uint8)
        npz_dict["mito_iso_crop_bounds"] = np.array([y0, y1, x0, x1])

    json_path = RESULTS_DIR / json_out_name
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved metrics JSON to {json_path}")

    npz_path = RESULTS_DIR / npz_out_name
    np.savez_compressed(npz_path, **npz_dict)
    print(f"Saved 3D benchmark volumes to {npz_path}")


def run_full_volume_unlabeled_showcase(session: nnInteractiveInferenceSession):
    """
    Demonstrate zero-shot 3D interactive segmentation on the massive 250x2000x2000 platelet-full.tif
    using memory-mapped I/O (tifffile.memmap) on an unannotated 3D subvolume (Z: 135..185, Y: 700..1150, X: 700..1150).
    """
    full_path = DATA_DIR / "platelet-full.tif"
    print(f"\n==================================================================")
    print(f"Reading unannotated 3D subvolume from {full_path.name} (250 x 2000 x 2000)...")
    z0, z1 = 135, 185
    y0, y1 = 700, 1150
    x0, x1 = 700, 1150
    with tifffile.TiffFile(str(full_path)) as tif:
        print(f"Total Z pages in {full_path.name}: {len(tif.pages)}")
        roi_img = np.stack([tif.pages[z].asarray()[y0:y1, x0:x1] for z in range(z0, z1)], axis=0)

    session.set_image(roi_img[None].astype(np.float32))
    target_buffer = torch.zeros(roi_img.shape, dtype=torch.uint8, device="cpu")
    session.set_target_buffer(target_buffer)

    # Locate a prominent dark platelet cell body / organelle region near the center of z=25 in ROI
    z_mid = 25
    slice_mid = roi_img[z_mid].astype(np.float32)
    # In SBF-SEM, platelet cytoplasm & granules are darker than the bright resin background
    smooth = ndi.gaussian_filter(slice_mid, sigma=12.0)
    thresh = np.percentile(smooth, 28)
    dark_mask = smooth < thresh
    labeled, n_comp = ndi.label(dark_mask)
    sizes = ndi.sum(dark_mask, labeled, range(1, n_comp + 1))
    best_comp = int(np.argmax(sizes) + 1)
    ys, xs = np.where(labeled == best_comp)
    by0 = max(10, int(ys.min()) - 5)
    by1 = min(roi_img.shape[1] - 10, int(ys.max()) + 5)
    bx0 = max(10, int(xs.min()) - 5)
    bx1 = min(roi_img.shape[2] - 10, int(xs.max()) + 5)
    bbox_platelet = [[z_mid, z_mid + 1], [by0, by1], [bx0, bx1]]

    session.reset_interactions()
    t0 = time.perf_counter()
    session.add_bbox_interaction(bbox_platelet, include_interaction=True, run_prediction=True)
    t_cell = time.perf_counter() - t0
    pred_cell = (target_buffer.numpy() > 0).copy()

    # Also segment a dense/alpha granule inside that segmented region
    interior_slice = slice_mid.copy()
    interior_slice[~pred_cell[z_mid]] = 255
    gy, gx = np.unravel_index(np.argmin(ndi.gaussian_filter(interior_slice, sigma=3.0)), interior_slice.shape)
    bbox_granule = [
        [z_mid, z_mid + 1],
        [max(0, int(gy) - 22), min(roi_img.shape[1], int(gy) + 22)],
        [max(0, int(gx) - 22), min(roi_img.shape[2], int(gx) + 22)],
    ]
    session.reset_interactions()
    t0 = time.perf_counter()
    session.add_bbox_interaction(bbox_granule, include_interaction=True, run_prediction=True)
    t_gran = time.perf_counter() - t0
    pred_granule = (target_buffer.numpy() > 0).copy()

    out_npz = RESULTS_DIR / "benchmark_platelet_full_roi.npz"
    np.savez_compressed(
        out_npz,
        roi_bounds=np.array([z0, z1, y0, y1, x0, x1]),
        z_mid=np.array(z_mid),
        bbox_platelet=np.array(bbox_platelet),
        bbox_granule=np.array(bbox_granule),
        pred_cell=pred_cell.astype(np.uint8),
        pred_granule=pred_granule.astype(np.uint8),
        time_cell_s=np.array(t_cell),
        time_granule_s=np.array(t_gran),
    )
    print(
        f"Saved platelet-full.tif zero-shot 3D ROI showcase to {out_npz} "
        f"(cell: {int(pred_cell.sum()):,} vox in {t_cell:.2f}s, granule: {int(pred_granule.sum()):,} vox in {t_gran:.2f}s)"
    )


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Initializing nnInteractive on device: {device} (MPS Fallback: {os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')}) ===")

    t_init_start = time.perf_counter()
    session = nnInteractiveInferenceSession(
        device=device,
        use_torch_compile=False,
        verbose=False,
        torch_n_threads=min(8, os.cpu_count() or 8),
        do_autozoom=True,
        enable_undo=False,
    )
    session.initialize_from_trained_model_folder(str(MODEL_DIR))
    t_init = time.perf_counter() - t_init_start
    print(f"Model loaded in {t_init:.2f} s (Patch size: {session.configuration_manager.patch_size})")

    # 1. platelet-24.tif (re-run when --force is passed or results are missing)
    import sys
    force = "--force" in sys.argv
    if force or not (RESULTS_DIR / "benchmark_volumes.npz").exists() or not (RESULTS_DIR / "metrics_summary.json").exists():
        run_labeled_volume_benchmark(
            session,
            img_name="platelet-24.tif",
            lbl_name="platelet-24-labels.tif",
            json_out_name="metrics_summary.json",
            npz_out_name="benchmark_volumes.npz",
            run_iso_experiment=True,
            top_k=3,
        )
    else:
        print("platelet-24.tif benchmark results already exist in results/benchmark_volumes.npz — preserving.")

    # 2. platelet-50.tif (50 x 800 x 800 volume)
    run_labeled_volume_benchmark(
        session,
        img_name="platelet-50.tif",
        lbl_name="platelet-50-labels.tif",
        json_out_name="metrics_platelet50.json",
        npz_out_name="benchmark_platelet50.npz",
        run_iso_experiment=False,
        top_k=2,
    )

    # 3. platelet-full.tif (250 x 2000 x 2000 full SBF-SEM volume via memmap)
    run_full_volume_unlabeled_showcase(session)


if __name__ == "__main__":
    main()
