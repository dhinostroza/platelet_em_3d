#!/usr/bin/env python3
"""
Phase 2B (Reviewer #2 Suggestion 4.4):
Zero-shot µSAM (vit_b_em_organelles; Archit et al., Nat Methods 2025) baseline on platelet-24.tif.

Evaluates the exact same 75 compact organelles (Table 8: 5 dense granules, 5 dense cores,
18 mitochondria, 47 alpha granules) + 3 largest 6-connected OCS objects under three regimes:
  1. Single 2D Box + 3D slice propagation (matched to nnInteractive single 2D box)
  2. Single 2D Box + 3D propagation + 2 corrective clicks (matched to nnInteractive box + 2 clicks)
  3. Oracle slice-by-slice 2D boxes (1 box on every Z-slice the object spans)

Outputs:
  - results/microsam_baseline_results.json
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
import tifffile
import torch
from segment_anything import sam_model_registry, SamPredictor

PROJECT_DIR = Path(
    "/Users/dhinostroza/Desktop/Clientes/2026-08-26 U Indoamérica/"
    "2026-09-29 Clases Hematología/2026-10-30 Clase 8 Segment/"
    "Plaquetas_microsc_electr"
)
DATA_DIR = PROJECT_DIR / "data"
WORKSPACE_DIR = Path(__file__).resolve().parent
MICROSAM_CKPT = WORKSPACE_DIR / "models" / "models" / "micro_sam_vit_b_em_organelles" / "model.pt"
RESULTS_DIR = WORKSPACE_DIR / "results"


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
    return vol == class_id


def mask_2d_to_box_xyxy(mask2d: np.ndarray, pad: int = 2) -> np.ndarray | None:
    ys, xs = np.where(mask2d)
    if len(ys) == 0:
        return None
    H, W = mask2d.shape
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(W - 1, int(xs.max()) + pad)
    y1 = min(H - 1, int(ys.max()) + pad)
    return np.array([x0, y0, x1, y1], dtype=np.float32)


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


def load_microsam_vit_b(ckpt_path: Path, device: torch.device) -> SamPredictor:
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "model_state" in raw:
        state = raw["model_state"]
    elif isinstance(raw, dict) and "state_dict" in raw:
        state = raw["state_dict"]
    else:
        state = raw

    # Strip common prefixes if present (e.g., "sam.")
    cleaned = {}
    for k, v in state.items():
        nk = k[4:] if k.startswith("sam.") else k
        cleaned[nk] = v

    sam = sam_model_registry["vit_b"](checkpoint=None)
    missing, unexpected = sam.load_state_dict(cleaned, strict=False)
    print(f"[INFO] Loaded µSAM vit_b_em_organelles: missing={len(missing)}, unexpected={len(unexpected)}")
    sam.to(device=device)
    sam.eval()
    return SamPredictor(sam)


def normalize_slice_to_uint8_rgb(img_2d: np.ndarray, p1: float, p99: float) -> np.ndarray:
    norm = np.clip((img_2d.astype(np.float32) - p1) / max(1e-6, p99 - p1), 0.0, 1.0)
    u8 = (norm * 255.0).round().astype(np.uint8)
    return np.stack([u8, u8, u8], axis=-1)


def main() -> None:
    t0 = time.perf_counter()
    img_vol = tifffile.imread(str(DATA_DIR / "platelet-24.tif"))
    lbl_vol = tifffile.imread(str(DATA_DIR / "platelet-24-labels.tif"))
    Z, H, W = img_vol.shape

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[INFO] Running µSAM (vit_b_em_organelles) on device={device}, volume={img_vol.shape}")
    predictor = load_microsam_vit_b(MICROSAM_CKPT, device)

    # Precompute image embeddings once for all 24 Z slices
    p1, p99 = float(np.percentile(img_vol, 0.5)), float(np.percentile(img_vol, 99.5))
    t_emb = time.perf_counter()
    slice_embeddings = []
    for z in range(Z):
        rgb = normalize_slice_to_uint8_rgb(img_vol[z], p1, p99)
        predictor.set_image(rgb)
        slice_embeddings.append((
            predictor.features.clone(),
            predictor.original_size,
            predictor.input_size,
        ))
    emb_time_s = round(time.perf_counter() - t_emb, 2)
    print(f"[INFO] Precomputed 24 slice embeddings in {emb_time_s:.2f} s ({emb_time_s/Z:.2f} s/slice)")

    def predict_slice(z: int, box_xyxy: np.ndarray | None, pt_coords: list | None = None, pt_labels: list | None = None) -> np.ndarray:
        feat, orig_sz, in_sz = slice_embeddings[z]
        predictor.features = feat
        predictor.original_size = orig_sz
        predictor.input_size = in_sz
        predictor.is_image_set = True
        pc = np.array(pt_coords, dtype=np.float32) if pt_coords else None
        pl = np.array(pt_labels, dtype=np.int32) if pt_labels else None
        masks, scores, _ = predictor.predict(
            point_coords=pc,
            point_labels=pl,
            box=box_xyxy[None, :] if box_xyxy is not None else None,
            multimask_output=False,
        )
        return masks[0].astype(bool)

    def segment_with_propagation(gt_obj: np.ndarray, iou_stop: float = 0.50) -> tuple[np.ndarray, dict[int, np.ndarray], int]:
        z_best = int(np.argmax(gt_obj.sum(axis=(1, 2))))
        box0 = mask_2d_to_box_xyxy(gt_obj[z_best], pad=2)
        pred_3d = np.zeros_like(gt_obj, dtype=bool)
        slice_boxes: dict[int, np.ndarray] = {}
        if box0 is None:
            return pred_3d, slice_boxes, z_best
        m0 = predict_slice(z_best, box0)
        pred_3d[z_best] = m0
        slice_boxes[z_best] = box0

        # Propagate +Z and -Z using tight bbox of previous slice prediction
        for direction in (+1, -1):
            prev_m = m0
            z_cur = z_best + direction
            while 0 <= z_cur < Z:
                b_cur = mask_2d_to_box_xyxy(prev_m, pad=2)
                if b_cur is None:
                    break
                m_cur = predict_slice(z_cur, b_cur)
                if not m_cur.any():
                    break
                _, iou_prev = compute_dice_iou(m_cur, prev_m)
                if iou_prev < iou_stop:
                    break
                pred_3d[z_cur] = m_cur
                slice_boxes[z_cur] = b_cur
                prev_m = m_cur
                z_cur += direction
        return pred_3d, slice_boxes, z_best

    # Load v1.0 baseline Table 8 per-object scores for paired Wilcoxon comparison
    with open(RESULTS_DIR / "hybrid_and_stats_results.json", "r", encoding="utf-8") as f:
        v1_exp2 = json.load(f)["experiment_2_expanded_per_object_stats"]

    class_configs = [
        (5, "Whole dense granules (5 U 6)", 15),
        (6, "Dense granule cores (6)", 4),
        (2, "Mitochondria (2)", 350),
        (3, "Alpha granules (3)", 45),
    ]

    results = {
        "model": "micro_sam_vit_b_em_organelles",
        "hardware": "Apple M2 Max, 64 GB unified memory",
        "embedding_time_24_slices_s": emb_time_s,
        "compact_organelles_all_75": {},
        "ocs_top3_6conn": {},
    }

    for cid, cname, min_vox in class_configs:
        gt_all = get_class_mask(lbl_vol, cid)
        lbl_gt, n_gt = ndi.label(gt_all, structure=np.ones((3, 3, 3)))
        objs = sorted(
            [(int((lbl_gt == i).sum()), lbl_gt == i) for i in range(1, n_gt + 1) if int((lbl_gt == i).sum()) >= min_vox],
            key=lambda x: x[0],
            reverse=True,
        )

        prop_dices, prop2_dices, oracle2d_dices, n_slices_list = [], [], [], []
        t_cls = time.perf_counter()
        for _, gt_obj in objs:
            # Regime 1: Single 2D Box + 3D propagation
            pred_prop, slice_boxes, _ = segment_with_propagation(gt_obj, iou_stop=0.50)
            d_prop, _ = compute_dice_iou(pred_prop, gt_obj)
            prop_dices.append(d_prop)

            # Regime 2: + 2 corrective clicks (re-segmenting the error slice with accumulated clicks)
            pred_cur = pred_prop.copy()
            clicks_by_z: dict[int, tuple[list, list]] = {}
            for _ in range(2):
                pt, is_pos = get_corrective_click(pred_cur, gt_obj)
                if pt is None:
                    break
                zc, yc, xc = pt
                pts, lbls = clicks_by_z.setdefault(zc, ([], []))
                pts.append([xc, yc])
                lbls.append(1 if is_pos else 0)
                b_use = slice_boxes.get(zc, None)
                pred_cur[zc] = predict_slice(zc, b_use, pts, lbls)
            d_prop2, _ = compute_dice_iou(pred_cur, gt_obj)
            prop2_dices.append(d_prop2)

            # Regime 3: Oracle 2D box on EVERY Z-slice the object spans
            pred_oracle = np.zeros_like(gt_obj, dtype=bool)
            z_occ = np.where(gt_obj.any(axis=(1, 2)))[0]
            n_slices_list.append(len(z_occ))
            for z in z_occ:
                bz = mask_2d_to_box_xyxy(gt_obj[z], pad=2)
                if bz is not None:
                    pred_oracle[z] = predict_slice(int(z), bz)
            d_ora, _ = compute_dice_iou(pred_oracle, gt_obj)
            oracle2d_dices.append(d_ora)

        t_cls_s = round(time.perf_counter() - t_cls, 2)
        p_arr, p2_arr, o_arr = np.asarray(prop_dices), np.asarray(prop2_dices), np.asarray(oracle2d_dices)
        v1_box2 = np.asarray(v1_exp2[str(cid)]["per_object_nni_box2"])
        wins_nni_vs_msam = int((v1_box2 > p2_arr).sum())
        if len(objs) >= 10:
            stat, p_val = wilcoxon(v1_box2, p2_arr, alternative="two-sided")
            stat, p_val = float(stat), float(p_val)
        else:
            stat, p_val = None, None

        results["compact_organelles_all_75"][str(cid)] = {
            "class_name": cname,
            "n_objects": len(objs),
            "mean_z_slices_per_obj": round(float(np.mean(n_slices_list)), 1),
            "prop_box_mean": round(float(p_arr.mean()), 4),
            "prop_box_sd": round(float(p_arr.std()), 4),
            "prop_box_ci95": [round(x, 4) for x in bootstrap_ci(prop_dices)],
            "prop_box2_mean": round(float(p2_arr.mean()), 4),
            "prop_box2_sd": round(float(p2_arr.std()), 4),
            "prop_box2_median": round(float(np.median(p2_arr)), 4),
            "prop_box2_ci95": [round(x, 4) for x in bootstrap_ci(prop2_dices)],
            "oracle_per_slice_box_mean": round(float(o_arr.mean()), 4),
            "oracle_per_slice_box_sd": round(float(o_arr.std()), 4),
            "nni_v1_box2_mean": round(float(v1_box2.mean()), 4),
            "nni_v1_wins_vs_microsam_box2": wins_nni_vs_msam,
            "wilcoxon_nni_vs_microsam_p": p_val,
            "time_s": t_cls_s,
            "per_object_prop_box": [round(x, 4) for x in prop_dices],
            "per_object_prop_box2": [round(x, 4) for x in prop2_dices],
            "per_object_oracle_2d": [round(x, 4) for x in oracle2d_dices],
        }
        print(
            f"[µSAM] {cname:28s} (n={len(objs):2d}, avg {np.mean(n_slices_list):.1f} slices): "
            f"Box+Prop={p_arr.mean()*100:.1f}% | Box+Prop+2={p2_arr.mean()*100:.1f}% | "
            f"Oracle-EverySlice={o_arr.mean()*100:.1f}% | nnI-v1 Box+2={v1_box2.mean()*100:.1f}% "
            f"(nnI wins {wins_nni_vs_msam}/{len(objs)}, p={p_val})"
        )

    # Also evaluate top-3 6-connected OCS objects for completeness
    ocs_lbl, n_ocs = ndi.label(lbl_vol == 4)
    ocs_objs = sorted(
        [(int((ocs_lbl == i).sum()), ocs_lbl == i) for i in range(1, n_ocs + 1) if int((ocs_lbl == i).sum()) >= 500],
        key=lambda x: x[0],
        reverse=True,
    )[:3]
    ocs_prop, ocs_prop2, ocs_ora = [], [], []
    for _, gt_obj in ocs_objs:
        pred_prop, slice_boxes, _ = segment_with_propagation(gt_obj, iou_stop=0.50)
        ocs_prop.append(compute_dice_iou(pred_prop, gt_obj)[0])
        pred_cur = pred_prop.copy()
        clicks_by_z: dict[int, tuple[list, list]] = {}
        for _ in range(2):
            pt, is_pos = get_corrective_click(pred_cur, gt_obj)
            if pt is None:
                break
            zc, yc, xc = pt
            pts, lbls = clicks_by_z.setdefault(zc, ([], []))
            pts.append([xc, yc])
            lbls.append(1 if is_pos else 0)
            pred_cur[zc] = predict_slice(zc, slice_boxes.get(zc, None), pts, lbls)
        ocs_prop2.append(compute_dice_iou(pred_cur, gt_obj)[0])
        pred_o = np.zeros_like(gt_obj, dtype=bool)
        for z in np.where(gt_obj.any(axis=(1, 2)))[0]:
            bz = mask_2d_to_box_xyxy(gt_obj[z], pad=2)
            if bz is not None:
                pred_o[z] = predict_slice(int(z), bz)
        ocs_ora.append(compute_dice_iou(pred_o, gt_obj)[0])

    results["ocs_top3_6conn"] = {
        "n_objects": len(ocs_objs),
        "prop_box_mean": round(float(np.mean(ocs_prop)), 4),
        "prop_box2_mean": round(float(np.mean(ocs_prop2)), 4),
        "oracle_per_slice_box_mean": round(float(np.mean(ocs_ora)), 4),
    }
    print(
        f"[µSAM] OCS (top 3): Box+Prop={np.mean(ocs_prop)*100:.1f}% | "
        f"Box+Prop+2={np.mean(ocs_prop2)*100:.1f}% | Oracle-EverySlice={np.mean(ocs_ora)*100:.1f}%"
    )

    results["total_runtime_s"] = round(time.perf_counter() - t0, 2)
    out_path = RESULTS_DIR / "microsam_baseline_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[DONE] Saved {out_path} in {results['total_runtime_s']:.1f} s.")


if __name__ == "__main__":
    main()

