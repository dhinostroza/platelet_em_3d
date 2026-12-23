#!/usr/bin/env python3
"""
Reviewer #2 Round 2 local experiments (N2 + N4):
  1. N2: Spatial sub-block bootstrap 95% CIs on platelet-24.tif (4x4 = 16 XY tiles,
     24x200x200 each, 10,000 resamples) for ResEncM MIoU^(org), binary cell MIoU,
     and Iso vs. ResEncM differences.
  2. N4: Interactive proofreading starting from Anisotropic ResEncM's output
     (pred_platelet24_resencm_aniso.npy) using nnInteractive v1.0:
       - Per-object proofreading (k = 0..5 error-guided clicks) on all 5 whole
         dense granules (5 U 6), all 5 dense cores (6), and all 18 mitochondria (2),
         reporting mean DSC, median DSC, and volume recovery vs. k.
       - Whole-volume dense-granule (5 U 6) proofreading (k = 0..10 clicks),
         including whether 1 click recovers the single dense granule missed by ResEncM,
         reporting whole-volume DSC, detection F1@0.50 (TP/FP/FN), and volume recovery %.

Outputs:
  - results/resencm_aniso/round2_n2_n4_results.json
"""

from __future__ import annotations

import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import json
import time
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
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


def compute_dice_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    p, g = pred.astype(bool), gt.astype(bool)
    inter = int((p & g).sum())
    union = int((p | g).sum())
    denom = int(p.sum() + g.sum())
    return (2.0 * inter / denom if denom else 1.0), (inter / union if union else 1.0)


def get_class_mask(vol: np.ndarray, class_id: int) -> np.ndarray:
    if class_id == 5:
        return (vol == 5) | (vol == 6)
    return vol == class_id


def padded_edt(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask.astype(bool), 1, mode="constant", constant_values=False)
    dist = ndi.distance_transform_edt(padded, sampling=(3.0, 1.0, 1.0))
    return dist[1:-1, 1:-1, 1:-1]


def next_error_click(pred: np.ndarray, gt: np.ndarray) -> tuple[tuple[int, int, int], bool] | None:
    """Return ((z, y, x), include_interaction) at EDT peak of largest FN or FP component."""
    fn = gt & ~pred
    fp = pred & ~gt
    fn_cnt = int(fn.sum())
    fp_cnt = int(fp.sum())
    if fn_cnt == 0 and fp_cnt == 0:
        return None
    if fn_cnt >= fp_cnt:
        target = fn
        include = True
    else:
        target = fp
        include = False
    lbl, n = ndi.label(target, structure=np.ones((3, 3, 3), dtype=np.uint8))
    if n == 0:
        return None
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    best_mask = lbl == int(sizes.argmax())
    edt = padded_edt(best_mask)
    pt = np.unravel_index(int(np.argmax(edt)), best_mask.shape)
    return (int(pt[0]), int(pt[1]), int(pt[2])), include


def compute_det_prf50(pred_mask: np.ndarray, gt_mask: np.ndarray, min_gt: int = 15, min_pr: int = 8) -> dict:
    struct = np.ones((3, 3, 3), dtype=np.uint8)
    l_gt, n_gt = ndi.label(gt_mask, structure=struct)
    l_pr, n_pr = ndi.label(pred_mask, structure=struct)
    gt_objs = [(i, l_gt == i) for i in range(1, n_gt + 1) if int((l_gt == i).sum()) >= min_gt]
    pr_objs = [(j, l_pr == j) for j in range(1, n_pr + 1) if int((l_pr == j).sum()) >= min_pr]
    pairs = []
    for gi, gm in gt_objs:
        for pj, pm in pr_objs:
            inter = int((gm & pm).sum())
            if inter == 0:
                continue
            iou = inter / int((gm | pm).sum())
            if iou >= 0.50:
                pairs.append((iou, gi, pj))
    pairs.sort(reverse=True)
    mg, mp = set(), set()
    for _, gi, pj in pairs:
        if gi not in mg and pj not in mp:
            mg.add(gi)
            mp.add(pj)
    tp = len(mg)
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


def run_n2_spatial_bootstrap(lbl_vol: np.ndarray, pred_res: np.ndarray, pred_iso: np.ndarray, pred_hyb_c5: np.ndarray) -> dict:
    """16-tile (4x4 XY) spatial block bootstrap on platelet-24.tif (10,000 resamples)."""
    print("\n=== N2: SPATIAL SUB-BLOCK BOOTSTRAP 95% CIs (4x4 = 16 tiles) ===")
    Z, Y, X = lbl_vol.shape
    n_grid = 4
    ty, tx = Y // n_grid, X // n_grid

    def tile_counts(pred: np.ndarray) -> dict[str, np.ndarray]:
        inter = np.zeros((16, 7), dtype=np.int64)
        union = np.zeros((16, 7), dtype=np.int64)
        cell_i = np.zeros(16, dtype=np.int64)
        cell_u = np.zeros(16, dtype=np.int64)
        bg_i = np.zeros(16, dtype=np.int64)
        bg_u = np.zeros(16, dtype=np.int64)
        idx = 0
        for r in range(n_grid):
            for c in range(n_grid):
                sy = slice(r * ty, (r + 1) * ty)
                sx = slice(c * tx, (c + 1) * tx)
                p = pred[:, sy, sx]
                g = lbl_vol[:, sy, sx]
                for cls in range(7):
                    pm, gm = (p == cls), (g == cls)
                    inter[idx, cls] = int((pm & gm).sum())
                    union[idx, cls] = int((pm | gm).sum())
                pc, gc = (p > 0), (g > 0)
                cell_i[idx] = int((pc & gc).sum())
                cell_u[idx] = int((pc | gc).sum())
                bg_i[idx] = int((~pc & ~gc).sum())
                bg_u[idx] = int((~pc | ~gc).sum())
                idx += 1
        return {"inter": inter, "union": union, "cell_i": cell_i, "cell_u": cell_u, "bg_i": bg_i, "bg_u": bg_u}

    hyb_vol = pred_res.copy()
    hyb_vol[np.isin(hyb_vol, [5, 6])] = 1
    hyb_vol[pred_hyb_c5] = 5
    hyb_vol[pred_res == 6] = 6

    c_res = tile_counts(pred_res)
    c_iso = tile_counts(pred_iso)
    c_hyb = tile_counts(hyb_vol)

    rng = np.random.default_rng(42)
    n_boot = 10000
    samples = rng.integers(0, 16, size=(n_boot, 16))

    def boot_summary(cnt: dict[str, np.ndarray]) -> dict:
        # Weighted aggregate over resampled tiles for exact pooled IoU definition
        miou_org_boot = []
        cell_miou_boot = []
        for s in samples:
            i_sum = cnt["inter"][s].sum(axis=0)
            u_sum = cnt["union"][s].sum(axis=0)
            ious = [i_sum[k] / u_sum[k] for k in [2, 3, 4, 5, 6] if u_sum[k] > 0]
            if len(ious) == 5:
                miou_org_boot.append(float(np.mean(ious)))
            ci = cnt["cell_i"][s].sum()
            cu = cnt["cell_u"][s].sum()
            bi = cnt["bg_i"][s].sum()
            bu = cnt["bg_u"][s].sum()
            cell_miou_boot.append(float(0.5 * (ci / cu + bi / bu)))

        i_all = cnt["inter"].sum(axis=0)
        u_all = cnt["union"].sum(axis=0)
        point_org = float(np.mean([i_all[k] / u_all[k] for k in [2, 3, 4, 5, 6]]))
        point_cell = float(0.5 * (cnt["cell_i"].sum() / cnt["cell_u"].sum() + cnt["bg_i"].sum() / cnt["bg_u"].sum()))
        org_lo, org_hi = np.percentile(miou_org_boot, [2.5, 97.5])
        cell_lo, cell_hi = np.percentile(cell_miou_boot, [2.5, 97.5])
        return {
            "miou_org": round(point_org, 4),
            "miou_org_ci95": [round(float(org_lo), 4), round(float(org_hi), 4)],
            "binary_cell_miou": round(point_cell, 4),
            "binary_cell_miou_ci95": [round(float(cell_lo), 4), round(float(cell_hi), 4)],
            "_org_boot": np.asarray(miou_org_boot),
        }

    s_res = boot_summary(c_res)
    s_iso = boot_summary(c_iso)
    s_hyb = boot_summary(c_hyb)

    # Paired bootstrap difference ResEncM - Iso
    diff_res_iso = []
    for s in samples:
        ir = c_res["inter"][s].sum(axis=0)
        ur = c_res["union"][s].sum(axis=0)
        ii = c_iso["inter"][s].sum(axis=0)
        ui = c_iso["union"][s].sum(axis=0)
        if all(ur[k] > 0 and ui[k] > 0 for k in [2, 3, 4, 5, 6]):
            mr = np.mean([ir[k] / ur[k] for k in [2, 3, 4, 5, 6]])
            mi = np.mean([ii[k] / ui[k] for k in [2, 3, 4, 5, 6]])
            diff_res_iso.append(float(mr - mi))
    d_lo, d_hi = np.percentile(diff_res_iso, [2.5, 97.5])

    out = {
        "scheme": "16 spatial XY sub-blocks (4x4 grid, 24x200x200 voxels), 10,000 bootstrap resamples",
        "resencm_aniso": {k: v for k, v in s_res.items() if not k.startswith("_")},
        "iso_nnunet_51ep": {k: v for k, v in s_iso.items() if not k.startswith("_")},
        "resencm_hybrid_c5_iso": {k: v for k, v in s_hyb.items() if not k.startswith("_")},
        "diff_resencm_minus_iso_miou_org": {
            "point": round(s_res["miou_org"] - s_iso["miou_org"], 4),
            "ci95": [round(float(d_lo), 4), round(float(d_hi), 4)],
        },
    }
    print(f"  ResEncM MIoU^(org): {out['resencm_aniso']['miou_org']:.4f} (95% CI {out['resencm_aniso']['miou_org_ci95']})")
    print(f"  ResEncM Cell MIoU:  {out['resencm_aniso']['binary_cell_miou']:.4f} (95% CI {out['resencm_aniso']['binary_cell_miou_ci95']})")
    print(f"  Iso     MIoU^(org): {out['iso_nnunet_51ep']['miou_org']:.4f} (95% CI {out['iso_nnunet_51ep']['miou_org_ci95']})")
    print(f"  Diff (ResEncM-Iso): {out['diff_resencm_minus_iso_miou_org']['point']:+.4f} (95% CI {out['diff_resencm_minus_iso_miou_org']['ci95']})")
    return out


def init_session_with_seg(session: nnInteractiveInferenceSession, img_vol: np.ndarray, init_mask: np.ndarray) -> torch.Tensor:
    session.set_image(img_vol[None].astype(np.float32))
    buf = torch.zeros(img_vol.shape, dtype=torch.uint8, device="cpu")
    session.set_target_buffer(buf)
    if init_mask.any():
        if hasattr(session, "add_initial_seg_interaction"):
            session.add_initial_seg_interaction(init_mask.astype(np.uint8), run_prediction=False)
        else:
            buf.copy_(torch.from_numpy(init_mask.astype(np.uint8)))
    return buf


def run_n4_proofreading(img_vol: np.ndarray, lbl_vol: np.ndarray, pred_res: np.ndarray) -> dict:
    print("\n=== N4: INTERACTIVE PROOFREADING FROM ResEncM OUTPUT (nnInteractive v1.0) ===")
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
    print(f"  has add_initial_seg_interaction: {hasattr(session, 'add_initial_seg_interaction')}")

    # Part A: Whole-volume dense-granule (5 U 6) proofreading (k = 0..10 clicks)
    print("\n  [A] Whole-volume dense-granule (5 U 6) proofreading (k = 0..10 clicks)")
    gt_dg = get_class_mask(lbl_vol, 5)
    init_dg = get_class_mask(pred_res, 5)
    gt_dg_vox = int(gt_dg.sum())

    buf = init_session_with_seg(session, img_vol, init_dg)
    cur_pred = init_dg.copy()

    def snapshot(k_val: int, mask: np.ndarray, last_click: dict | None = None) -> dict:
        d, iou = compute_dice_iou(mask, gt_dg)
        det = compute_det_prf50(mask, gt_dg, min_gt=15, min_pr=8)
        row = {
            "k_clicks": k_val,
            "dice": round(d, 4),
            "iou": round(iou, 4),
            "pred_voxels": int(mask.sum()),
            "vol_recovery_pct": round(100.0 * int(mask.sum()) / gt_dg_vox, 1),
            "det_f1_50": det["f1"],
            "tp": det["tp"],
            "fp": det["fp"],
            "fn": det["fn"],
        }
        if last_click is not None:
            row["last_click"] = last_click
        return row

    whole_dg_curve = [snapshot(0, cur_pred)]
    print(f"    k= 0: DSC={whole_dg_curve[-1]['dice']*100:.1f}% | Vol={whole_dg_curve[-1]['vol_recovery_pct']:.1f}% | F1@0.50={whole_dg_curve[-1]['det_f1_50']:.3f} (TP={whole_dg_curve[-1]['tp']}/5, FP={whole_dg_curve[-1]['fp']})")

    for k in range(1, 11):
        click_info = next_error_click(cur_pred, gt_dg)
        if click_info is None:
            whole_dg_curve.append(snapshot(k, cur_pred))
            continue
        pt, include = click_info
        session.add_point_interaction(pt, include_interaction=include, run_prediction=True)
        cur_pred = (buf.numpy() > 0).copy()
        row = snapshot(k, cur_pred, {"coord_zyx": list(pt), "include": include})
        whole_dg_curve.append(row)
        print(f"    k={k:2d}: DSC={row['dice']*100:.1f}% | Vol={row['vol_recovery_pct']:.1f}% | F1@0.50={row['det_f1_50']:.3f} (TP={row['tp']}/5, FP={row['fp']}) [{'+' if include else '-'} {pt}]")

    # Part B: Per-object proofreading starting from ResEncM's best-overlapping component (k = 0..5)
    # (For missed objects where ResEncM has 0 overlap, k=0 is empty -> 1st click is directly on the missed object!)
    print("\n  [B] Per-object proofreading from ResEncM output (k = 0..5 clicks)")
    class_configs = [
        (5, "Whole dense granules (5 U 6)", 15),
        (6, "Dense granule cores (6)", 4),
        (2, "Mitochondria (2)", 350),
    ]
    per_obj_proof = {}
    for cid, cname, min_gt in class_configs:
        gt_all = get_class_mask(lbl_vol, cid)
        res_all = get_class_mask(pred_res, cid)
        l_gt, n_gt = ndi.label(gt_all, structure=np.ones((3, 3, 3), dtype=np.uint8))
        l_res, n_res = ndi.label(res_all, structure=np.ones((3, 3, 3), dtype=np.uint8))
        objs = [(int((l_gt == i).sum()), l_gt == i) for i in range(1, n_gt + 1) if int((l_gt == i).sum()) >= min_gt]
        objs.sort(key=lambda x: x[0], reverse=True)

        # Store per-object DSC across k = 0..5
        all_dices = {str(k): [] for k in range(6)}
        missed_recovery = []
        for oi, (vox, gt_obj) in enumerate(objs):
            ov = np.bincount(l_res[gt_obj], minlength=n_res + 1)
            ov[0] = 0
            has_seed = bool(ov.max() > 0)
            init_obj = (l_res == int(ov.argmax())) if has_seed else np.zeros_like(gt_obj, dtype=bool)
            d0, _ = compute_dice_iou(init_obj, gt_obj)
            all_dices["0"].append(d0)

            buf_o = init_session_with_seg(session, img_vol, init_obj)
            cur_o = init_obj.copy()
            obj_curve = [round(d0, 4)]
            for k in range(1, 6):
                ci = next_error_click(cur_o, gt_obj)
                if ci is None:
                    d_k, _ = compute_dice_iou(cur_o, gt_obj)
                    all_dices[str(k)].append(d_k)
                    obj_curve.append(round(d_k, 4))
                    continue
                pt, inc = ci
                session.add_point_interaction(pt, include_interaction=inc, run_prediction=True)
                cur_o = (buf_o.numpy() > 0).copy()
                d_k, _ = compute_dice_iou(cur_o, gt_obj)
                all_dices[str(k)].append(d_k)
                obj_curve.append(round(d_k, 4))

            if not has_seed:
                missed_recovery.append({"obj_index": oi, "gt_voxels": vox, "dsc_by_k": obj_curve})

        summary = {
            "class_name": cname,
            "n_objects": len(objs),
            "n_initially_missed": len(missed_recovery),
            "mean_dsc_by_k": {k: round(float(np.mean(v)), 4) for k, v in all_dices.items()},
            "median_dsc_by_k": {k: round(float(np.median(v)), 4) for k, v in all_dices.items()},
            "missed_object_recovery": missed_recovery,
        }
        per_obj_proof[str(cid)] = summary
        print(
            f"    {cname:28s} (n={len(objs):2d}, missed={len(missed_recovery)}): "
            + " | ".join(f"k={k}:{summary['mean_dsc_by_k'][str(k)]*100:.1f}%" for k in range(6))
        )
        for mr in missed_recovery:
            print(f"      -> Missed obj #{mr['obj_index']} ({mr['gt_voxels']} vox): {[round(x*100,1) for x in mr['dsc_by_k']]}%")

    return {
        "whole_volume_dense_granules_5u6": whole_dg_curve,
        "per_object_proofreading": per_obj_proof,
    }


def main() -> None:
    t0 = time.perf_counter()
    img_vol = tifffile.imread(DATA_DIR / "platelet-24.tif")
    lbl_vol = tifffile.imread(DATA_DIR / "platelet-24-labels.tif")
    pred_res = np.load(OUT_DIR / "pred_platelet24_resencm_aniso.npy")
    pred_iso = np.load(NNUNET_OLD_DIR / "pred_platelet24_tta.npy")
    hyb_npz = np.load(OUT_DIR / "hybrid_from_resencm_pred.npz")
    pred_hyb_c5 = hyb_npz["c5_hybrid_iso"].astype(bool)

    out = {
        "n2_spatial_bootstrap": run_n2_spatial_bootstrap(lbl_vol, pred_res, pred_iso, pred_hyb_c5),
        "n4_resencm_proofreading": run_n4_proofreading(img_vol, lbl_vol, pred_res),
    }
    out["total_time_s"] = round(time.perf_counter() - t0, 2)

    out_path = OUT_DIR / "round2_n2_n4_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Saved {out_path} in {out['total_time_s']}s")


if __name__ == "__main__":
    main()

