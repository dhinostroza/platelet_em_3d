#!/usr/bin/env python3
"""nnInteractive v2.1 sensitivity runs starting from the ResEncM prediction.

Reuses the v1.0 code unchanged, swapping only the checkpoint and the output folder:
  hybrid  click-free refinement of ResEncM (evaluate_resencm_aniso.py)
  proof   interactive proofreading of ResEncM (run_reviewer2_round2_n2_n4.py)
  boot    paired 16-tile bootstrap of MIoU^(org), class-5 replacement minus ResEncM alone

In resencm_full_evaluation.json only the "hybrid_from_resencm*" keys are v2.1;
the other sections are ResEncM scores and the v1.0 per-object comparison.

Usage: python run_resencm_v21_sensitivity.py hybrid|proof|boot
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import tifffile

import run_reviewer2_round2_n2_n4 as proof

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "models" / "nnInteractive_v2.1"
PRED = ROOT / "results" / "resencm_aniso" / "pred_platelet24_resencm_aniso.npy"
OUT = ROOT / "results" / "v2.1" / "resencm_aniso"


def bootstrap(gt, pred, hybrid):
    samples = np.random.default_rng(42).integers(0, 16, size=(10000, 16))

    def miou(vol):
        n = np.zeros((2, 16, 5))
        for t in range(16):
            y, x = t // 4 * 200, t % 4 * 200
            p, g = vol[:, y:y + 200, x:x + 200], gt[:, y:y + 200, x:x + 200]
            for j, c in enumerate(range(2, 7)):
                n[:, t, j] = ((p == c) & (g == c)).sum(), ((p == c) | (g == c)).sum()
        point = (n[0].sum(0) / n[1].sum(0)).mean()
        return point, (n[0][samples].sum(1) / n[1][samples].sum(1)).mean(1)

    def ci(v):
        return [round(float(q), 4) for q in np.percentile(v, [2.5, 97.5])]

    p0, b0 = miou(pred)
    out = {"resencm": {"miou_org": round(p0, 4), "ci95": ci(b0)}}
    for key in ("c5_hybrid_native", "c5_hybrid_iso"):
        vol = pred.copy()
        vol[np.isin(vol, [5, 6])] = 1
        vol[hybrid[key].astype(bool)] = 5
        vol[pred == 6] = 6
        p, b = miou(vol)
        out[key] = {"miou_org": round(p, 4), "ci95": ci(b), "diff": round(p - p0, 4), "diff_ci95": ci(b - b0)}
    return out


def main():
    mode = sys.argv[1] if len(sys.argv) == 2 else ""
    if mode not in ("hybrid", "proof", "boot"):
        sys.exit(__doc__)
    OUT.mkdir(parents=True, exist_ok=True)
    if mode == "hybrid":
        import evaluate_resencm_aniso as hyb

        shutil.copy(PRED, OUT / PRED.name)  # evaluate_resencm_aniso reads and writes in one folder
        hyb.MODEL_V1_DIR, hyb.OUT_DIR = MODEL, OUT
        hyb.main()
        (OUT / PRED.name).unlink()
        return
    gt = tifffile.imread(proof.DATA_DIR / "platelet-24-labels.tif")
    pred = np.load(PRED)
    if mode == "proof":
        proof.MODEL_V1_DIR = MODEL
        t0 = time.perf_counter()
        res = proof.run_n4_proofreading(tifffile.imread(proof.DATA_DIR / "platelet-24.tif"), gt, pred)
        res.update(model="nnInteractive_v2.1", total_time_s=round(time.perf_counter() - t0, 1))
        name = "proofreading_v21.json"
    else:
        # Self-check: the v1.0 masks must reproduce the published 0.5846 (diff -0.0054)
        v1 = bootstrap(gt, pred, np.load(PRED.parent / "hybrid_from_resencm_pred.npz"))
        assert v1["c5_hybrid_iso"]["miou_org"] == 0.5846 and v1["c5_hybrid_iso"]["diff"] == -0.0054, v1
        res = {"v1.0": v1, "v2.1": bootstrap(gt, pred, np.load(OUT / "hybrid_from_resencm_pred.npz"))}
        name = "bootstrap_miou.json"
    (OUT / name).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2)[:2500])


if __name__ == "__main__":
    main()
