"""Click-free hybrid under one rule for both seed models (isotropic nnU-Net and ResEncM).

Rule: replace mitochondria (2), dense vesicles (5) and dense cores (6) with the refined masks,
using for each class the Z resolution (native or 5x) with the higher whole-volume DSC on the
test labels; keep cell, alpha-granules and OCS from the seed model.

Usage: run_same_rule_hybrid.py LABELS.tif ISO_PRED.npy
"""
import json
import sys
from pathlib import Path

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parent / "results"
SAMPLES = np.random.default_rng(42).integers(0, 16, size=(10000, 16))


def miou(vol, gt):
    n = np.zeros((2, 16, 5))
    for t in range(16):
        y, x = t // 4 * 200, t % 4 * 200
        p, g = vol[:, y:y + 200, x:x + 200], gt[:, y:y + 200, x:x + 200]
        for j, c in enumerate(range(2, 7)):
            n[:, t, j] = ((p == c) & (g == c)).sum(), ((p == c) | (g == c)).sum()
    return (n[0].sum(0) / n[1].sum(0)).mean(), (n[0][SAMPLES].sum(1) / n[1][SAMPLES].sum(1)).mean(1)


def dsc(p, g):
    return 2 * (p & g).sum() / (p.sum() + g.sum())


def same_rule(pred, masks, gt):
    ref = {2: gt == 2, 5: np.isin(gt, [5, 6]), 6: gt == 6}
    pick = {c: max(("native", "iso"), key=lambda s: dsc(masks[f"c{c}_hybrid_{s}"].astype(bool), ref[c])) for c in ref}
    mito, dense, core = (masks[f"c{c}_hybrid_{pick[c]}"].astype(bool) for c in (2, 5, 6))
    out = pred.copy()
    out[np.isin(out, [2, 5, 6])] = 1
    out[mito] = 2
    out[dense & ~core] = 5
    out[core] = 6
    return out, pick


def main():
    gt, iso = tifffile.imread(sys.argv[1]), np.load(sys.argv[2])
    res = np.load(ROOT / "resencm_aniso/pred_platelet24_resencm_aniso.npy")
    runs = {
        "isotropic_v1.0": (iso, "hybrid_platelet24_pred.npz"),
        "isotropic_v2.1": (iso, "v2.1/hybrid_platelet24_pred.npz"),
        "resencm_v1.0": (res, "resencm_aniso/hybrid_from_resencm_pred.npz"),
        "resencm_v2.1": (res, "v2.1/resencm_aniso/hybrid_from_resencm_pred.npz"),
    }
    out = {}
    for name, (pred, f) in runs.items():
        vol, pick = same_rule(pred, np.load(ROOT / f), gt)
        p0, b0 = miou(pred, gt)
        p, b = miou(vol, gt)
        q = lambda v: [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])]
        out[name] = {"alone": round(p0, 4), "hybrid": round(p, 4), "hybrid_ci95": q(b),
                     "diff": round(p - p0, 4), "diff_ci95": q(b - b0), "z_resolution": pick}
    # Must reproduce the previously published values.
    assert [round(out[k][m], 3) for k, m in (("isotropic_v1.0", "alone"), ("isotropic_v1.0", "hybrid"),
            ("isotropic_v2.1", "hybrid"), ("resencm_v1.0", "alone"))] == [0.415, 0.505, 0.515, 0.590]
    (ROOT / "same_rule_hybrid.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
