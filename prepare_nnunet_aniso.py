#!/usr/bin/env python3
"""
Prepare Dataset002_PlateletsAniso for nnU-Net v2 (Phase 2A / Reviewer #2 M2):
  - Training volume: platelet-50.tif (50 x 800 x 800) with TRUE 5:1 anisotropic spacing
    (10 nm XY, 50 nm Z -> NIfTI spacing (0.01, 0.01, 0.05) in (X, Y, Z) order).
  - Test volume: platelet-24.tif (24 x 800 x 800) saved to imagesTs/ with identical spacing.
  - Creates a 5-subvolume spatial split (or single-volume fold 0) compatible with nnUNetPlannerResEncM.
"""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import tifffile

PROJECT_DIR = Path(
    "/Users/dhinostroza/Desktop/Clientes/2026-08-26 U Indoamérica/"
    "2026-09-29 Clases Hematología/2026-10-30 Clase 8 Segment/"
    "Plaquetas_microsc_electr"
)
DATA_DIR = PROJECT_DIR / "data"
WORKSPACE_DIR = Path(__file__).resolve().parent
NNUNET_WORK = WORKSPACE_DIR / "nnUNet_work"
RAW_DIR = NNUNET_WORK / "nnUNet_raw" / "Dataset002_PlateletsAniso"


def save_nifti_aniso(arr_zyx: np.ndarray, out_path: Path, is_label: bool = False) -> None:
    """Save (Z, Y, X) volume as NIfTI (X, Y, Z) with true 5:1 physical spacing (0.01, 0.01, 0.05) um."""
    arr_xyz = np.transpose(arr_zyx, (2, 1, 0))
    if is_label:
        arr_xyz = arr_xyz.astype(np.uint8)
    else:
        arr_xyz = arr_xyz.astype(np.float32)
    affine = np.diag([0.01, 0.01, 0.05, 1.0])
    img = nib.Nifti1Image(arr_xyz, affine)
    nib.save(img, str(out_path))


def main() -> None:
    for sub in ["imagesTr", "labelsTr", "imagesTs"]:
        (RAW_DIR / sub).mkdir(parents=True, exist_ok=True)
    (NNUNET_WORK / "nnUNet_preprocessed").mkdir(parents=True, exist_ok=True)
    (NNUNET_WORK / "nnUNet_results").mkdir(parents=True, exist_ok=True)

    img50 = tifffile.imread(str(DATA_DIR / "platelet-50.tif"))
    lbl50 = tifffile.imread(str(DATA_DIR / "platelet-50-labels.tif"))
    img24 = tifffile.imread(str(DATA_DIR / "platelet-24.tif"))

    # Split platelet-50 along Y into 4 non-overlapping 50x400x400 quadrants (2x2 in XY)
    # PLUS keep the full 50x800x800? Better: split into 4 spatially disjoint 50x400x400 tiles
    # so nnU-Net has a genuine held-out internal validation fold (no train=val memorization!)
    # AND can train 4 folds (or fold 0 with genuine val tile) while still seeing every pixel across folds.
    tiles = [
        ("platelet50_q0", slice(0, 400), slice(0, 400)),
        ("platelet50_q1", slice(0, 400), slice(400, 800)),
        ("platelet50_q2", slice(400, 800), slice(0, 400)),
        ("platelet50_q3", slice(400, 800), slice(400, 800)),
    ]
    for name, sy, sx in tiles:
        save_nifti_aniso(img50[:, sy, sx], RAW_DIR / "imagesTr" / f"{name}_0000.nii.gz", is_label=False)
        save_nifti_aniso(lbl50[:, sy, sx], RAW_DIR / "labelsTr" / f"{name}.nii.gz", is_label=True)
        print(f"[OK] Saved tile {name}: shape={img50[:, sy, sx].shape}, labels={np.unique(lbl50[:, sy, sx]).tolist()}")

    # Also save platelet-24 test volume to imagesTs
    save_nifti_aniso(img24, RAW_DIR / "imagesTs" / "platelet24_0000.nii.gz", is_label=False)
    print(f"[OK] Saved test volume platelet24: shape={img24.shape}")

    dataset_json = {
        "channel_names": {"0": "EM"},
        "labels": {
            "background": 0,
            "cell": 1,
            "mitochondria": 2,
            "alpha_granule": 3,
            "ocs": 4,
            "dense_granule_vesicle": 5,
            "dense_granule_core": 6,
        },
        "numTraining": len(tiles),
        "file_ending": ".nii.gz",
    }
    with open(RAW_DIR / "dataset.json", "w", encoding="utf-8") as f:
        json.dump(dataset_json, f, indent=2)
    print(f"[DONE] Prepared {RAW_DIR} with true (0.01, 0.01, 0.05) um anisotropic spacing.")


if __name__ == "__main__":
    main()

