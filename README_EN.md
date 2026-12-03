# 3D Volumetric Segmentation of Human Platelets in SBF-SEM (`MIC-DKFZ/nnInteractive` v1.0)

> Corrected on 29-oct-2026. What changed, and why, is in `CORRECCIONES_2026-10-29.md`.

## 1. Project Overview
This project evaluates **`MIC-DKFZ/nnInteractive` (v1.0)** on 3D serial block-face scanning electron microscopy (**SBF-SEM**) volumes of human platelets (`50 × 10 × 10 nm³` voxels: 10 nm in XY, 50 nm in Z; Guay et al., *Sci Rep* 2021;11:2561), running on the **Apple Silicon GPU (`mps`)**, and provides an interactive 3D dashboard (`app.py` / `app_en.py`).

### Dataset volumes
All three come from the Subject 1 acquisition of Guay et al. 2021 (Zeiss Sigma 3View SBF-SEM).
1. **`platelet-24.tif`** (`24 × 800 × 800` voxels, `1.2 × 8.0 × 8.0 µm`): the held-out test volume, with expert labels (`platelet-24-labels.tif`). In Guay et al. it is the evaluation volume (z 100–123, y 200–999, x 620–1419).
2. **`platelet-50.tif`** (`50 × 800 × 800` voxels, `2.5 × 8.0 × 8.0 µm`): the nnU-Net training volume, with expert labels (`platelet-50-labels.tif`); z 81–130, y 1073–1872, x 620–1419. It overlaps `platelet-24` in Z but not in Y: the two volumes are disjoint.
3. **`platelet-full.tif`** (`250 × 2000 × 2000` voxels, `12.5 × 20 × 20 µm`, `2.52 GB`): the whole acquisition, read page by page with `tifffile.TiffFile`. It contains both labeled volumes; the rest is unlabeled.

Labels: 0 background, 1 cell (cytoplasm), 2 mitochondria, 3 α granules, 4 open canalicular system (OCS), 5 dense granule (vesicle), 6 dense granule core. «Whole dense granule» is 5 ∪ 6.

---

## 2. Results on the test volume (`platelet-24.tif`)

### 2.1 nnU-Net v2.8.1, automatic, whole volume (TTA)
| Class | Test Dice |
| :--- | :---: |
| 1 Cell / cytoplasm | 92.0 % |
| 2 Mitochondria | 58.1 % |
| 3 α granules | 61.4 % |
| 4 OCS | 78.2 % |
| 5 ∪ 6 Whole dense granules | 42.6 % |
| 6 Dense granule core | 52.3 % |

Source: `eval_results/pred_platelet24_tta.npy` against `platelet-24-labels.tif`. The 87.39 % reported during training is nnU-Net's EMA pseudo-Dice on its own training volume, not a test result.

### 2.2 nnInteractive v1.0, per object (mean of the 3 largest objects per class)
Prompts are simulated from the expert labels: a click at the interior point, a box on the slice of largest cross-section, and two corrective clicks at the largest errors.

| Class | 1 click | 2D box | Box + 2 clicks |
| :--- | :---: | :---: | :---: |
| 1 Cell | 8.1 % | 76.5 % | 80.9 % |
| 2 Mitochondria | 41.5 % | 67.5 % | 79.9 % |
| 3 α granule | 66.9 % | 72.6 % | 85.1 % |
| 4 OCS | 21.6 % | 30.6 % | 42.7 % |
| 5 ∪ 6 Whole dense granule | 47.7 % | 84.0 % | 88.8 % |
| 6 Dense granule core | 73.9 % | 72.5 % | 84.5 % |

Source: `results/metrics_summary.json`. These per-object Dice values are **not** comparable with the whole-volume values of 2.1.

### 2.3 Same object, both models (the largest object of each class)
| Class | nnU-Net | nnInteractive box + 2 clicks | + 5× isotropic Z | + topology rules |
| :--- | :---: | :---: | :---: | :---: |
| 1 Cell | 24.1 % | 78.3 % | — | 77.9 % |
| 2 Mitochondrion | 71.0 % | 86.7 % | 91.9 % | 91.9 % |
| 3 α granule | 81.5 % | 86.5 % | 87.2 % | 87.2 % |
| 4 OCS | 83.4 % | 43.4 % | 38.2 % | 38.2 % |
| 5 ∪ 6 Whole dense granule | 50.5 % | 90.7 % | 91.9 % | 91.9 % |
| 6 Dense granule core | 60.8 % | 87.6 % | 84.3 % | 84.3 % |

Source: `results/advanced_improvements.json` (re-run on 29-oct-2026). nnU-Net here is its whole 3D object that overlaps the expert object most; for the cell, nnU-Net merges touching platelets into one object, hence 24.1 %. One object per class, so these are examples, not estimates. The 5× isotropic step resamples Z from 50 nm to 10 nm (linear interpolation), segments, and projects back. nnInteractive is better on compact organelles; nnU-Net is better on the OCS network. With prompts taken only from nnU-Net (no clicks, no expert labels), nnInteractive reaches 88.1 % on the dense granule, 84.6 % on the core and 84.1 % on the α granule.

### 2.4 Volume of the dense granules
On the whole test volume nnU-Net finds 6 dense granules where the expert labeled 5, but it captures only about 30 % of their volume (7,406 voxels against 25,009). The error is in the volume, not in the count.

---

## 3. Ultrastructure of the expert labels
Volume fraction of the labeled cell volume (`platelet-24` / `platelet-50`): α granules 5.4 % / 7.3 %, mitochondria 2.5 % / 1.0 %, OCS 4.4 % / 4.9 %, whole dense granules 0.30 % / 0.44 %.

These are a few platelets, most of them cut at the edges of the volume, from donors described as healthy. They are not reported per platelet and they do not support a diagnosis.

---

## 4. Running the Dashboard (English & Spanish)
```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m streamlit run app.py --server.port 8502
```
The packages were reinstalled in `.venv` on 29-oct-2026 (nninteractive, nnunetv2 2.8.1, torch 2.15, streamlit, plotly, tifffile).

Use the top-right **`🌐 Language / Idioma`** toggle (`🇺🇸 English` | `🇪🇸 Español`) to switch languages.
