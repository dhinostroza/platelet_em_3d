# 3D segmentation and proofreading of human platelet organelles in SBF-SEM

Code and saved results for the manuscript:

> **Well-Configured Supervised vs. Promptable 3D Segmentation and Interactive Proofreading of Human Platelet Organelles in SBF-SEM**
> Daniel Hinostroza and Fabricio González-Andrade. Manuscript submitted, December 2026.

We compare a supervised model, nnU-Net v2 ResEncM, with a promptable foundation model, nnInteractive, on the public platelet dataset of Guay et al. (2021). nnInteractive is tested in two ways: proofreading the ResEncM output with a few clicks, and refining it automatically without clicks.

**Main findings**

1. **A well-configured supervised model works well.** ResEncM, trained on one small volume, reached an organelle MIoU of 0.590. This is close to the published ensemble of Guay et al. (0.595), although the confidence interval is wide.
2. **A few clicks can recover what it misses.** Starting from the ResEncM output, two simulated clicks (six with nnInteractive v2.1) recovered the one dense granule it had missed, once the granule was located.
3. **Automatic refinement depends on the starting model.** Without clicks, nnInteractive improved a weaker model (0.415 to 0.505) but not ResEncM (0.590 to 0.585). For ResEncM, nnInteractive was more useful for proofreading than for automatic refinement.

> All volumes come from one healthy donor. These results do not support clinical or diagnostic use.

## Main results

All values are for the test volume, `platelet-24`. MIoU is the mean over five organelle classes (2–6). The primary checkpoint is nnInteractive v1.0; v2.1 is a sensitivity check.

| Automatic method | Organelle MIoU |
| :--- | :---: |
| Guay et al. (2021), top-4 ensemble (published) | 0.595 |
| **nnU-Net v2 ResEncM** | **0.590** (95% CI 0.446–0.656) |
| ResEncM + click-free nnInteractive, dense vesicles replaced | 0.585 (95% CI 0.436–0.645) |
| Isotropic nnU-Net ablation (51 epochs) | 0.415 (95% CI 0.296–0.486) |

**Proofreading whole dense granules, starting from ResEncM (v1.0):**

| Clicks | DSC | Granules found (of 5) | Detection F1 (IoU ≥ 0.50) |
| :---: | :---: | :---: | :---: |
| 0 | 81.9 % | 4 | 0.727 |
| 2 | 85.4 % | 5 | 0.833 |
| 10 | 88.5 % | 5 | 0.833 |

With v2.1, the missed granule was recovered after six clicks. Clicks were simulated from the reference labels.

**Click-free refinement, same rule for both models.** Here mitochondria, dense vesicles and dense cores are all replaced with refined masks:

| Starting model | Alone | Refined, v1.0 | Refined, v2.1 |
| :--- | :---: | :---: | :---: |
| ResEncM | 0.590 | 0.560 | 0.518 |
| Isotropic ablation | 0.415 | 0.505 | 0.515 |

The replaced classes and Z resolution were chosen from test-set DSC, so the refined scores are optimistic.

## Data

The images and labels are not included here. Download them from the [dataset page of Guay et al.](https://leapmanlab.github.io/dense-cell/) and cite their paper: [doi.org/10.1038/s41598-021-81590-0](https://doi.org/10.1038/s41598-021-81590-0).

| Volume | Voxels (Z × Y × X) | Use |
| :--- | :---: | :--- |
| `platelet-50.tif` | 50 × 800 × 800 | Training |
| `platelet-24.tif` | 24 × 800 × 800 | Test |
| `platelet-full.tif` | 250 × 2000 × 2000 | Browsing in the app only |

Labels are in `platelet-50-labels.tif` and `platelet-24-labels.tif`. Voxels are 10 × 10 nm in XY and 50 nm in Z. The two labeled volumes do not overlap, but they are only 0.74 µm apart, so some platelets probably extend into both.

**Classes:** 0 background, 1 cell/cytoplasm, 2 mitochondria, 3 α-granules, 4 open canalicular system, 5 dense granule vesicle, 6 dense granule core. A whole dense granule is 5 ∪ 6.

## What is in this repository

| Path | Contents |
| :--- | :--- |
| `results/` | Saved metrics and masks: nnInteractive v1.0, isotropic ablation and µSAM |
| `results/resencm_aniso/` | ResEncM prediction, evaluation, click-free refinement and proofreading (v1.0) |
| `results/v2.1/` | nnInteractive v2.1 sensitivity results |
| `results/same_rule_hybrid.json` | Same-rule comparison shown above |
| `eval_results/pred_platelet24_tta.npy` | Isotropic ablation's prediction for the test volume |
| `models/` | nnInteractive configuration files, without weights |
| `figures/` | Figures of the submitted manuscript: `Figure1_2D_Overlay_Clean`, `Figure2_3D_Reconstruction_Clean`, `Figure3_Benchmark_Clean`, `Figure4_3D_Comparison_Clean`, `Figure5_Hybrid_Stats_Jitter`, `FigureS1_Interaction_Curve` and `Graphical_Abstract_iScience`. Any other file there is from an earlier draft |
| `versiones/`, `CORRECCIONES_2026-10-29.md` | Earlier versions and a log of corrections |

### Scripts

| Script | Purpose |
| :--- | :--- |
| `prepare_nnunet_aniso.py` | Prepare the nnU-Net dataset with the true 5:1 voxel spacing |
| `train_nnunet_resencm_colab.ipynb` | Train ResEncM and predict the test volume (Google Colab) |
| `evaluate_resencm_aniso.py` | Evaluate ResEncM and its click-free refinement |
| `run_reviewer2_round2_n2_n4.py` | Confidence intervals and proofreading from ResEncM |
| `run_same_rule_hybrid.py` | Same-rule comparison for both starting models |
| `run_resencm_v21_sensitivity.py` | Repeat the ResEncM refinement and proofreading with v2.1 |
| `test_nninteractive_platelets.py` | Compare click, box, and box + 2 clicks |
| `run_advanced_improvements.py` | Test Z resampling, extra prompts and topology rules |
| `run_hybrid_and_stats_experiments.py` | Isotropic refinement and per-object statistics |
| `run_reviewer2_phase1_metrics.py` | Detection, boundary, shape, click-curve and prompt-jitter metrics |
| `run_microsam_baseline.py` | µSAM baseline |
| `generate_publication_figures.py` | Generate Figures 1–5 and S1 from the saved results and the TIFF files |
| `generate_graphical_abstract_iscience.py` | Generate the graphical abstract |
| `export_to_docx.py` | Convert the Markdown manuscript drafts to Word |
| `app.py`, `app_en.py` | Interactive 3D viewer in English and Spanish |

## Setup

The analyses used Python 3.11 on an Apple M2 Max (64 GB). ResEncM was trained on an NVIDIA T4 in Google Colab.

```bash
git clone https://github.com/dhinostroza/platelet_em_3d.git
cd platelet_em_3d
python3.11 -m venv .venv
source .venv/bin/activate
pip install nninteractive==2.8.2 nnunetv2==2.9.0 numpy scipy scikit-image tifffile matplotlib nibabel pandas streamlit plotly python-docx
```

The isotropic ablation was trained with nnU-Net v2.8.1. The µSAM baseline also needs [micro-sam](https://github.com/computational-cell-analytics/micro-sam).

Before running anything:

1. **Set the data folder.** Most scripts have a fixed `PROJECT_DIR` near the top. The simplest choice is this repository's folder: put the TIFF files in `data/`, and the scripts will also find `eval_results/`.
2. **Add the nnInteractive weights.** Get them from [MIC-DKFZ/nnInteractive](https://huggingface.co/MIC-DKFZ/nnInteractive) and save each one as `models/models/nnInteractive_v1.0/fold_0/checkpoint_final.pth` or `models/models/nnInteractive_v2.1/fold_0/checkpoint_final.pth`.
3. **Back up `results/`.** The scripts overwrite saved files. `test_nninteractive_platelets.py`, `run_advanced_improvements.py` and `run_hybrid_and_stats_experiments.py` now use v2.1 by default but write to `results/`, which holds the v1.0 results.

### Examples

```bash
# Evaluate the saved ResEncM prediction and its click-free refinement
python evaluate_resencm_aniso.py

# Proofreading and confidence intervals
python run_reviewer2_round2_n2_n4.py

# Same-rule comparison (no weights or PROJECT_DIR change needed)
python run_same_rule_hybrid.py data/platelet-24-labels.tif eval_results/pred_platelet24_tta.npy

# Open the 3D viewer
streamlit run app.py
```

## What cannot be reproduced from this repository alone

The trained nnU-Net weights are not included, for either ResEncM or the isotropic ablation. Both test predictions are included, so the evaluations can be rerun without training. The notebook contains the ResEncM training steps.

## Licenses

The code in this repository is available under the [MIT License](LICENSE). That license does not cover the dataset or the nnInteractive files. The nnInteractive files in `models/` carry their own CC BY-NC-SA 4.0 license. The dataset belongs to its original authors.

## Citation

Please cite the manuscript above and the work it builds on:

- Dataset: Guay et al., *Scientific Reports* 2021, [doi.org/10.1038/s41598-021-81590-0](https://doi.org/10.1038/s41598-021-81590-0)
- [nnU-Net](https://github.com/MIC-DKFZ/nnUNet), [nnInteractive](https://github.com/MIC-DKFZ/nnInteractive) and [micro-sam](https://github.com/computational-cell-analytics/micro-sam)

## AI assistance

Gemini and Claude models helped write and correct the code. The authors reviewed the work and are responsible for it.
