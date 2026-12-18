# Supplementary Material

**Manuscript:** *Promptable 3D Deep Learning for Volumetric Segmentation of Human Platelet Organelles in Serial Block-Face Scanning Electron Microscopy*  
**Authors:** Daniel Hinostroza, Fabricio González-Andrade

---

## Supplementary Table S1: nnInteractive v1.0 per-object DSC on platelet-24.tif (3 largest 6-connected objects per class; maximum / mean $\pm$ SD)

| Class | 1 click | 2D box | Box + 2 clicks | Mean latency, 2D box (s) |
| :--- | :---: | :---: | :---: | :---: |
| 1 Cell | 21.0 / $8.1 \pm 9.2$ | 82.2 / $76.5 \pm 4.1$ | 88.0 / $80.9 \pm 5.0$ | 15.90 |
| 2 Mitochondria | 50.4 / $41.5 \pm 6.3$ | 83.7 / $67.5 \pm 12.1$ | 86.7 / $79.9 \pm 5.4$ | 1.38 |
| 3 $\alpha$-granule | 82.0 / $66.9 \pm 10.8$ | 82.3 / $72.6 \pm 13.3$ | 86.5 / $85.1 \pm 2.0$ | 1.39 |
| 4 OCS | 28.3 / $21.6 \pm 5.0$ | 38.8 / $30.6 \pm 6.5$ | 49.6 / $42.7 \pm 5.9$ | 2.08 |
| 5 $\cup$ 6 Whole dense granule | 68.8 / $47.7 \pm 16.0$ | 87.1 / $84.0 \pm 2.2$ | 90.7 / $88.8 \pm 1.5$ | 1.58 |
| 6 Dense granule core | 81.6 / $73.9 \pm 8.0$ | 77.5 / $72.5 \pm 3.9$ | 87.6 / $84.5 \pm 3.5$ | 2.25 |

SD denotes population standard deviation across the 3 largest 6-connected objects (with 3D distance-watershed splitting for touching cells and $\alpha$-granules; Apple M2 Max, 64 GB RAM).

---

## Supplementary Table S2: Direct single-object DSC comparison and four enhancements on platelet-24.tif ($n = 1$ largest object per class; nnInteractive v1.0)

| Class | nnU-Net | Box + 2 clicks | nnU-Net-seeded | Dual box + scribble | $5\times$ isotropic $Z$ (box / box + 2 clicks) | + topology |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 Cell | 24.1 % | 78.3 % | 29.0 % | 74.6 % | — | 77.9 % |
| 2 Mitochondrion | 71.0 % | 86.7 % | 49.6 % | 85.2 % | 90.7 % / 91.9 % | 91.9 % |
| 3 $\alpha$-granule | 81.5 % | 86.5 % | 84.1 % | 86.0 % | 85.9 % / 87.2 % | 87.2 % |
| 4 OCS | 83.4 % | 43.4 % | 45.2 % | 42.6 % | 36.3 % / 38.2 % | 38.2 % |
| 5 $\cup$ 6 Whole dense granule | 50.5 % | 90.7 % | 88.1 % | 91.0 % | 92.0 % / 91.9 % | 91.9 % |
| 6 Dense granule core | 60.8 % | 87.6 % | 84.6 % | 79.4 % | 54.2 % / 84.3 % | 84.3 % |

---

![Supplementary Figure S1: Prompt ablation and head-to-head single-object DSC comparison](figures/Figure3_Benchmark_Clean.png)

**Supplementary Figure S1:** Quantitative benchmark summary across all six platelet compartments on `platelet-24.tif`. **(A)** nnInteractive v1.0 prompt ablation across the three largest 6-connected objects per class (Supplementary Table S1). **(B)** Head-to-head comparison on the largest object per class (nnU-Net v2.8.1 vs. nnInteractive v1.0 box + 2 clicks; Supplementary Table S2).

---

## Supplementary Table S3: Zero-shot nnInteractive v1.0 per-object DSC on platelet-50.tif (2 largest objects per class; maximum / mean $\pm$ SD)

| Class | 1 click | 2D box | Box + 2 clicks | Mean latency, 2D box (s) |
| :--- | :---: | :---: | :---: | :---: |
| 1 Cell | 2.6 / $1.3 \pm 1.2$ | 74.6 / $60.5 \pm 14.0$ | 82.2 / $66.4 \pm 15.8$ | 21.37 |
| 2 Mitochondria | 89.1 / $70.7 \pm 18.5$ | 89.7 / $88.4 \pm 1.3$ | 91.8 / $90.9 \pm 0.9$ | 2.22 |
| 3 $\alpha$-granule | 89.8 / $88.2 \pm 1.6$ | 88.9 / $87.0 \pm 1.8$ | 92.0 / $90.9 \pm 1.1$ | 1.46 |
| 4 OCS | 85.7 / $55.6 \pm 30.1$ | 86.8 / $68.2 \pm 18.6$ | 88.9 / $87.4 \pm 1.5$ | 1.40 |
| 5 $\cup$ 6 Whole dense granule | 64.5 / $52.8 \pm 11.8$ | 75.9 / $74.5 \pm 1.5$ | 80.4 / $74.0 \pm 6.4$ | 1.40 |
| 6 Dense granule core | 82.1 / $68.1 \pm 14.0$ | 84.7 / $76.5 \pm 8.2$ | 87.7 / $83.9 \pm 3.8$ | 1.42 |

---

## Supplementary Table S4: Monte Carlo prompt-jitter robustness on the three largest unsplit 26-connected objects per compact organelle class (20 trials/object; nnInteractive v1.0; mean $\pm$ SD DSC)

| Class | Clean box+2 | $\pm 10\%$ jitter ($\Delta$) | $\pm 15\%$ jitter ($\Delta$) |
| :--- | :---: | :---: | :---: |
| Mitochondria | 83.7 % | $82.6 \pm 4.0\%$ (−1.1 pp) | $82.5 \pm 4.3\%$ (−1.2 pp) |
| Whole dense granules | 88.8 % | $87.0 \pm 4.0\%$ (−1.8 pp) | $85.3 \pm 5.9\%$ (−3.4 pp) |
| $\alpha$-granules (unsplit clusters) | 52.2 % | $52.3 \pm 13.9\%$ (+0.1 pp) | $50.3 \pm 15.4\%$ (−1.8 pp) |
| Dense granule cores | 84.5 % | $78.8 \pm 9.6\%$ (−5.7 pp) | $76.8 \pm 10.7\%$ (−7.7 pp) |

For $\alpha$-granules, the three largest unsplit 26-connected components represent touching multi-granule clusters (49,523–93,811 voxels), explaining the lower clean baseline ($52.2\%$) compared with watershed-separated single granules ($85.1\%$ in Supplementary Table S1).

---

![Supplementary Figure S2: nnInteractive v1.0 1–10 click interaction curve](figures/FigureS2_Interaction_Curve.png)

**Supplementary Figure S2:** Mean per-object 3D DSC ($\pm$ SD) as a function of corrective clicks (2D bounding box plus 0 to 10 clicks placed at the 3D padded distance-transform peak of the largest remaining error region) on the three largest 26-connected objects per compact organelle class in `platelet-24.tif` (nnInteractive v1.0).

---

## Supplementary Table S5: Checkpoint sensitivity analysis — nnInteractive v1.0 (primary, ref [16]) vs. nnInteractive v2.1 (Hugging Face commit `00e3c218`, `nninteractive` v2.8.2) on platelet-24.tif

| Benchmark measure | nnInteractive v1.0 | nnInteractive v2.1 | $\Delta$ (v2.1 − v1.0) |
| :--- | :---: | :---: | :---: |
| Click-free hybrid: Whole dense granules (native DSC) | 65.3 % | **68.1 %** | +2.8 pp |
| Click-free hybrid: Dense granule cores ($5\times$ iso DSC) | 70.7 % | **70.9 %** | +0.2 pp |
| Click-free hybrid: Mitochondria (best DSC) | 63.3 % ($5\times$ iso) | **63.8 %** (native) | +0.5 pp |
| Click-free hybrid: $\alpha$-granules (best DSC) | 49.6 % | **50.6 %** | +1.0 pp |
| Combined selective hybrid $\text{MIoU}^{(\text{org})}$ | 0.505 | **0.515** | +0.010 |
| All-object upper bound ($n=18$): Mitochondria mean | 80.9 % | **83.2 %** | +2.3 pp |
| All-object upper bound ($n=47$): $\alpha$-granules mean | 76.8 % | **78.7 %** | +1.9 pp |
| All-object upper bound ($n=5$): Whole dense granules mean | 85.2 % (5/5) | **86.7 %** (5/5) | +1.5 pp |
| All-object upper bound ($n=5$): Dense cores mean | **77.4 %** (4/5) | 76.0 % (5/5) | −1.4 pp |
| Per-object top-3: OCS mean (box + 2 clicks) | 42.7 % | **51.1 %** | +8.4 pp |
| Largest single dense core (native box + 2 clicks) | **87.6 %** | 74.5 % | −13.1 pp |

All qualitative conclusions (compact-organelle advantage, OCS weakness, and class-selective hybrid trade-off) are preserved across both checkpoints.

---

## Supplementary Table S6: Object-level detection (Precision, Recall, F1) and largest-object boundary (HD95, NSD) & 3D morphometry on platelet-24.tif (nnInteractive v1.0)

| Class | Detection F1@0.25 (nnU-Net → Hybrid) | Detection F1@0.50 (nnU-Net → Hybrid) | Largest-object HD95 (nnU-Net vs. nnI box+2) | Largest-object $\text{NSD}_{50\text{nm}}$ (nnU-Net vs. nnI box+2) | Largest-object Sphericity $\Psi$ (GT / nnU-Net / nnI box+2) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Mitochondria ($n=18$) | 0.579 → **0.667** | 0.263 → **0.444** | 384.4 vs. **53.9 nm** | 77.5 % vs. **94.1 %** | 0.491 / 0.564 / **0.518** |
| $\alpha$-granules ($n=47$) | 0.393 → **0.419** | **0.274** → 0.248 | 78.1 vs. **50.0 nm** | 90.7 % vs. **96.7 %** | 0.613 / 0.791 / **0.702** |
| OCS (largest object) | — | — | **102.5** vs. 193.4 nm | **93.3 %** vs. 53.1 % | 0.258 / **0.275** / 0.463 |
| Whole dense granules ($n=5$) | 0.364 → 0.364 | 0.182 → **0.364** | 136.0 vs. **50.0 nm** | 53.5 % vs. **99.5 %** | 0.745 / 0.500 / **0.743** |
| Dense granule cores ($n=5$) | 0.500 → 0.500 | 0.250 → **0.500** | 78.7 vs. **30.0 nm** | 78.0 % vs. **100.0 %** | 0.769 / 0.628 / **0.751** |

---

## Supplementary Table S7: CLAIM 2024 Checklist

Guideline: Tejani AS et al., Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update (*Radiol Artif Intell* 2024;6(4):e240300).

| Item | Section / Topic | Manuscript Location | Notes / Status |
| :---: | :--- | :--- | :--- |
| 1 | Title / Abstract: identify AI technology | Title, Abstract | Promptable 3D foundation model (nnInteractive v1.0; v2.1 sensitivity) vs. supervised 3D CNN (nnU-Net v2.8.1). |
| 2 | Structured summary (Abstract) | Abstract | Purpose, Materials and Methods, Results, Conclusion. |
| 3 | Scientific and clinical background | Section 1 | Platelet ultrastructure, inherited platelet disorders, SBF-SEM annotation bottleneck. |
| 4 | Study objectives and hypotheses | Section 1 | Three explicit methodological questions stated. |
| 5 | Study design (prospective/retrospective) | Section 2.1 | Retrospective methodological benchmark. |
| 6 | Study goal (model creation, evaluation) | Abstract, Section 2.1 | Comparative evaluation of pretrained vs. supervised segmentation. |
| 7 | Data sources | Section 2.1, Data Availability | Public Guay et al. (NIBIB, NIH) human platelet SBF-SEM dataset. |
| 8 | Eligibility criteria / donor info | Section 2.1 | Single donor (Subject 1); UAMS IRB approval and informed consent in original study. |
| 9 | Data preprocessing | Section 2.2 | Built-in float32 normalization (nnInteractive); $5\times$ linear $Z$-resampling tested. |
| 10 | Selection of data subsets | Section 2.1 | platelet-50 (train), platelet-24 (internal test), platelet-full (qualitative). |
| 11 | De-identification methods | Section 2.1, Ethics | Reviewed by NIBIB; no PII/PHI; cleared for public release. |
| 12 | Missing data / excluded slices | Section 2.1 | No slices excluded. |
| 13 | Image acquisition protocol | Section 2.1 | Zeiss Sigma 3View SBF-SEM, $10\text{ nm}$ $XY$, $50\text{ nm}$ $Z$, 16-bit TIFF. |
| 14 | Reference standard definition | Section 2.1 | Seven mutually exclusive voxel-level classes; whole dense granule = classes 5 $\cup$ 6. |
| 15 | Rationale for reference standard | Section 2.1 | Expert-reviewed manual 3D segmentation from benchmark dataset [4]. |
| 16 | Source of reference standard annotations | Section 2.1 | Tool-assisted manual segmentation in Amira by NIBIB laboratory members [4]. |
| 17 | Annotation tools | Section 2.1 | Amira (original dataset creation). |
| 18 | Inter-/intra-rater variability | Section 2.1 | Repeated expert review in Guay et al.; formal inter-rater metrics not reported in source dataset. |
| 19 | Intended sample size / power | Section 2.3, Section 3.3, Section 4.2 | Single donor; all 75 compact organelles in platelet-24 evaluated with paired statistics ($n=5$ dense granules limits power). |
| 20 | Data partition disjointness | Section 2.1 | Spatially disjoint along $y$ (platelet-24 vs. platelet-50), same donor/session. |
| 21 | Data augmentation / class imbalance | Section 2.2 | Default nnU-Net v2.8.1 3d_fullres pipeline with mirroring TTA. |
| 22 | Model architecture description | Section 2.4 | Residual-encoder 3D U-Net (nnInteractive v1.0; v2.1 sensitivity); 3D full-resolution nnU-Net v2.8.1. |
| 23 | Software libraries, frameworks, versions | Section 2.4, Code Availability | Apple M2 Max (64 GB), Python 3.11, PyTorch (MPS), nninteractive, nnU-Net v2.8.1, tifffile, scikit-image, scipy. |
| 24 | Initialization of model parameters | Section 2.4 | Pretrained MIC-DKFZ/nnInteractive v1.0 weights (no fine-tuning; v2.1 sensitivity); nnU-Net trained from scratch. |
| 25 | Training details (epochs, stopping) | Section 2.2 | nnU-Net fold 0, 51 epochs, best in-sample EMA pseudo-Dice checkpoint (epoch 45). |
| 26 | Model selection method | Section 2.2, Section 3.2 | Highest in-sample training-volume EMA pseudo-Dice (87.39%); platelet-24 is the sole disjoint test volume. |
| 27 | Ensembling techniques | Section 2.2, Section 4.2 | Single fold (fold 0) with mirroring TTA; 5-fold ensembling noted as limitation. |
| 28 | Metrics of model performance | Section 2.3 | 3D DSC, IoU, volume, Marching Cubes surface area, sphericity, inference latency. |
| 29 | Statistical measures of uncertainty | Section 2.3, Table 3 | 10,000-resample bootstrap 95% CIs, medians/IQRs, and Bonferroni-adjusted paired Wilcoxon tests across all 75 compact organelles. |
| 30 | Robustness / sensitivity analysis | Section 2.2, Section 3.3, Supp. Tables S1–S4 | Prompt ablation, $5\times$ $Z$-resampling, whole-volume seeding, topology rules, and 5-trial Monte Carlo prompt-jitter robustness. |
| 31 | Methods for explainability / interpretability | Section 3.4, Figure 3 | Qualitative and volumetric 3D TP/FP/FN error analysis. |
| 32 | Validation on external or additional partitions | Section 3.3, Supp. Table S3 | Zero-shot nnInteractive evaluation on platelet-50.tif (unseen by nnInteractive). |
| 33 | Clinical / workflow latency | Section 3.3, Supp. Tables S1 & S3 | Mean 2D-box inference latency ($1.38\text{–}2.25\text{ s}$ for organelles; $15.90\text{–}21.37\text{ s}$ for cell on M2 Max). |
| 34 | Flow of participants / data | Section 2.1, Section 3.1 | Partition sizes and labeled voxel volumes reported. |
| 35 | Demographic / dataset characteristics | Section 2.1, Table 1 | Single healthy donor (Subject 1); voxel dimensions and labeled volumes. |
| 36 | Organelle distribution in reference standard | Section 3.1, Table 1 | Volume fractions and 3D object counts in platelet-24 and platelet-50. |
| 37 | Performance metrics on test partition | Sections 3.2–3.3, Tables 2–3, Figures 1–4 | Whole-volume (nnU-Net vs. click-free hybrid) and all-object paired DSC. |
| 38 | Downstream morphometric impact | Section 3.2, Section 3.5, Table 7 | Dense-granule volume recovery doubled from 29.6% (nnU-Net) to 61.3% (click-free hybrid v1.0). |
| 39 | Failure analysis | Section 3.4, Figure 3 | Missed dense granules (3/5) and volumetric under-segmentation (nnU-Net); branching OCS over-segmentation (nnInteractive). |
| 40 | Study limitations | Section 4.2 | Single donor, algorithmic (jittered) prompts, small $n=5$ dense granules, single-fold nnU-Net, $5\times$ $Z$-anisotropy. |
| 41 | Implications for practice / generalizability | Section 4.1, Section 4.2 | Class-selective hybrid workflow; non-diagnostic scope; comparison with Guay et al. ensembles and inter-annotator ceiling. |
| 42 | Code and data availability | Declarations | Public dataset DOI included; code repository at https://github.com/dhinostroza/platelet_em_3d. |
| 43 | Registration / protocol | N/A | Retrospective methodological study; not a prospective clinical trial. |
| 44 | Funding and conflicts of interest | Declarations | Funding, Competing Interests, Author Contributions, and AI-use disclosure included. |

