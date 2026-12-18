# Supplementary Material

**Manuscript:** *Promptable 3D Deep Learning for Volumetric Segmentation of Human Platelet Organelles in Serial Block-Face Scanning Electron Microscopy*  
**Authors:** Daniel Hinostroza, Fabricio González-Andrade

---

## Supplementary Table S1: nnInteractive v2.1 per-object DSC on platelet-24.tif (3 largest objects per class; maximum / mean $\pm$ SD)

| Class | 1 click | 2D box | Box + 2 clicks | Mean latency, 2D box (s) |
| :--- | :---: | :---: | :---: | :---: |
| 1 Cell | 17.2 / $7.3 \pm 7.1$ | 83.2 / $77.4 \pm 4.1$ | 88.5 / $83.1 \pm 4.2$ | 14.07 |
| 2 Mitochondria | 50.0 / $41.2 \pm 6.4$ | 81.2 / $66.7 \pm 10.4$ | 89.9 / $82.7 \pm 6.0$ | 1.30 |
| 3 $\alpha$-granule | 84.5 / $70.7 \pm 9.8$ | 86.3 / $84.2 \pm 3.0$ | 90.1 / $88.2 \pm 1.4$ | 1.30 |
| 4 OCS | 26.1 / $20.2 \pm 4.9$ | 47.3 / $36.3 \pm 8.7$ | 62.7 / $51.1 \pm 10.1$ | 1.79 |
| 5 $\cup$ 6 Whole dense granule | 80.2 / $51.2 \pm 20.5$ | 91.1 / $87.8 \pm 3.0$ | 90.1 / $89.1 \pm 0.8$ | 1.31 |
| 6 Dense granule core | 85.7 / $73.1 \pm 13.8$ | 78.5 / $70.6 \pm 10.3$ | 88.8 / $82.6 \pm 6.0$ | 1.32 |

SD denotes population standard deviation across the 3 evaluated objects (with 3D distance-watershed splitting for touching cells and $\alpha$-granules).

---

## Supplementary Table S2: Direct single-object DSC comparison and four enhancements on platelet-24.tif ($n = 1$ largest object per class)

| Class | nnU-Net | Box + 2 clicks | nnU-Net-seeded | Dual box + scribble | $5\times$ isotropic $Z$ (box / box + 2 clicks) | + topology |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 Cell | 24.1 % | 78.3 % | 13.1 % | 62.7 % | — | 78.3 % |
| 2 Mitochondrion | 71.0 % | 89.9 % | 51.0 % | 87.8 % | 71.7 % / 91.6 % | 91.6 % |
| 3 $\alpha$-granule | 81.5 % | 87.7 % | 87.2 % | 86.8 % | 84.6 % / 88.6 % | 88.6 % |
| 4 OCS | 83.4 % | 52.6 % | 48.2 % | 47.0 % | 48.2 % / 41.7 % | 41.6 % |
| 5 $\cup$ 6 Whole dense granule | 50.5 % | 90.1 % | 90.7 % | 90.3 % | 89.9 % / 90.9 % | 90.9 % |
| 6 Dense granule core | 60.8 % | 74.5 % | 79.0 % | 64.0 % | 59.5 % / 85.7 % | 85.7 % |

---

![Supplementary Figure S1: Prompt ablation and head-to-head single-object DSC comparison](figures/Figure3_Benchmark_Clean.png)

**Supplementary Figure S1:** Quantitative benchmark summary across all six platelet compartments on `platelet-24.tif`. **(A)** nnInteractive v2.1 prompt ablation across the three largest objects per class (Supplementary Table S1). **(B)** Head-to-head comparison on the largest object per class (nnU-Net v2.8.1 vs. nnInteractive v2.1 box + 2 clicks; Supplementary Table S2).

---

## Supplementary Table S3: Zero-shot nnInteractive v2.1 per-object DSC on platelet-50.tif (2 largest objects per class; maximum / mean $\pm$ SD)

| Class | 1 click | 2D box | Box + 2 clicks | Mean latency, 2D box (s) |
| :--- | :---: | :---: | :---: | :---: |
| 1 Cell | 6.6 / $4.6 \pm 2.0$ | 68.9 / $56.7 \pm 12.2$ | 78.6 / $61.8 \pm 16.8$ | 20.42 |
| 2 Mitochondria | 86.9 / $68.8 \pm 18.0$ | 89.2 / $87.9 \pm 1.3$ | 90.4 / $90.0 \pm 0.4$ | 2.07 |
| 3 $\alpha$-granule | 92.8 / $89.6 \pm 3.2$ | 90.7 / $90.7 \pm 0.0$ | 92.6 / $92.4 \pm 0.2$ | 1.35 |
| 4 OCS | 86.1 / $69.2 \pm 16.8$ | 87.0 / $73.7 \pm 13.2$ | 89.4 / $88.6 \pm 0.8$ | 1.34 |
| 5 $\cup$ 6 Whole dense granule | 60.7 / $50.1 \pm 10.6$ | 74.4 / $73.5 \pm 0.9$ | 80.2 / $78.7 \pm 1.5$ | 1.31 |
| 6 Dense granule core | 88.6 / $83.4 \pm 5.2$ | 87.7 / $85.3 \pm 2.5$ | 87.9 / $86.2 \pm 1.7$ | 1.27 |

---

## Supplementary Table S4: Monte Carlo prompt-jitter robustness on the three largest unsplit objects per compact organelle class (5 trials/object; mean $\pm$ SD DSC)

| Class | Clean box+2 | $\pm 10\%$ jitter ($\Delta$) | $\pm 15\%$ jitter ($\Delta$) |
| :--- | :---: | :---: | :---: |
| Mitochondria | 87.3 % | $83.8 \pm 8.2\%$ (−3.5 pp) | $85.9 \pm 3.8\%$ (−1.4 pp) |
| Whole dense granules | 89.1 % | $89.1 \pm 2.0\%$ (−0.1 pp) | $87.8 \pm 3.1\%$ (−1.3 pp) |
| $\alpha$-granules (unsplit clusters) | 64.2 % | $58.3 \pm 12.8\%$ (−5.8 pp) | $55.5 \pm 16.9\%$ (−8.7 pp) |
| Dense granule cores | 82.6 % | $73.9 \pm 14.1\%$ (−8.7 pp) | $76.5 \pm 9.2\%$ (−6.1 pp) |

For $\alpha$-granules, the three largest unsplit connected components represent touching multi-granule clusters (49,523–93,811 voxels), explaining the lower clean baseline ($64.2\%$) compared with watershed-separated single granules ($88.2\%$ in Supplementary Table S1).

---

## Supplementary Table S5: CLAIM 2024 Checklist

Guideline: Tejani AS et al., Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update (*Radiol Artif Intell* 2024;6(4):e240300).

| Item | Section / Topic | Manuscript Location | Notes / Status |
| :---: | :--- | :--- | :--- |
| 1 | Title / Abstract: identify AI technology | Title, Abstract | Promptable 3D foundation model (nnInteractive v2.1) vs. supervised 3D CNN (nnU-Net v2.8.1). |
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
| 22 | Model architecture description | Section 2.2 | Residual-encoder 3D U-Net (nnInteractive v2.1); 3D full-resolution nnU-Net v2.8.1. |
| 23 | Software libraries, frameworks, versions | Section 2.2, Code Availability | Python 3.11, PyTorch (MPS), nninteractive v2.8.2, nnU-Net v2.8.1, tifffile, scikit-image, scipy. |
| 24 | Initialization of model parameters | Section 2.2 | Pretrained MIC-DKFZ/nnInteractive v2.1 weights (no fine-tuning); nnU-Net trained from scratch. |
| 25 | Training details (epochs, stopping) | Section 2.2 | nnU-Net fold 0, 51 epochs, best in-sample EMA pseudo-Dice checkpoint (epoch 45). |
| 26 | Model selection method | Section 2.2, Section 3.2 | Highest in-sample training-volume EMA pseudo-Dice (87.39%); platelet-24 is the sole disjoint test volume. |
| 27 | Ensembling techniques | Section 2.2, Section 4.2 | Single fold (fold 0) with mirroring TTA; 5-fold ensembling noted as limitation. |
| 28 | Metrics of model performance | Section 2.3 | 3D DSC, IoU, volume, Marching Cubes surface area, sphericity, inference latency. |
| 29 | Statistical measures of uncertainty | Section 2.3, Table 3 | 10,000-resample bootstrap 95% CIs, medians/IQRs, and Bonferroni-adjusted paired Wilcoxon tests across all 75 compact organelles. |
| 30 | Robustness / sensitivity analysis | Section 2.2, Section 3.3, Supp. Tables S1–S4 | Prompt ablation, $5\times$ $Z$-resampling, whole-volume seeding, topology rules, and 5-trial Monte Carlo prompt-jitter robustness. |
| 31 | Methods for explainability / interpretability | Section 3.4, Figure 3 | Qualitative and volumetric 3D TP/FP/FN error analysis. |
| 32 | Validation on external or additional partitions | Section 3.3, Supp. Table S3 | Zero-shot nnInteractive evaluation on platelet-50.tif (unseen by nnInteractive). |
| 33 | Clinical / workflow latency | Section 3.3, Supp. Tables S1 & S3 | Mean 2D-box inference latency ($1.30\text{–}1.79\text{ s}$ for organelles; $14.07\text{–}20.42\text{ s}$ for cell). |
| 34 | Flow of participants / data | Section 2.1, Section 3.1 | Partition sizes and labeled voxel volumes reported. |
| 35 | Demographic / dataset characteristics | Section 2.1, Table 1 | Single healthy donor (Subject 1); voxel dimensions and labeled volumes. |
| 36 | Organelle distribution in reference standard | Section 3.1, Table 1 | Volume fractions and 3D object counts in platelet-24 and platelet-50. |
| 37 | Performance metrics on test partition | Sections 3.2–3.3, Tables 2–3, Figures 1–4 | Whole-volume (nnU-Net vs. click-free hybrid) and all-object paired DSC. |
| 38 | Downstream morphometric impact | Section 3.2, Section 3.4, Table 2 | Dense-granule volume recovery doubled from 29.6% (nnU-Net) to 60.3% (click-free hybrid). |
| 39 | Failure analysis | Section 3.4, Figure 3 | Missed dense granules (3/5) and volumetric under-segmentation (nnU-Net); branching OCS over-segmentation (nnInteractive). |
| 40 | Study limitations | Section 4.2 | Single donor, algorithmic (jittered) prompts, small $n=5$ dense granules, single-fold nnU-Net, $5\times$ $Z$-anisotropy. |
| 41 | Implications for practice / generalizability | Section 4.1, Section 4.2 | Class-selective hybrid workflow; non-diagnostic scope; RadContour and dcmnorm outlook. |
| 42 | Code and data availability | Declarations | Public dataset DOI included; code repository at https://github.com/dhinostroza/platelet_em_3d. |
| 43 | Registration / protocol | N/A | Retrospective methodological study; not a prospective clinical trial. |
| 44 | Funding and conflicts of interest | Declarations | Funding, Competing Interests, Author Contributions, and AI-use disclosure included. |

