# Supplementary Material: CLAIM 2024 Checklist

**Manuscript:** *Promptable 3D Deep Learning for Volumetric Segmentation of Human Platelet Organelles in Serial Block-Face Scanning Electron Microscopy*  
**Guideline:** Tejani AS et al., Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update (*Radiol Artif Intell* 2024;6(4):e240300).

| Item | Section / Topic | Manuscript Location | Notes / Status |
| :---: | :--- | :--- | :--- |
| 1 | Title / Abstract: identify AI technology | Title, Abstract | Promptable 3D foundation model (nnInteractive v1.0; v2.1 sensitivity) vs. supervised 3D CNN (nnU-Net v2.8.1). |
| 2 | Structured summary (Abstract) | Abstract | Purpose, Materials and Methods, Results, Conclusion. |
| 3 | Scientific and clinical background | Section 1 | Platelet ultrastructure, inherited platelet disorders, SBF-SEM annotation bottleneck. |
| 4 | Study objectives and hypotheses | Section 1 | Three explicit methodological hypotheses stated. |
| 5 | Study design (prospective/retrospective) | Section 2.1 | Retrospective methodological benchmark. |
| 6 | Study goal (model creation, evaluation, etc.) | Abstract, Section 2.1 | Comparative evaluation of pretrained vs. supervised segmentation. |
| 7 | Data sources | Section 2.2, Data Availability | Public Guay et al. (NIBIB, NIH) human platelet SBF-SEM dataset. |
| 8 | Eligibility criteria / donor info | Section 2.2 | Single donor (Subject 1); UAMS IRB approval and informed consent in original study. |
| 9 | Data preprocessing | Section 2.4 | Built-in float32 normalization (nnInteractive); $5\times$ linear $Z$-resampling tested. |
| 10 | Selection of data subsets | Section 2.3 | `platelet-50` (train), `platelet-24` (internal test), `platelet-full` (qualitative). |
| 11 | De-identification methods | Section 2.2, Ethics | Reviewed by NIBIB; no PII/PHI; cleared for public release. |
| 12 | Missing data / excluded slices | Section 2.2 | No slices excluded. |
| 13 | Image acquisition protocol | Section 2.2 | Zeiss Sigma 3View SBF-SEM, $10\text{ nm}$ $XY$, $50\text{ nm}$ $Z$, 16-bit TIFF. |
| 14 | Reference standard definition | Section 2.2 | Seven mutually exclusive voxel-level classes; whole dense granule = classes 5 $\cup$ 6. |
| 15 | Rationale for reference standard | Section 2.2 | Expert-reviewed manual 3D segmentation from benchmark dataset [4]. |
| 16 | Source of reference standard annotations | Section 2.2 | Tool-assisted manual segmentation in Amira by NIBIB laboratory members [4]. |
| 17 | Annotation tools | Section 2.2 | Amira (original dataset creation). |
| 18 | Inter-/intra-rater variability | Section 2.2 | Repeated expert review in Guay et al.; formal inter-rater metrics not reported in source dataset. |
| 19 | Intended sample size / power | Section 2.5, Section 3.8, Section 4.3 | Single donor; all 75 compact organelles in `platelet-24` evaluated with paired statistics ($n=5$ dense granules limits power). |
| 20 | Data partition disjointness | Section 2.3 | Spatially disjoint along $y$ (`platelet-24` vs. `platelet-50`), same donor/session. |
| 21 | Data augmentation / class imbalance | Section 2.4 | Default nnU-Net v2.8.1 `3d_fullres` pipeline with mirroring TTA. |
| 22 | Model architecture description | Section 2.4 | Residual-encoder 3D U-Net (nnInteractive v1.0; v2.1 sensitivity); 3D full-resolution nnU-Net v2.8.1. |
| 23 | Software libraries, frameworks, versions | Section 2.4, Code Availability | Apple M2 Max (64 GB), Python 3.11, PyTorch (MPS), nninteractive, nnU-Net v2.8.1, tifffile, scikit-image, scipy. |
| 24 | Initialization of model parameters | Section 2.4 | Pretrained `MIC-DKFZ/nnInteractive` v1.0 weights (no fine-tuning; v2.1 sensitivity); nnU-Net trained from scratch. |
| 25 | Training details (epochs, stopping) | Section 2.4 | nnU-Net fold 0, 51 epochs, best EMA pseudo-Dice checkpoint (epoch 45). |
| 26 | Model selection method | Section 2.4, Section 3.2 | Highest in-sample training-volume EMA pseudo-Dice (87.39%); `platelet-24` is the sole disjoint test volume. |
| 27 | Ensembling techniques | Section 2.4, Section 4.3 | Single fold (fold 0) with mirroring TTA; 5-fold ensembling noted as limitation. |
| 28 | Metrics of model performance | Section 2.5 | 3D DSC, IoU, volume, Marching Cubes surface area, sphericity, inference latency. |
| 29 | Statistical measures of uncertainty | Section 2.5, Table 8 | 10,000-resample bootstrap 95% CIs and two-sided paired Wilcoxon signed-rank tests across all 75 compact organelles. |
| 30 | Robustness / sensitivity analysis | Section 2.4, Section 3.9, Tables 4 & 9 | Prompt ablation, $5\times$ $Z$-resampling, whole-volume seeding, topology rules, and 5-trial Monte Carlo prompt-jitter robustness. |
| 31 | Methods for explainability / interpretability | Section 3.6 | Qualitative and volumetric failure analysis (under-segmentation vs. OCS branching). |
| 32 | Validation on external or additional partitions | Section 3.4, Table 5 | Zero-shot nnInteractive evaluation on `platelet-50.tif` (unseen by nnInteractive). |
| 33 | Clinical / workflow latency | Tables 3 & 5 | Mean 2D-box inference latency ($1.38\text{–}2.25\text{ s}$ for organelles; $15.90\text{–}21.37\text{ s}$ for cell on M2 Max). |
| 34 | Flow of participants / data | Table 1 | Partition sizes and labeled voxel volumes reported. |
| 35 | Demographic / dataset characteristics | Section 2.2, Table 1 | Single healthy donor (Subject 1); voxel dimensions and labeled volumes. |
| 36 | Organelle distribution in reference standard | Section 3.5, Table 6 | Volume fractions and 3D object counts in `platelet-24` and `platelet-50`. |
| 37 | Performance metrics on test partition | Sections 3.2–3.3, 3.7–3.8, Tables 2–4, 7–8 | Whole-volume (`nnU-Net` vs. click-free hybrid), per-object (`nnInteractive`), and all-object paired DSC. |
| 38 | Downstream morphometric impact | Section 3.5, Section 3.7, Table 7 | Dense-granule volume recovery doubled from 29.6% (`nnU-Net`) to 61.3% (click-free hybrid v1.0). |
| 39 | Failure analysis | Section 3.6, Figure 4 | Missed dense granules (3/5) and volumetric under-segmentation (nnU-Net); branching OCS over-segmentation (nnInteractive). |
| 40 | Study limitations | Section 4.3 | Single donor, algorithmic (jittered) prompts, small $n=5$ for dense granules, single-fold `nnU-Net`, $5\times$ $Z$-anisotropy. |
| 41 | Implications for practice / generalizability | Section 4.1, Section 4.2 | Hybrid interactive-supervised workflow; non-diagnostic scope; comparison with Guay et al. ensembles and inter-annotator ceiling. |
| 42 | Code and data availability | Declarations | Public dataset DOI included; code repository at https://github.com/dhinostroza/platelet_em_3d. |
| 43 | Registration / protocol | N/A | Retrospective methodological study; not a prospective clinical trial. |
| 44 | Funding and conflicts of interest | Declarations | Funding, Competing Interests, Author Contributions, and AI-use disclosure included. |

