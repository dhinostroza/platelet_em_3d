# Promptable 3D Deep Learning for Volumetric Segmentation of Human Platelet Organelles in Serial Block-Face Scanning Electron Microscopy

**Authors:**  
Daniel Hinostroza$^{1,*}$, Fabricio González-Andrade$^{2}$

**Affiliations:**  
$^{1}$Artificial Intelligence Laboratory, Indoamerica Technological University, Machala and Sabanilla Street, Quito 170301, Ecuador.  
$^{2}$Dean's Office of Graduate Studies in Health Sciences, Faculty of Health and Wellbeing Sciences, Indoamerica Technological University, Machala and Sabanilla Street, Quito 170301, Ecuador.  
$^{*}$Corresponding author: nelson.hinostroza@hpas.gob.ec | ORCID: https://orcid.org/0000-0003-0962-0065

**Running Title:** 3D Promptable Deep Learning for Platelet SBF-SEM Ultrastructure

---

## Abstract

**Purpose:** Manual three-dimensional (3D) segmentation of platelet organelles in serial block-face scanning electron microscopy (SBF-SEM) is slow, and supervised models trained on small volumes generalize poorly to rare electron-dense structures. This retrospective methodological study compared a zero-shot promptable 3D foundation model (nnInteractive v1.0) against a supervised 3D baseline (nnU-Net v2.8.1) across six human platelet compartments.

**Materials and Methods:** On the public human platelet SBF-SEM dataset of Guay et al. (Subject 1; $10\text{ nm}$ $XY$, $50\text{ nm}$ $Z$), nnU-Net was trained on a $50 \times 800 \times 800$ subvolume (platelet-50) and tested on a spatially disjoint $24 \times 800 \times 800$ subvolume (platelet-24). nnInteractive was evaluated with simulated 3D points, 2D boxes, and boxes plus two clicks on the largest objects per class and across all 75 compact organelles in platelet-24 (paired Wilcoxon tests, 95% bootstrap CIs). A click-free whole-volume hybrid pipeline (nnU-Net seeds refined by nnInteractive at native and $5\times$ isotropic $Z$ resolution) and Monte Carlo prompt-jitter robustness were also tested.

**Results:** Across the full test volume, nnU-Net reached $92.0\%$ DSC for cytoplasm, $78.2\%$ for the open canalicular system (OCS), $61.4\%$ for $\alpha$-granules, $58.1\%$ for mitochondria, $52.3\%$ for dense cores, and $42.6\%$ for whole $\delta$-dense granules (recovering $29.6\%$ of their volume). Across all 75 compact organelles, nnInteractive (box plus two clicks) outperformed nnU-Net on mitochondria ($80.9\%$ vs. $45.0\%$, $p = 1.53 \times 10^{-5}$, $n = 18$), $\alpha$-granules ($76.8\%$ vs. $39.6\%$, $p = 1.03 \times 10^{-9}$, $n = 47$), whole dense granules ($85.2\%$ vs. $25.4\%$, 5/5 objects, $p = 0.0625$), and dense cores ($77.4\%$ vs. $29.6\%$, $n = 5$), while nnU-Net remained superior on the OCS ($78.2\%$ vs. $42.7\%$). With $\pm 15\%$ box and $\pm 3$ px click jitter, nnInteractive dropped by at most $3.4$ percentage points on mitochondria and dense granules. In the click-free whole-volume hybrid pipeline, nnInteractive raised whole-volume DSC to $65.3\%$ for dense granules (doubling volume recovery to $61.3\%$), $70.7\%$ for dense cores, and $63.3\%$ for mitochondria, but lowered $\alpha$-granule DSC to $49.6\%$.

**Conclusion:** Zero-shot promptable 3D segmentation outperforms single-volume supervised training on compact platelet organelles, while supervised training remains better for the branching OCS and cell envelope. A class-selective, click-free hybrid workflow substantially improves rare-organelle volume recovery. Because all data come from one donor, these results do not support diagnostic use.

**Keywords:** Blood platelets; Volume electron microscopy; Deep learning; 3D segmentation; Promptable foundation models; Ultrastructural morphometry

---

## 1. Introduction

Blood platelets are anucleate discoid fragments derived from bone-marrow megakaryocytes. Hemostatic function depends on four main intracellular compartments: $\alpha$-granules (von Willebrand factor, fibrinogen, P-selectin), $\delta$-dense granules (an electron-dense core of calcium, polyphosphate, serotonin, and ADP), mitochondria, and the open canalicular system (OCS), a surface-connected membrane network [1, 2]. Electron microscopy of these organelles is used in the workup of inherited platelet disorders such as $\delta$-storage pool deficiency, Hermansky–Pudlak syndrome, Chediak–Higashi syndrome, and gray platelet syndrome [2, 3]. Standard transmission electron microscopy samples thin 2D sections, while serial block-face scanning electron microscopy (SBF-SEM) images whole platelets in 3D [1, 4].

The main bottleneck in SBF-SEM is manual annotation. One stack of $250 \times 2000 \times 2000$ voxels contains $10^9$ voxels, and segmenting 30 platelets by hand required two annotators working for nine months in Guay et al. [4]. Supervised 3D models such as nnU-Net [5] can be trained on smaller labeled crops, but small, rare structures like $\delta$-dense granules remain hard to segment accurately when training data are limited.

Isensee et al. [6] introduced nnInteractive (v1.0), a promptable 3D foundation model pretrained on more than 120 public volumetric datasets (CT, MRI, PET, and 3D microscopy). From a single 2D point, bounding box, scribble, or lasso on one slice, it returns a 3D mask without fine-tuning. This study compared zero-shot nnInteractive v1.0 against a domain-trained nnU-Net v2.8.1 baseline across six platelet compartments, testing three questions: (1) whether a 2D box plus two corrective clicks in nnInteractive reaches at least $85\%$ DSC on compact organelles and beats nnU-Net on the same objects; (2) whether $5\times$ axial resampling to isotropic voxels and automatic prompts from nnU-Net improve or preserve accuracy; and (3) how much nnU-Net's errors on small dense granules distort measured granule volume.

---

## 2. Materials and Methods

### 2.1 Study Design, Dataset, and Partitions
This retrospective methodological benchmark follows the 2024 Checklist for Artificial Intelligence in Medical Imaging (CLAIM 2024) [7]; the completed checklist and detailed ablation tables are provided in the Supplementary Material. Expert manual annotations are referred to as the "reference standard."

All volumes came from the public human platelet SBF-SEM dataset of Guay et al. (NIBIB, NIH, with the University of Arkansas for Medical Sciences) [4]. Blood collection received Institutional Review Board approval with written informed donor consent, and NIBIB cleared the de-identified 16-bit grayscale TIFF stacks for public release [4]. All three subvolumes analyzed originate from Subject 1 (Zeiss Sigma 3View SBF-SEM; $10\text{ nm}$ lateral pixel size, $50\text{ nm}$ axial step, voxel volume $5000\text{ nm}^3 = 5 \times 10^{-6}\text{ }\mu\text{m}^3$), with no slices excluded. Reference labels (Amira manual segmentation iteratively reviewed by domain experts [4]) define seven mutually exclusive classes: 0, background; 1, cell cytoplasm; 2, mitochondria; 3, $\alpha$-granules; 4, OCS; 5, dense granule vesicle; and 6, dense granule core. Whole $\delta$-dense granules are the union of classes 5 and 6.

Using 0-indexed coordinates in Subject 1 [4], the training partition (platelet-50.tif; $50 \times 800 \times 800$ voxels, $2.5 \times 8.0 \times 8.0\text{ }\mu\text{m}$; $z$ 81–130, $y$ 1073–1872, $x$ 620–1419) was used solely to train nnU-Net. The spatially disjoint internal test partition (platelet-24.tif; $24 \times 800 \times 800$ voxels, $1.2 \times 8.0 \times 8.0\text{ }\mu\text{m}$; $z$ 100–123, $y$ 200–999, $x$ 620–1419) does not overlap platelet-50 along $y$, though both share the same donor and imaging session. The full unlabeled acquisition (platelet-full.tif; $250 \times 2000 \times 2000$ voxels, $2.52\text{ GB}$) was inspected qualitatively across three $50 \times 450 \times 450$-voxel crops streamed with tifffile.

### 2.2 Models, Prompting Protocols, and Hybrid Pipeline
nnInteractive v1.0 is a residual-encoder 3D U-Net accepting normalized float32 volumes `(1, Z, Y, X)` plus previous-prediction and interaction channels with `do_autozoom=True` [6]. The official pretrained checkpoint (`MIC-DKFZ/nnInteractive` v1.0, Hugging Face) was run zero-shot without fine-tuning. Prompts were simulated from the reference standard: a 1-click prompt at the interior point farthest from the boundary, a 2D bounding box on the axial slice of maximum cross-sectional area, and two corrective clicks at the centers of the largest remaining false-negative or false-positive regions. On the single largest object per class in platelet-24, four protocol extensions were also tested: $5\times$ linear $Z$-upsampling to isotropic $10\text{ nm}$ voxels, click-free nnU-Net seeding, orthogonal dual boxes ($XY$ and $XZ$) plus a 3D centerline scribble, and biological topology rules (3D hole filling, dense-core-in-vesicle containment, and organelle-in-cell containment; Supplementary Table S2).

The supervised baseline, nnU-Net v2.8.1 (`3d_fullres`, fold 0, `patch_size` $32 \times 256 \times 256$, voxel-grid spacing `[1, 1, 1]`), was trained on platelet-50 for 51 epochs on Apple Silicon (Metal Performance Shaders, MPS). Because platelet-50 is a single volume, nnU-Net's internal validation split evaluated patches from that same volume; the checkpoint with the highest in-sample exponential-moving-average (EMA) pseudo-Dice (epoch 45) was retained, leaving platelet-24 as the sole disjoint test volume. Inference used mirroring test-time augmentation (TTA); small-component size filters (150 voxels cell, 25 mitochondria, 15 $\alpha$-granules and OCS, 8 dense granules, 4 cores) altered test DSC by at most $0.5$ percentage points. All scripts ran in Python 3.11 with PyTorch (`PYTORCH_ENABLE_MPS_FALLBACK=1`), nninteractive, tifffile, scikit-image, and scipy.

To test click-free automation across an entire volume without reference labels, every 3D connected component predicted by nnU-Net above class size thresholds (8 voxels dense granules, 4 cores, 25 mitochondria, 15 $\alpha$-granules) generated a 2D box and interior point for nnInteractive v1.0. Refined masks were restricted to components overlapping their seed, hole-filled, constrained to the nnU-Net cell envelope, and unioned into a full-volume prediction at native and $5\times$ isotropic $Z$ resolution. Prompt-placement robustness was evaluated over five Monte Carlo trials per object on the three largest compact organelles per class, perturbing bounding-box edges by $\pm 10\%$ and $\pm 15\%$ (minimum $\pm 2$ px), shifting $Z$ by $\pm 1$ slice (when spanning $\ge 3$ slices), and jittering corrective clicks by $\pm 3$ px ($30\text{ nm}$) in $XY$.

### 2.3 Evaluation Metrics and Statistical Analysis
Overlap was quantified with 3D Sørensen–Dice ($\text{DSC} = \frac{2|P \cap G|}{|P| + |G|}$) and IoU ($\frac{|P \cap G|}{|P \cup G|}$). Whole-volume DSC and volume recovery (predicted divided by reference voxels) were compared directly between nnU-Net and the click-free hybrid across platelet-24. Per-object benchmarking evaluated the top objects per class (using 3D distance-watershed splitting for touching cells and $\alpha$-granules; Supplementary Tables S1 and S3) and then expanded to all unsplit 3D connected-component compact organelles in platelet-24 without closing ($n = 5$ whole dense granules, $n = 5$ dense cores, $n = 18$ mitochondria, $n = 47$ $\alpha$-granules; $N = 75$ objects total), each paired against the best-overlapping 3D nnU-Net component. Because missed detections ($0\%$ DSC) skewed nnU-Net distributions, both mean (10,000-resample bootstrap 95% CI) and median (IQR) are reported alongside two-sided paired Wilcoxon signed-rank tests (`scipy.stats.wilcoxon`) against a Bonferroni-adjusted threshold ($\alpha = 0.05 / 4 = 0.0125$). Morphometry comprised volume ($V = N_{\text{vox}} \times 5 \times 10^{-6}\text{ }\mu\text{m}^3$), Marching Cubes surface area ($A$), and sphericity ($\Psi = \frac{\pi^{1/3}(6V)^{2/3}}{A}$).

---

## 3. Results

### 3.1 Dataset Partitions and Reference Ultrastructure
Table 1 summarizes the labeled cell volumes, organelle volume fractions, and reference object counts across platelet-24 ($42.1\text{ }\mu\text{m}^3$, $8{,}414{,}680$ cell voxels) and platelet-50 ($102.3\text{ }\mu\text{m}^3$, $20{,}458{,}200$ cell voxels). Dense granules occupied only $0.30\text{–}0.44\%$ of cell volume (dense cores $0.06\text{–}0.07\%$).

**Table 1: Reference-standard organelle volume fractions (% of labeled cell volume) and 3D object counts**

| Compartment | platelet-24 vol. fraction | platelet-24 objects | platelet-50 vol. fraction | platelet-50 objects |
| :--- | :---: | :---: | :---: | :---: |
| $\alpha$-granules (class 3) | 5.37 % | 47 | 7.27 % | 132 |
| Whole dense granules (5 $\cup$ 6) | 0.30 % | 4 | 0.44 % | 23 |
| Dense cores (class 6) | 0.06 % | 4 | 0.07 % | 16 |
| Mitochondria (class 2) | 2.53 % | 15 | 0.96 % | 21 |
| OCS (class 4) | 4.40 % | — | 4.87 % | — |
| Cytoplasm (class 1) | 87.41 % | — | 86.46 % | — |

Object counts in Table 1 use 3D connectivity after morphological closing for mitochondria ($\ge 350$ voxels) and whole dense granules ($\ge 15$ voxels), and without closing for $\alpha$-granules ($\ge 45$ voxels) and cores ($\ge 4$ voxels); without closing, platelet-24 contains 5 dense granules, 5 cores, and 18 mitochondria (Table 3). Counts include platelets truncated by volume edges.

### 3.2 Whole-Volume Performance and Click-Free Hybrid Pipeline
During training on platelet-50, nnU-Net reached an in-sample training-volume EMA pseudo-Dice of $87.39\%$ at epoch 45 ($96.8\%$ cytoplasm, $90.5\%$ mitochondria, $90.8\%$ $\alpha$-granules, $87.8\%$ OCS, $82.7\%$ dense granules, $89.0\%$ dense cores). On the disjoint test volume (platelet-24; Table 2), whole-volume DSC remained high for cytoplasm ($92.0\%$) and OCS ($78.2\%$), moderate for $\alpha$-granules ($61.4\%$) and mitochondria ($58.1\%$), and low for whole dense granules ($42.6\%$) and dense cores ($52.3\%$), showing a strong generalization gap from single-volume training rather than simple underfitting.

Refining nnU-Net's candidate seeds automatically with zero-click nnInteractive (Table 2, Figure 4A) raised whole-volume dense-granule DSC from $42.6\%$ to $65.3\%$ (+22.7 pp) at native resolution, more than doubling volume recovery from $29.6\%$ ($7{,}406 / 25{,}009$ voxels) to $61.3\%$ ($15{,}339$ voxels) in $19.5\text{ s}$. Using $5\times$ isotropic $Z$ resampling, dense-core DSC rose from $52.3\%$ to $70.7\%$ (+18.4 pp, $72.1\%$ volume recovery in $6.3\text{ s}$) and mitochondrial DSC rose from $58.1\%$ to $63.3\%$ (+5.2 pp, $106.9\%$ volume ratio in $44.0\text{ s}$). On $\alpha$-granules, refining nnU-Net's 70 noisy/merged seeds lowered whole-volume DSC from $61.4\%$ to $49.0\text{–}49.6\%$ ($154.2\%$ of reference volume).

**Table 2: Whole-volume DSC and volume recovery on platelet-24.tif: nnU-Net v2.8.1 vs. click-free hybrid (zero reference labels)**

| Class (nnU-Net seeds) | nnU-Net DSC (Vol %) | Hybrid native DSC (Vol %) | Hybrid $5\times$ iso $Z$ DSC (Vol %) | Best gain |
| :--- | :---: | :---: | :---: | :---: |
| 1 Cell / cytoplasm | **92.0 %** | — | — | — |
| 4 OCS | **78.2 %** | — | — | — |
| 5 $\cup$ 6 Whole dense granules (6) | 42.6 % (29.6 %) | **65.3 % (61.3 %)** | 64.2 % (51.8 %) | +22.7 pp |
| 6 Dense granule cores (3) | 52.3 % (41.0 %) | 69.4 % (81.4 %) | **70.7 % (72.1 %)** | +18.4 pp |
| 2 Mitochondria (20) | 58.1 % (83.7 %) | 59.5 % (117.7 %) | **63.3 % (106.9 %)** | +5.2 pp |
| 3 $\alpha$-granules (70) | **61.4 % (108.8 %)** | 49.0 % (154.2 %) | 49.6 % (154.2 %) | −11.9 pp |

![Figure 1: 2D axial SBF-SEM slice overlay comparison on platelet-24.tif](figures/Figure1_2D_Overlay_Clean.png)

**Figure 1:** Axial SBF-SEM slice overlay on `platelet-24.tif` (Class 2: mitochondrion, $Z$-slice 10; scale bar = $500\text{ nm}$). **(A)** Original grayscale slice with cyan 2D bounding box and red point prompt. **(B)** Expert reference standard. **(C–E)** nnInteractive v1.0 predictions (lime-green reference contour) for 1 click (3D DSC $50.4\%$), 2D box ($83.7\%$), and 2D box plus two corrective clicks ($86.7\%$).

### 3.3 Per-Object Accuracy, Paired Statistics ($N = 75$), and Prompt Robustness
On the three largest objects per class in platelet-24 (Supplementary Table S1, Supplementary Figure S1), nnInteractive (2D box plus two clicks) reached mean DSCs of $79.9\%$ (mitochondria), $85.1\%$ ($\alpha$-granules), $88.8\%$ (whole dense granules), and $84.5\%$ (dense cores) in $1.38\text{–}2.25\text{ s}$ per box on Apple Silicon, but only $42.7\%$ on the OCS. Figure 2 shows the side-by-side 3D multi-organelle reconstruction of the central platelet subvolume. Zero-shot testing on platelet-50 confirmed similar compact-organelle accuracy ($90.9\%$ mitochondria and $\alpha$-granules, $74.0\%$ dense granules, $83.9\%$ cores; Supplementary Table S3).

![Figure 2: 3D volumetric multi-organelle reconstruction of platelet-24.tif](figures/Figure2_3D_Reconstruction_Clean.png)

**Figure 2:** Side-by-side physical-scale 3D surface-mesh reconstructions of the central subvolume of `platelet-24.tif` ($Y$: 250–600, $X$: 200–550; micrometer axes). **(A)** Expert reference standard. **(B)** Combined hybrid model (nnU-Net cytoplasm, OCS, and $\alpha$-granules with click-free nnInteractive refinements for mitochondria, whole dense granules, and dense cores).

Expanding paired evaluation to every unsplit compact organelle in platelet-24 ($N = 75$ objects; Table 3, Figure 4B) confirmed that nnInteractive (box plus two clicks) outperformed nnU-Net across all four classes. Differences remained highly significant after Bonferroni correction ($\alpha = 0.0125$) for mitochondria (median $85.3\%$ vs. $54.9\%$, Wilcoxon $p = 1.53 \times 10^{-5}$, $n = 18$) and $\alpha$-granules (median $78.6\%$ vs. $36.3\%$, $p = 1.03 \times 10^{-9}$, $n = 47$). On whole dense granules ($n = 5$), nnInteractive beat nnU-Net on all five objects (median $87.2\%$ vs. $0.0\%$; nnU-Net missed three of five completely), reaching the minimum possible two-sided Wilcoxon $p$-value at $n = 5$ ($p = 0.0625$).

**Table 3: Paired per-object DSC across all unsplit compact organelles in platelet-24.tif ($N = 75$ objects)**

| Class | $n$ | nnU-Net mean (95% CI) | nnU-Net median (IQR) | nnInteractive mean (95% CI) | nnInteractive median (IQR) | Wilcoxon $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Whole dense granules | 5 | 25.4 % (0.0–56.0 %) | 0.0 % (0.0–50.5 %) | **85.2 % (81.3–89.1 %)** | **87.2 % (80.6–88.4 %)** | 0.0625 |
| Dense granule cores | 5 | 29.6 % (0.0–64.6 %) | 0.0 % (0.0–60.8 %) | **77.4 % (68.9–85.5 %)** | **79.6 % (71.2–86.4 %)** | 0.125 |
| Mitochondria | 18 | 45.0 % (29.0–60.8 %) | 54.9 % (1.2–69.9 %) | **80.9 % (71.6–87.0 %)** | **85.3 % (79.8–89.9 %)** | $1.53 \times 10^{-5}$ |
| $\alpha$-granules | 47 | 39.6 % (29.3–50.1 %) | 36.3 % (0.0–77.7 %) | **76.8 % (73.2–80.1 %)** | **78.6 % (72.3–84.7 %)** | $1.03 \times 10^{-9}$ |

Under Monte Carlo prompt jitter ($\pm 10\%$ and $\pm 15\%$ box margins, $\pm 1$ $Z$-slice, $\pm 3$ px click jitter; Figure 4C, Supplementary Table S4), nnInteractive dropped by only $1.4\text{–}1.8$ pp on mitochondria (clean $83.7\% \to 81.9\%$) and $2.4\text{–}3.4$ pp on whole dense granules ($88.8\% \to 85.4\%$). Tiny dense cores showed larger sensitivity ($84.5\% \to 76.9\%$, $-7.7$ pp) because $30\text{ nm}$ jitter is large relative to core diameter. Single-object enhancements (Supplementary Table S2) showed that $5\times$ isotropic $Z$-resampling raised mitochondrial DSC to $91.9\%$ and dense-granule DSC to $91.9\text{–}92.0\%$, while post-hoc topology rules produced no further change.

### 3.4 Failure Analysis and Volume Bias
Two opposite failure modes explain the gap between models (Figure 3). On platelet-24 (without closing), nnU-Net predicted 6 dense-granule components vs. 5 in the reference, yet overlapped only 2 of the 5 true granules (missing 3 completely while creating false positives elsewhere) and severely under-segmented the largest detected granule ($50.5\%$ DSC, $0.0193$ vs. $0.0553\text{ }\mu\text{m}^3$; Figure 3A–C), recovering only $29.6\%$ of total dense-granule volume. Conversely, nnInteractive failed on the branching OCS ($42.7\%$ per-object DSC vs. $78.2\%$ whole-volume for nnU-Net; $43.4\%$ vs. $83.4\%$ on the largest OCS component, Figure 3D–F): a local 2D box captures one branch but misses distant canaliculi or spills into nearby cytoplasm ($0.4374$ vs. $0.2759\text{ }\mu\text{m}^3$). In platelet-50, where the two largest OCS objects were more compact, nnInteractive reached $87.4\%$.

![Figure 3: Physical-scale 3D surface-mesh error comparison on dense granule and OCS](figures/Figure5_3D_Comparison_Clean.png)

**Figure 3:** Physical-scale 3D surface-mesh comparison (micrometer axes; green: TP, red: FP, blue: FN) of the two opposite failure modes on `platelet-24.tif`. **(A–C)** Largest whole $\delta$-dense granule (Class 5): nnU-Net v2.8.1 ($50.5\%$ DSC) under-segments volume ($0.0193$ vs. $0.0553\text{ }\mu\text{m}^3$), whereas nnInteractive v1.0 ($91.9\%$ DSC) recovers $0.0492\text{ }\mu\text{m}^3$. **(D–F)** Largest OCS component (Class 4): nnU-Net ($83.4\%$ DSC) preserves branching volume ($0.2561$ vs. $0.2759\text{ }\mu\text{m}^3$), whereas nnInteractive ($43.4\%$ DSC) over-segments surrounding cytoplasm ($0.4374\text{ }\mu\text{m}^3$).

![Figure 4: Whole-volume click-free hybrid, all-object paired statistics, and prompt-jitter robustness](figures/Figure6_Hybrid_Stats_Jitter.png)

**Figure 4:** Extended validation summary on `platelet-24.tif`. **(A)** Whole-volume 3D DSC for nnU-Net alone vs. the click-free hybrid (native and $5\times$ isotropic $Z$, Table 2). **(B)** Paired per-object DSC across all $N = 75$ compact organelles with Wilcoxon $p$-values (`***` $p < 0.001$, Bonferroni $\alpha = 0.0125$; Table 3). **(C)** Monte Carlo prompt-jitter robustness across five trials per object (Supplementary Table S4).

---

## 4. Discussion

### 4.1 Principal Findings and Practical Implications
With a 2D bounding box and two clicks, zero-shot nnInteractive v1.0 segmented compact platelet organelles in $1.4\text{–}2.3\text{ s}$ per box on Apple Silicon without EM fine-tuning, outperforming single-fold nnU-Net v2.8.1 across all 75 compact organelles in platelet-24 (mitochondria $p = 1.53 \times 10^{-5}$, $\alpha$-granules $p = 1.03 \times 10^{-9}$, whole dense granules winning 5/5 objects). Against the pre-specified $85\%$ DSC target, nnInteractive met the threshold across all whole dense granules ($85.2\%$ mean, $87.2\%$ median) and on the largest watershed-separated $\alpha$-granules ($85.1\%$), scoring $76.8\text{–}80.9\%$ when smaller edge-cut organelles were included. Whereas Guay et al. [4] required task-specific 2D–3D ensembles trained on platelet-50 for this same evaluation volume, a general-purpose promptable 3D model achieved strong compact-organelle overlap zero-shot. nnU-Net remained superior for the branching OCS ($78.2\%$ whole-volume) and whole cell ($92.0\%$).

Dense-granule count and volume matter directly in the ultrastructural evaluation of inherited platelet storage pool disorders [2, 3]. These results show that an automatic network can report a plausible aggregate granule count (6 predicted vs. 5 reference) while missing three of five true granules and underestimating total dense-granule volume by about $70\%$. Running the click-free hybrid across the full test volume demonstrated a practical compromise: retaining the supervised 3D network for the cell envelope, OCS, and dense $\alpha$-granule populations (where noisy supervised seeds degraded hybrid DSC), while invoking click-free or human-checked nnInteractive refinement for rare dense granules (+22.7 pp, doubling volume recovery to $61.3\%$), dense cores (+18.4 pp), and mitochondria (+5.2 pp). Under $\pm 15\%$ box and $\pm 3$ px click jitter, compact organelle accuracy dropped by less than $3.5$ percentage points. Because no patient cohorts were analyzed, these findings do not support diagnostic use.

### 4.2 Limitations and Future Directions
This benchmark has clear scope limits. All three volumes come from one donor and one SBF-SEM session (Subject 1 of Guay et al.), so training and test crops share sample preparation and contrast despite spatial disjointness. Although Monte Carlo jitter tested sensitivity to coordinate noise, prompts were generated algorithmically rather than by human microscopists. Only five dense granules and five dense cores were present in platelet-24, limiting statistical power for those classes, and single-object enhancement ablations used $n = 1$ per class. nnU-Net was trained as a single fold for 51 epochs on one small volume using `[1, 1, 1]` grid spacing; its epoch-45 in-sample pseudo-Dice had already reached $82.7\text{–}96.8\%$ across all six classes (pointing to data scarcity rather than simple underfitting), though multi-donor data, explicit $5:1$ anisotropic spacing, or a five-fold residual-encoder ensemble would likely improve supervised generalization. Finally, $5\times$ axial anisotropy ($50\text{ nm}$ $Z$ vs. $10\text{ nm}$ $XY$) restricts axial precision compared with isotropic FIB-SEM.

Two recent developments are relevant as next steps while keeping native 16-bit TIFF stacks for SBF-SEM. Training-free, text-prompted 3D pipelines such as RadContour [8] use frozen multimodal large language models to trace keyframe outlines assembled into 3D masks, though their accuracy on nanoscale EM organelles or branching OCS remains untested outside radiology (CT, MRI, PET). Separately, if promptable 3D workflows are later extended from TIFF microscopy stacks to clinical DICOM volumes or DICOM whole-slide imaging, fast Rust-based toolkits with Python bindings such as dcmnorm [9] can provide lightweight parsing, normalization, and volumetric export without altering native EM storage.

---

## Declarations

**Ethics Approval and Consent to Participate:** Secondary methodological analysis of publicly available, de-identified human platelet SBF-SEM images originally collected under IRB approval at the University of Arkansas for Medical Sciences with written donor informed consent [4]. No new human subjects were recruited.

**Data Availability:** The human platelet SBF-SEM dataset (Subject 1: platelet-50, platelet-24, platelet-full) is publicly available from Guay et al. (NIBIB, NIH) [4] (DOI: 10.1038/s41598-021-81590-0).

**Code Availability:** Analysis scripts, prompt-simulation code, and configuration files are publicly available at https://github.com/dhinostroza/platelet_em_3d.

**Author Contributions:** D.H. conceived the study, implemented the segmentation and evaluation pipeline, analyzed the data, and drafted the manuscript. F.G.-A. supervised the clinical hematology framing, interpreted the ultrastructural findings, and critically revised the manuscript. Both authors approved the final version.

**Funding:** This research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors.

**Competing Interests:** The authors declare no competing financial or non-financial interests.

**Use of Artificial Intelligence Tools:** During manuscript preparation, AI-assisted coding and language-editing tools were used to support script development, formatting, and English copy-editing. All experimental analyses, quantitative results, and scientific interpretations were verified by the authors, who take full responsibility for the publication.

---

## 5. References

1. Pokrovskaya ID, Yadav S, Rao A, McBride E, Kamykowski JA, Zhang G, et al. 3D ultrastructural analysis of $\alpha$-granule, dense granule, mitochondria, and canalicular system arrangement in resting human platelets. *Res Pract Thromb Haemost*. 2020;4(1):72–85. doi:10.1002/rth2.12260.
2. Nurden AT, Nurden P. Congenital platelet disorders and understanding of platelet function. *Br J Haematol*. 2014;165(2):165–178. doi:10.1111/bjh.12662.
3. White JG. Electron microscopy methods for studying platelet structure and function. *Methods Mol Biol*. 2004;272:47–63. doi:10.1385/1-59259-782-3:047.
4. Guay MD, Emam ZAS, Anderson AB, Aronova MA, Pokrovskaya ID, Storrie B, Leapman RD. Dense cellular segmentation for EM using 2D–3D neural network ensembles. *Sci Rep*. 2021;11:2561. doi:10.1038/s41598-021-81590-0.
5. Isensee F, Jaeger PF, Kohl SAA, Petersen J, Maier-Hein KH. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. *Nat Methods*. 2021;18(2):203–211. doi:10.1038/s41592-020-01008-z.
6. Isensee F, Rokuss M, Krämer L, Dinkelacker S, Ravindran A, Stritzke F, et al. nnInteractive: Redefining 3D Promptable Segmentation. *arXiv*. 2025;2503.08373. doi:10.48550/arXiv.2503.08373.
7. Tejani AS, Klontzas ME, Gatti AA, Mongan JT, Moy L, Park SH, Kahn CE Jr, for the CLAIM 2024 Update Panel. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update. *Radiol Artif Intell*. 2024;6(4):e240300. doi:10.1148/ryai.240300.
8. Hamdi A, Hinojosa C. RadContour: Can Frozen Multimodal LLMs Segment 3D Medical Images? *arXiv*. 2026;2611.36109. https://arxiv.org/abs/2611.36109.
9. Klotzer J, Pambrun JF. dcmnorm: A CLI and SDK to normalize and generally work with DICOM, built in Rust (v0.26.0). GitHub. 2026. https://github.com/pohcee/dcmnorm.
