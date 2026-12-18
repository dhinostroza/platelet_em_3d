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

**Purpose:** Manual three-dimensional (3D) segmentation of platelet organelles in serial block-face scanning electron microscopy (SBF-SEM) is slow, and supervised networks trained on small volumes do not generalize well to rare electron-dense structures. This retrospective methodological study evaluated a promptable 3D foundation model (nnInteractive v1.0, with checkpoint sensitivity verified on v2.1) both as a click-free refinement stage for a supervised 3D baseline (nnU-Net v2.8.1) and as an interactive annotation upper bound across six human platelet compartments.

**Materials and Methods:** On the public human platelet SBF-SEM dataset of Guay et al. (Subject 1; $10\text{ nm}$ $XY$, $50\text{ nm}$ $Z$), nnU-Net was trained on a $50 \times 800 \times 800$ subvolume (platelet-50) and tested on a spatially disjoint $24 \times 800 \times 800$ subvolume (platelet-24). The primary automated comparison evaluated a click-free whole-volume hybrid pipeline (nnU-Net seeds refined by nnInteractive v1.0 at native and $5\times$ isotropic $Z$ resolution) against nnU-Net alone and Guay et al.'s published ensemble benchmarks ($\text{MIoU}^{(\text{org})}$). To quantify an interactive annotation upper bound, nnInteractive was also prompted with simulated 3D points, 2D bounding boxes, and boxes plus 2–10 corrective clicks across all 75 compact organelles in platelet-24 (paired Wilcoxon tests for $n \ge 18$; descriptive summaries for $n = 5$), alongside 20-trial Monte Carlo prompt-jitter robustness, object-level detection F1, boundary HD95/NSD, and 3D morphometry.

**Results:** Across the full test volume, single-fold nnU-Net reached $92.0\%$ DSC for cytoplasm, $78.2\%$ for the open canalicular system (OCS), $61.4\%$ for $\alpha$-granules, $58.1\%$ for mitochondria, $52.3\%$ for dense cores, and $42.6\%$ for whole $\delta$-dense granules (whole-volume recovery $29.6\%$; $\text{MIoU}^{(\text{org})} = 0.415$). In the click-free whole-volume hybrid pipeline, nnInteractive v1.0 raised whole-volume DSC to $65.3\%$ for dense granules (more than doubling volume recovery to $61.3\%$; detection F1@0.50 from $0.182$ to $0.364$), $70.7\%$ for dense cores (F1@0.50 from $0.250$ to $0.500$), and $63.3\%$ for mitochondria (F1@0.50 from $0.263$ to $0.444$), raising $\text{MIoU}^{(\text{org})}$ from $0.415$ to $0.505$ ($0.515$ with v2.1; versus Guay et al.'s $0.595$ Top-4 ensemble and $0.571$ human inter-annotator agreement), while lowering $\alpha$-granule DSC to $49.6\%$. As an interactive upper bound with oracle localization and two error-guided clicks across all 75 compact organelles, nnInteractive v1.0 achieved $80.9\%$ DSC on mitochondria (vs. $45.0\%$ nnU-Net, $p = 1.53 \times 10^{-5}$, $n = 18$), $76.8\%$ on $\alpha$-granules (vs. $39.6\%$, $p = 1.03 \times 10^{-9}$, $n = 47$), $85.2\%$ on whole dense granules (5/5 objects improved vs. $25.4\%$, $n = 5$), and $77.4\%$ on dense cores (4/5 objects improved vs. $29.6\%$, $n = 5$), while nnU-Net remained superior on the branching OCS ($78.2\%$ vs. $42.7\%$). Over 20 Monte Carlo jitter trials ($\pm 15\%$ box, $\pm 1$ $Z$-slice, $\pm 3$ px clicks), mean DSC dropped by $1.2$ percentage points on mitochondria, $3.4$ pp on whole dense granules, $1.8$ pp on $\alpha$-granule clusters, and $7.7$ pp on tiny dense cores.

**Conclusion:** In a fair click-free automated pipeline, class-selective nnInteractive refinement substantially improves rare dense-granule and mitochondrial volume recovery over single-fold nnU-Net, whereas supervised networks remain stronger for the branching OCS, cytoplasm, and densely packed $\alpha$-granules. With oracle localization and two clicks, interactive 3D prompting provides a high-accuracy annotation upper bound for compact organelles across both v1.0 and v2.1 checkpoints. Because all volumes come from one donor, these results do not support clinical diagnostic use.

**Keywords:** Blood platelets; Volume electron microscopy; Deep learning; 3D segmentation; Promptable foundation models; Ultrastructural morphometry

---

## Highlights

- **Click-Free Rare-Organelle Recovery:** Refining single-fold nnU-Net seeds with zero-shot nnInteractive v1.0 (zero reference labels) raised whole-volume $\delta$-dense granule DSC from $42.6\%$ to $65.3\%$ (+22.7 pp), more than doubling volume recovery ($29.6\% \to 61.3\%$) and raising five-organelle $\text{MIoU}^{(\text{org})}$ from $0.415$ to $0.505$ ($0.515$ with v2.1).
- **Complementary Model Strengths:** Supervised 3D segmentation (nnU-Net v2.8.1) remained clearly superior for the branching open canalicular system ($78.2\%$ whole-volume DSC; $\text{HD95} = 102.5\text{ nm}$) and dense $\alpha$-granule populations ($61.4\%$), whereas promptable 3D segmentation excelled on compact organelles.
- **Interactive Annotation Upper Bound:** With a 2D bounding box and two error-guided clicks across all 75 compact organelles in `platelet-24.tif`, nnInteractive v1.0 achieved $85.2\%$ DSC on whole dense granules (5/5 improved), $80.9\%$ on mitochondria ($p = 1.53 \times 10^{-5}$), $77.4\%$ on dense cores (4/5 improved), and $76.8\%$ on $\alpha$-granules ($p = 1.03 \times 10^{-9}$) in $1.4\text{–}2.3\text{ s}$ per box on Apple M2 Max.
- **Prompt-Jitter and Checkpoint Robustness:** Across 20 Monte Carlo trials ($\pm 15\%$ box and $\pm 3$ px click jitter), mean DSC dropped by only $1.2$ pp on mitochondria and $3.4$ pp on whole dense granules (versus $7.7$ pp on tiny dense cores), and all qualitative conclusions held across both `nnInteractive v1.0` and `v2.1` checkpoints.
- **Volume Bias and Non-Diagnostic Scope:** Automated organelle counts can appear plausible (6 predicted vs. 5 reference dense granules) while missing $3/5$ true granules and underestimating total dense-granule volume by $70.4\%$; because all subvolumes derive from one donor, these methodological findings do not support clinical diagnostic use.

---

## 1. Introduction

Blood platelets are anucleate discoid fragments shed by bone-marrow megakaryocytes. Normal hemostasis depends on four main intracellular compartments: $\alpha$-granules (storing von Willebrand factor, fibrinogen, and P-selectin), $\delta$-dense granules (containing an electron-dense core of calcium, polyphosphate, serotonin, and ADP), mitochondria, and the open canalicular system (OCS), a surface-connected network of membrane invaginations [1, 2]. Ultrastructural electron microscopy of platelet granules plays an established role in the diagnostic workup of inherited platelet function disorders, including $\delta$-storage pool deficiency, Hermansky–Pudlak syndrome, Chediak–Higashi syndrome, and gray platelet syndrome [3–5]. Conventional transmission electron microscopy samples thin planar sections, leaving 3D organelle counts and volumes vulnerable to sectioning bias. Volume electron microscopy (vEM), and serial block-face scanning electron microscopy (SBF-SEM) in particular, resolves intact platelets across three dimensions [1, 6, 7].

Manual annotation remains the primary bottleneck in vEM. A single SBF-SEM acquisition of $250 \times 2000 \times 2000$ voxels contains $10^9$ voxels, and manual 3D segmentation of 30 human platelets required two annotators working for nine months in Guay et al. [8]. Deep convolutional networks have made automated organelle segmentation feasible across whole-cell vEM datasets [8–10]. Self-configuring frameworks such as nnU-Net [11, 12] can be trained on smaller labeled crops, yet rare, small, electron-dense structures such as $\delta$-dense granules remain difficult to delineate accurately when annotated training data are scarce.

Promptable vision foundation models have changed interactive image segmentation. Following the 2D Segment Anything Model (SAM) [13], domain-adapted variants emerged for clinical imaging (MedSAM) [14] and microscopy ($\mu$SAM) [15], though slice-by-slice 2D prompting still struggles with 3D consistency across anisotropic stacks. More recently, Isensee et al. [16] introduced nnInteractive (v1.0), a native 3D promptable foundation model pretrained across more than 120 public volumetric datasets spanning CT, MRI, PET, and 3D microscopy. From a single 2D point, bounding box, scribble, or lasso drawn on one slice, it outputs a full 3D mask without fine-tuning. This study evaluated nnInteractive v1.0 (with checkpoint sensitivity verified on v2.1) alongside a single-fold nnU-Net v2.8.1 baseline and published Guay et al. [8] ensembles across six human platelet compartments, addressing three questions: (1) whether a click-free hybrid pipeline seeded automatically by nnU-Net improves whole-volume overlap and rare-organelle volume recovery without reference labels; (2) what interactive annotation upper bound a 2D bounding box plus 2–10 corrective clicks achieves relative to an exploratory $85\%$ DSC benchmark target and $5\times$ axial resampling; and (3) how strongly supervised segmentation errors on small dense granules bias measured organelle volume.

---

## 2. Materials and Methods

### 2.1 Study Design and Reporting Standards
This retrospective methodological benchmark is reported in accordance with the 2024 update of the Checklist for Artificial Intelligence in Medical Imaging (CLAIM 2024) [17]; the completed item-by-item checklist is supplied as Supporting Information (CLAIM 2024 Checklist). Expert manual annotations are referred to as the "reference standard," and three partitions of the acquisition are distinguished: the training subvolume (platelet-50), the spatially disjoint internal test subvolume (platelet-24), and the unlabeled remainder of the stack (platelet-full).

### 2.2 Dataset, Acquisition, and Reference Standard
All volumes were obtained from the public human platelet SBF-SEM dataset released by Guay et al. (Laboratory of Cellular Imaging and Macromolecular Biophysics, NIBIB, NIH, in collaboration with the University of Arkansas for Medical Sciences) [8]. Blood collection protocols received Institutional Review Board approval at the University of Arkansas for Medical Sciences with written informed consent from donors [8]. NIBIB reviewed the dataset, removed all personally identifiable or protected health information, and cleared it for public release. All three subvolumes analyzed here originate from one donor (Subject 1), and no slices were excluded.

Images were acquired on a Zeiss Sigma 3View SBF-SEM system as 16-bit grayscale TIFF stacks with $10\text{ nm}$ lateral pixel spacing ($XY$) and a $50\text{ nm}$ axial cutting step ($Z$), giving a voxel volume of $5000\text{ nm}^3$ ($5 \times 10^{-6}\text{ }\mu\text{m}^3$); full sample preparation details are described by Guay et al. [8]. Voxel-level reference labels (platelet-50-labels.tif and platelet-24-labels.tif) were created via tool-assisted manual segmentation in Amira by laboratory staff and iteratively reviewed and corrected by domain experts [8]. Labels define seven mutually exclusive classes: 0, background; 1, cell cytoplasm; 2, mitochondria; 3, $\alpha$-granules; 4, OCS; 5, dense granule vesicle; and 6, dense granule core. Whole $\delta$-dense granules were defined as the union of classes 5 and 6.

### 2.3 Data Partitions
Using 0-indexed coordinates in the Subject 1 volume [8], the training partition (platelet-50.tif) spans $50 \times 800 \times 800$ voxels ($2.5 \times 8.0 \times 8.0\text{ }\mu\text{m}$; $z$ 81–130, $y$ 1073–1872, $x$ 620–1419) and was used exclusively to train nnU-Net. The internal test partition (platelet-24.tif, the evaluation volume of Guay et al.) spans $24 \times 800 \times 800$ voxels ($1.2 \times 8.0 \times 8.0\text{ }\mu\text{m}$; $z$ 100–123, $y$ 200–999, $x$ 620–1419). Because platelet-24 and platelet-50 do not overlap in voxel coordinates along $y$, they are spatially disjoint crops, although both come from the same donor and imaging session. Crucially, the two crops share $x$ ($620\text{–}1419$), overlap in $z$ ($100\text{–}123$ lies inside $81\text{–}130$), and are separated along $y$ by only $74$ pixels ($0.74\text{ }\mu\text{m}$), which is smaller than a typical human platelet diameter ($2\text{–}3\text{ }\mu\text{m}$). Across the shared $z$ slices, $53.3\%$ of platelet-24's facing border ($y = 999$) and $69.3\%$ of platelet-50's facing border ($y = 1073$) are occupied by labeled cell voxels, with $36.6\%$ of $(z, x)$ columns occupied on both borders; individual platelets therefore very likely span both subvolumes, so platelet-24 and platelet-50 represent spatially disjoint voxel crops rather than independent cells. The full unlabeled acquisition (platelet-full.tif; $250 \times 2000 \times 2000$ voxels, $12.5 \times 20 \times 20\text{ }\mu\text{m}$, $2.52\text{ GB}$) was also evaluated qualitatively on a streamed $30 \times 400 \times 400$-voxel ROI via `tifffile` (Table 1).

### 2.4 Models, Prompt Simulation, and Algorithmic Enhancements
nnInteractive v1.0 is a residual-encoder 3D U-Net that takes a normalized float32 image tensor `(1, Z, Y, X)` together with previous-prediction and interaction channels, running with automatic zoom enabled (`do_autozoom=True`) [16]. The official pretrained checkpoint (`MIC-DKFZ/nnInteractive` v1.0, Hugging Face) served as the primary analysis to match reference [16] directly; to assess checkpoint sensitivity, the updated `MIC-DKFZ/nnInteractive` v2.1 checkpoint (Hugging Face commit `00e3c218`, `nninteractive` PyPI package v2.8.2) was evaluated identically in Supplementary Table S5. Review of the pretraining dataset catalog in Isensee et al. [16] confirmed that **no platelet SBF-SEM or Guay et al. dataset** was included in nnInteractive v1.0 pretraining; however, five neural/mitochondrial electron microscopy datasets (`AxonEM`, `MitoEM`, `NucMM`, `EPFL Mito`, and `Drosophila VNC`) were included, meaning mitochondria share prior EM domain exposure whereas human platelets, $\alpha$-granules, $\delta$-dense granules, and the OCS are strictly unseen. Because `v2.1` was trained on expanded data whose full catalog is not itemized in [16], absence of platelet EM overlap cannot be independently confirmed for `v2.1`.

To quantify an interactive annotation upper bound reproducibly as a proxy for a human operator, prompts were simulated from the reference standard: a 1-click prompt at the interior point farthest from the object boundary (3D padded Euclidean distance-transform maximum), a 2D bounding box on the axial slice with maximum cross-sectional area, and corrective clicks (2 clicks in primary tables; up to 10 clicks for the interaction curve) placed at the 3D padded distance-transform maximum of the largest remaining false-negative or false-positive error region (avoiding centroids, which can fall outside non-convex regions). To benchmark against an EM-specific 2D promptable foundation model, we also evaluated $\mu$SAM (`vit_b_em_organelles`) [15] on the exact same 75 compact organelles and 3 largest OCS objects in `platelet-24.tif` under three regimes: (1) single 2D bounding box on the max-area slice with 3D slice-by-slice mask propagation (stopping when adjacent-slice IoU $< 0.50$), (2) matched single 2D box + propagation + two corrective clicks, and (3) oracle slice-by-slice 2D boxes (one box on every $Z$-slice occupied by the object).

On the single largest object of each class in platelet-24, four extensions to the baseline prompt protocol were tested. To address the $5:1$ axial anisotropy, a local crop around the object was upsampled $5\times$ along $Z$ via linear interpolation (`scipy.ndimage.zoom`, order 1) from $50\text{ nm}$ to isotropic $10\text{ nm}$ voxels, segmented, and projected back onto the native grid. To test click-free seeding, a 2D bounding box and interior point were extracted directly from the 3D connected component of the nnU-Net prediction overlapping the target object most strongly; here the reference standard only identified which object to score, while the prompt came solely from nnU-Net. An orthogonal dual-box prompt (axial $XY$ and coronal $XZ$) combined with a 3D centerline scribble was also evaluated. Finally, morphological topology rules (3D hole filling for compact organelles, dense-core-in-vesicle containment, and organelle-in-cell containment within the nnU-Net cell envelope) were applied to a pre-specified prediction (the isotropic result where available, and box plus two clicks otherwise).

For the supervised baseline, nnU-Net v2.8.1 was trained in its 3D full-resolution (`3d_fullres`) configuration (fold 0 only, `patch_size` $32 \times 256 \times 256$, operating on voxel-grid spacing `[1, 1, 1]`) on platelet-50 for 51 epochs on an Apple M2 Max workstation (64 GB unified memory) using the Metal Performance Shaders (MPS) backend [11]. Because platelet-50 consists of one labeled volume, nnU-Net's internal validation split evaluated patches from that same volume; the checkpoint with the highest in-sample exponential-moving-average (EMA) pseudo-Dice (epoch 45) was retained, reserving platelet-24 as the spatially disjoint test volume. Inference used mirroring test-time augmentation (TTA). Small-component size thresholds (150 voxels for cytoplasm, 25 for mitochondria, 15 for $\alpha$-granules and OCS, 8 for dense granules, and 4 for dense cores) changed test DSC by at most $0.5$ percentage points. All experiments ran on Apple M2 Max (64 GB unified memory) in Python 3.11 with PyTorch (`PYTORCH_ENABLE_MPS_FALLBACK=1`), `nninteractive`, `tifffile`, `scikit-image`, `scipy`, `plotly`, and `streamlit`.

To test a fair, click-free automated workflow across the entire test volume without reference labels or manual clicks, a whole-volume hybrid pipeline was implemented in which every 3D connected component predicted by nnU-Net above class size thresholds (8 voxels for whole dense granules, 4 for dense cores, 25 for mitochondria, and 15 for $\alpha$-granules) generated a 2D bounding box and interior point prompt for nnInteractive v1.0. Each refined mask was filtered to retain components overlapping its seed, hole-filled, constrained to the nnU-Net cell envelope, and unioned into a full-volume prediction evaluated at both native and $5\times$ isotropic $Z$ resolution. Prompt-placement robustness was assessed over **20 Monte Carlo trials per object** on the three largest unsplit 26-connected objects of each compact organelle class in platelet-24, perturbing bounding-box edges independently by $\pm 10\%$ and $\pm 15\%$ of width and height (minimum $\pm 2$ px), shifting the prompted $Z$-slice by $\pm 1$ when the object spanned at least three slices, and jittering both corrective clicks by $\pm 3$ px ($30\text{ nm}$) in $XY$.

### 2.5 Evaluation Metrics and Statistical Analysis
Overlap accuracy was measured with the 3D Sørensen–Dice coefficient ($\text{DSC} = \frac{2|P \cap G|}{|P| + |G|}$) [18] and intersection-over-union ($\text{IoU} = \frac{|P \cap G|}{|P \cup G|}$). To compare directly against Guay et al.'s published evaluation benchmarks on platelet-24 [8], unweighted mean organelle IoU across the five organelle classes ($\text{MIoU}^{(\text{org})}$, classes 2–6) and binary cell/non-cell MIoU were computed. Because voxel DSC is unstable on small objects and masks missed detections, we also computed object-level detection Precision, Recall, and F1 via greedy one-to-one matching at $\text{IoU} \ge 0.25$ and $\text{IoU} \ge 0.50$, plus physical boundary accuracy via 95th-percentile Hausdorff distance ($\text{HD95}$ in nm) and Normalized Surface Dice ($\text{NSD}$ at $20\text{ nm}$ and $50\text{ nm}$ tolerances).

Whole-volume DSC, $\text{MIoU}^{(\text{org})}$, detection F1, and volume recovery (predicted divided by reference voxels) formed the primary automated comparison between nnU-Net alone and the click-free hybrid pipeline. For the interactive annotation upper bound, nnInteractive was first evaluated on the three largest 6-connected objects per class in platelet-24 and the two largest in platelet-50 (using 3D distance-watershed splitting for touching cell bodies and $\alpha$-granules; summarized as maximum and mean $\pm$ population SD), and then expanded across all unsplit 26-connected compact organelles in platelet-24 above standard size thresholds without morphological closing ($n = 5$ whole dense granules, $n = 5$ dense cores, $n = 18$ mitochondria, and $n = 47$ $\alpha$-granules; $N = 75$ objects total), each paired against the best-overlapping 3D nnU-Net component. Because 6-connectivity split diagonally touching mitochondria in Table 3 (top-3 sizes: $26{,}870$, $22{,}401$, $18{,}401$ voxels) whereas 26-connectivity merged one pair in Table 8–9 (top-3 sizes: $32{,}284$, $26{,}870$, $22{,}401$ voxels), clean mitochondrial baselines differ slightly between Table 3 ($79.9\%$) and Table 9 ($83.7\%$). Because missed detections ($0\%$ DSC) skewed per-object nnU-Net distributions, both mean with 10,000-resample bootstrap 95% confidence intervals (CIs) and median with interquartile range (IQR) are reported. Two-sided paired Wilcoxon signed-rank tests (`scipy.stats.wilcoxon`) [19] were applied only to the adequately powered classes ($n = 18$ mitochondria and $n = 47$ $\alpha$-granules; Bonferroni $\alpha = 0.05 / 2 = 0.025$); because the smallest achievable two-sided Wilcoxon $p$-value for $n = 5$ is $0.0625$, whole dense granules and dense cores are reported descriptively (number of objects improved plus 95% CIs) without formal hypothesis testing.

Morphometric quantities included physical volume ($V = N_{\text{vox}} \times 5 \times 10^{-6}\text{ }\mu\text{m}^3$), Marching Cubes surface area ($A$) [20], and sphericity ($\Psi = \frac{\pi^{1/3}(6V)^{2/3}}{A}$). Reference-standard ultrastructure (Table 6) was summarized as organelle volume fraction (percentage of labeled cell volume) and 3D connected-component counts after morphological closing for mitochondria, dense granules, and dense cores (yielding 4 dense granules, 4 dense cores, and 15 mitochondria in platelet-24, versus 5, 5, and 18 without closing in Table 8); counts were not normalized per platelet because most platelets are truncated by subvolume boundaries.

---

## 3. Results

### 3.1 Volumetric Data Summary
Table 1 summarizes the dimensions, physical extents, and labeled cell volumes of the three SBF-SEM partitions from Subject 1 (`platelet-24.tif`: $42.1\text{ }\mu\text{m}^3$, $8{,}414{,}680$ cell voxels; `platelet-50.tif`: $102.3\text{ }\mu\text{m}^3$, $20{,}458{,}200$ cell voxels).

### 3.2 Whole-Volume Automated Segmentation and Comparison with Guay et al. (2021)
During training on platelet-50, single-fold nnU-Net reached an in-sample training-volume EMA pseudo-Dice of $87.39\%$ at epoch 45 ($96.8\%$ cytoplasm, $90.5\%$ mitochondria, $90.8\%$ $\alpha$-granules, $87.8\%$ OCS, $82.7\%$ dense granules, and $89.0\%$ dense cores); because validation patches came from the training volume itself, this score reflects in-sample fit rather than generalization. On the spatially disjoint test volume (platelet-24; Table 2), whole-volume DSC remained high for cytoplasm ($92.0\%$) and OCS ($78.2\%$), moderate for $\alpha$-granules ($61.4\%$) and mitochondria ($58.1\%$), and low for whole dense granules ($42.6\%$) and dense cores ($52.3\%$), yielding an unweighted five-organelle $\text{MIoU}^{(\text{org})}$ of $0.415$ and a binary cell MIoU of $0.919$.

Table 7 and Figure 5A present the primary fair automated comparison (zero reference labels used for prompting): refining nnU-Net candidate seeds with nnInteractive v1.0 in the click-free hybrid pipeline raised whole-volume dense-granule DSC from $42.6\%$ to $65.3\%$ (+22.7 percentage points) at native resolution, more than doubling whole-volume recovery from $29.6\%$ ($7{,}406 / 25{,}009$ voxels) to $61.3\%$ ($15{,}339$ voxels) in $19.5\text{ s}$. Using $5\times$ isotropic $Z$ resampling, dense-core DSC rose from $52.3\%$ to $70.7\%$ (+18.4 pp, $72.1\%$ volume recovery in $6.3\text{ s}$) and mitochondrial DSC rose from $58.1\%$ to $63.3\%$ (+5.2 pp, $106.9\%$ volume ratio in $44.0\text{ s}$). On $\alpha$-granules, refining nnU-Net's 70 seeds lowered whole-volume DSC from $61.4\%$ to $49.0\text{–}49.6\%$ (−11.8 pp at $5\times$ isotropic $Z$) because false-positive and merged seeds expanded to $154.2\%$ of reference volume. Combining nnU-Net cytoplasm, OCS, and $\alpha$-granules with click-free nnInteractive v1.0 refinements for mitochondria, dense granules, and dense cores raised five-organelle $\text{MIoU}^{(\text{org})}$ from $0.415$ to $0.505$ ($0.515$ with v2.1; Table 2B), matching Guay et al.'s published single 3D U-Net Thin ($0.502$) and 2D U-Net ($0.515$) baselines on platelet-24 while remaining below their 26-instance Top-4 `2D–3D+3×3×3` ensemble ($0.595$) and single `2D–3D+3×3×3` ($0.568$) [8]. Object-level detection F1 at $\text{IoU} \ge 0.50$ doubled for whole dense granules ($0.182 \to 0.364$, TP $2/5$) and dense cores ($0.250 \to 0.500$, TP $2/5$) and rose from $0.263$ to $0.444$ for mitochondria (TP $8/18$), while remaining capped by nnU-Net's missed seeds (Supplementary Table S6).

### 3.3 Interactive Annotation Upper Bound: Per-Object Prompt Ablation and Enhancements
Per-object accuracy and 2D-box inference latency for nnInteractive v1.0 across the three largest 6-connected objects of each class in platelet-24 are listed in Table 3, with representative 2D axial overlays across prompt regimes shown in Figure 1. A single 3D click produced variable overlap, whereas a 2D bounding box plus two corrective clicks raised mean DSC to $79.9\%$ for mitochondria, $85.1\%$ for $\alpha$-granules, $88.8\%$ for whole dense granules, and $84.5\%$ for dense cores, in $1.38\text{–}2.25\text{ s}$ per box on Apple M2 Max. Mean OCS accuracy remained low ($42.7\%$). Extending interactive refinement from 0 to 10 corrective clicks (Supplementary Figure S2) increased mean DSC monotonically from $74.2\%$ to $88.1\%$ on mitochondria, $84.0\%$ to $90.7\%$ on whole dense granules, $72.5\%$ to $86.7\%$ on dense cores, and $48.8\%$ to $69.3\%$ on unsplit $\alpha$-granule clusters.

Table 4 and Figure 3 compare nnU-Net and nnInteractive v1.0 directly on the single largest object of each class in platelet-24 alongside the four enhancements, boundary accuracy ($\text{HD95}$, $\text{NSD}$), and 3D morphometry, while Figure 2 shows the side-by-side 3D multi-organelle reconstruction of the central test subvolume. On compact organelles, nnInteractive v1.0 (box plus two clicks) achieved higher overlap and tighter physical boundaries than nnU-Net on the mitochondrion ($86.7\%$ vs. $71.0\%$ DSC; $\text{HD95}$ $53.9$ vs. $384.4\text{ nm}$; $\text{NSD}_{50\text{nm}}$ $94.1\%$ vs. $77.5\%$; sphericity $\Psi = 0.518$ vs. $0.491$ reference), $\alpha$-granule ($86.5\%$ vs. $81.5\%$; $\text{HD95}$ $50.0$ vs. $78.1\text{ nm}$), whole dense granule ($90.7\%$ vs. $50.5\%$; $\text{HD95}$ $50.0$ vs. $136.0\text{ nm}$; $\text{NSD}_{50\text{nm}}$ $99.5\%$ vs. $53.5\%$; surface area $0.943$ vs. $0.942\text{ }\mu\text{m}^2$ reference; $\Psi = 0.743$ vs. $0.745$ reference), and dense core ($87.6\%$ vs. $60.8\%$; $\text{HD95}$ $30.0$ vs. $78.7\text{ nm}$; $\text{NSD}_{50\text{nm}}$ $100.0\%$), while nnU-Net remained substantially stronger on the branching OCS ($83.4\%$ vs. $43.4\%$; $\text{HD95}$ $102.5$ vs. $193.4\text{ nm}$; $\text{NSD}_{50\text{nm}}$ $93.3\%$ vs. $53.1\%$; $\Psi = 0.275$ vs. $0.258$ reference; Supplementary Table S6).

Isotropic $5\times$ $Z$-resampling improved overlap and boundary precision for the mitochondrion (reaching $91.9\%$ DSC, $\text{HD95} = 30.0\text{ nm}$) and the whole dense granule ($92.0\%$ with a box alone; $91.9\%$ with box plus two clicks, $\text{HD95} = 22.4\text{ nm}$), while post-hoc topology rules produced no further change on those predictions. Seeding nnInteractive automatically from nnU-Net raised single-object dense-granule DSC from $50.5\%$ to $88.1\%$ and dense-core DSC from $60.8\%$ to $84.6\%$ without clicks or reference labels, though it degraded performance on the mitochondrion ($49.6\%$) and cell ($29.0\%$).

### 3.4 Evaluation on platelet-50.tif and Qualitative Unlabeled ROI (platelet-full.tif)
Because nnInteractive v1.0 was never trained on platelet-50, zero-shot performance was also tested on the two largest objects of each class in that volume (Table 5). With a 2D box and two clicks, mean DSC reached $90.9\%$ for both mitochondria and $\alpha$-granules, $87.4\%$ for the OCS, $74.0\%$ for whole dense granules, and $83.9\%$ for dense cores. On the streamed $30 \times 400 \times 400$-voxel unlabeled ROI from `platelet-full.tif` ($z$: 110–140), a single 2D box segmented a full platelet body ($1{,}149{,}674$ voxels, $5.75\text{ }\mu\text{m}^3$) in $11.8\text{ s}$ and an internal granule ($12{,}741$ voxels, $0.064\text{ }\mu\text{m}^3$) in $1.3\text{ s}$ without retraining.

### 3.5 Reference Ultrastructure and Volume Bias
Table 6 lists organelle volume fractions and 3D object counts in the reference standard for both labeled subvolumes. Across the full platelet-24 test volume (without morphological closing, minimum sizes 8 voxels for dense granules, 15 for $\alpha$-granules, and 25 for mitochondria), nnU-Net predicted 6 dense-granule components versus 5 in the reference. This seemingly accurate aggregate count masked two compounding errors: per-object overlap matching (Section 3.7) showed that nnU-Net overlapped only 2 of the 5 true reference dense granules (missing 3 completely while generating 4 false-positive components elsewhere) and severely under-segmented the largest detected granule ($3{,}851$ predicted voxels vs. $11{,}059$ reference voxels, $34.8\%$ single-object volume recovery; $0.0193$ vs. $0.0553\text{ }\mu\text{m}^3$). Summed across the entire platelet-24 volume, nnU-Net predicted only $7{,}406$ dense-granule voxels against $25{,}009$ total reference dense-granule voxels ($29.6\%$ whole-volume recovery, a $70.4\%$ underestimate). Under the same connectivity rules, nnU-Net produced 70 $\alpha$-granule components versus 47 in the reference and 20 mitochondria versus 18.

### 3.6 Failure Analysis
Two opposite failure modes explain the performance gap between models (Figure 4). nnU-Net's low DSC on whole dense granules ($42.6\%$) resulted from both missed granules (3 of 5 reference objects missed completely; recall $0.40$ at $\text{IoU} \ge 0.25$) and heavy under-segmentation of detected granules (Figure 4A–C); removing small components changed test DSC by at most $0.5$ percentage points. nnInteractive had the opposite weakness on the OCS in platelet-24 (mean per-object DSC $42.7\%$ vs. $78.2\%$ whole-volume DSC for nnU-Net): because the OCS branches extensively across the cytoplasm, a local 2D box captures one branch while missing distant canaliculi or spilling into adjacent cytoplasm (Figure 4D–F). In platelet-50, where the two largest OCS objects were more compact, nnInteractive reached $87.4\%$.

### 3.7 Expanded All-Object Interactive Upper Bound ($N = 75$)
Evaluating every unsplit 26-connected compact organelle object in platelet-24 ($N = 75$ objects total; Table 8, Figure 5B) quantified the interactive upper bound when nnInteractive v1.0 receives oracle 2D localization plus two error-guided corrective clicks compared with end-to-end nnU-Net predictions. On the two adequately powered classes, interactive prompting significantly exceeded end-to-end nnU-Net after Bonferroni correction ($\alpha = 0.025$) for mitochondria (mean $80.9\%$ vs. $45.0\%$, median $85.3\%$ vs. $54.9\%$, Wilcoxon $p = 1.53 \times 10^{-5}$, $n = 18$) and $\alpha$-granules (mean $76.8\%$ vs. $39.6\%$, median $78.6\%$ vs. $36.3\%$, $p = 1.03 \times 10^{-9}$, $n = 47$). Descriptively on the $n = 5$ classes, interactive prompting improved 5 of 5 whole dense granules (mean $85.2\%$, 95% CI $81.3\text{–}89.1\%$, vs. $25.4\%$ nnU-Net; median $87.2\%$ vs. $0.0\%$) and 4 of 5 dense granule cores (mean $77.4\%$, 95% CI $68.9\text{–}85.5\%$, vs. $29.6\%$ nnU-Net; median $79.6\%$ vs. $0.0\%$, with nnU-Net scoring slightly higher on one detected core: $87.4\%$ vs. $86.4\%$). Across checkpoints, nnInteractive v2.1 reproduced the exact same qualitative ranking with modest gains on mitochondria ($83.2\%$), $\alpha$-granules ($78.7\%$), and whole dense granules ($86.7\%$), and a slight decrease on dense cores ($76.0\%$, 5/5 wins; Supplementary Table S5).

Comparing against the EM-specific 2D promptable foundation model $\mu$SAM (`vit_b_em_organelles`) on the exact same 75 compact organelles (Table 8B) revealed a sharp 2D-versus-3D efficiency gap: under matched prompting (single 2D box + 3D propagation + 2 clicks), $\mu$SAM dropped to $42.5\%$ on mitochondria, $30.5\%$ on $\alpha$-granules, $34.0\%$ on whole dense granules, and $13.5\%$ on dense cores because $5:1$ axial anisotropy caused large slice-to-slice jumps that terminated 2D mask propagation prematurely. Native 3D nnInteractive v1.0 outperformed $\mu$SAM on 74 of 75 compact organelles ($+38.4$ to $+63.9$ pp; mitochondria $p = 7.63 \times 10^{-6}$, $\alpha$-granules $p = 2.84 \times 10^{-14}$). When supplied with an oracle 2D bounding box on *every* occupied $Z$-slice (averaging $3.6\text{–}10.4$ boxes per organelle), $\mu$SAM achieved $85.6\text{–}92.8\%$ DSC on compact organelles—confirming strong 2D EM feature representation—while remaining low on the branching OCS ($29.5\%$ propagated; $48.6\%$ even with every-slice boxes).

### 3.8 Prompt-Jitter Robustness (20 Monte Carlo Trials)
Under 20 Monte Carlo prompt-perturbation trials per object ($\pm 10\%$ and $\pm 15\%$ box-margin jitter, $\pm 1$ $Z$-slice shift, and $\pm 3$ px click jitter on the three largest unsplit 26-connected components per class; Table 9, Figure 5C), nnInteractive v1.0 degraded monotonically by $1.1\text{–}1.2$ percentage points on mitochondria (clean $83.7\% \to 82.6\% \to 82.5\%$) and $1.8\text{–}3.4$ pp on whole dense granules (clean $88.8\% \to 87.0\% \to 85.3\%$). For $\alpha$-granules, the three largest unsplit components represent touching multi-granule clusters (49,523–93,811 voxels), explaining their lower clean baseline ($52.2\%$) compared with watershed-separated single granules in Table 3 ($85.1\%$); jitter lowered their DSC by $-0.1$ pp at $\pm 10\%$ and $1.8$ pp at $\pm 15\%$. Tiny dense granule cores showed substantially larger sensitivity ($5.7$ pp drop at $\pm 10\%$ and $7.7$ pp drop at $\pm 15\%$), reflecting that a $30\text{ nm}$ ($\pm 3$ px) click shift is substantial relative to core diameter.

---

## 4. Discussion

### 4.1 Principal Findings
In the fair, click-free automated comparison across the full platelet-24 volume (zero reference labels), class-selective refinement of nnU-Net seeds with nnInteractive v1.0 rescued a substantial portion of rare-organelle error: whole dense-granule DSC rose by +22.7 pp ($42.6\% \to 65.3\%$, doubling whole-volume recovery from $29.6\%$ to $61.3\%$ and doubling detection F1@0.50 from $0.182$ to $0.364$), dense-core DSC rose by +18.4 pp ($52.3\% \to 70.7\%$), and mitochondrial DSC rose by +5.2 pp ($58.1\% \to 63.3\%$). Overall five-organelle $\text{MIoU}^{(\text{org})}$ improved from $0.415$ to $0.505$ ($0.515$ with v2.1), matching Guay et al.'s single 3D U-Net Thin ($0.502$) and 2D U-Net ($0.515$) baselines while remaining below their 26-instance Top-4 `2D–3D+3×3×3` ensemble ($0.595$) [8]. Crucially, the hybrid workflow also revealed a clear boundary condition: refining densely packed $\alpha$-granules from noisy supervised seeds lowered whole-volume DSC by $11.8$ pp by expanding false-positive seeds, and click-free refinement cannot recover the 3 of 5 dense granules missed completely by nnU-Net.

When evaluated as an interactive annotation upper bound (oracle 2D box plus two error-guided clicks across all 75 compact organelles), zero-shot nnInteractive v1.0 reached $80.9\%$ DSC on mitochondria, $76.8\%$ on $\alpha$-granules, $85.2\%$ on whole dense granules, and $77.4\%$ on dense cores in $1.4\text{–}2.3\text{ s}$ per box on Apple M2 Max—dramatically faster than Guay et al.'s reported 1–2 work days per cell for unreviewed manual annotation [8]. Against the exploratory $85\%$ DSC benchmark threshold, this target was **not** met overall across all compact classes: it was reached on whole dense granules ($85.2\%$ mean) and on the three largest watershed-separated $\alpha$-granules ($85.1\%$), but missed across all mitochondria ($80.9\%$), all $\alpha$-granules ($76.8\%$), and dense cores ($77.4\%$). Moreover, Guay et al. reported an inter-annotator agreement of only $\text{MIoU}^{(\text{org})} = 0.571$ between two trained human annotators on Subject 2 [8], indicating that DSC values approaching $90\%$ on tiny $30\text{ nm}$ dense cores may already approach the human inter-rater ceiling. nnU-Net remained clearly superior for the branching OCS ($78.2\%$ whole-volume / $83.4\%$ single-object vs. $42.7\%$ / $43.4\%$; $\text{HD95}$ $102.5$ vs. $193.4\text{ nm}$) and whole-cell cytoplasm ($92.0\%$). Repeating the full benchmark with the newer `nnInteractive v2.1` checkpoint (Supplementary Table S5) confirmed that every qualitative conclusion is robust across model versions, even though individual class metrics shifted by up to $13$ pp.

### 4.2 Methodological and Clinical Implications
Dense-granule count and volume are directly relevant when evaluating inherited platelet storage pool disorders [3–5]. These findings show that an automated network can report a plausible aggregate granule count (6 predicted vs. 5 reference) while missing three of five true granules and underestimating total whole-volume dense-granule volume by $70.4\%$ ($7{,}406$ vs. $25{,}009$ voxels). A practical path forward is a class-selective hybrid workflow: retain a supervised 3D network for the cell envelope, branching OCS, and dense $\alpha$-granule populations, and apply click-free or human-verified promptable refinement to rare electron-dense granules and mitochondria. Because no patient cohorts were analyzed, these findings do not support clinical diagnostic deployment.

### 4.3 Limitations
Several factors limit generalizability. First, all volumes come from one donor and one SBF-SEM session (Subject 1 of Guay et al.), and `platelet-24` and `platelet-50` are separated by only $74$ pixels ($0.74\text{ }\mu\text{m}$) along $y$ with $36.6\%$ co-occupied border columns, meaning individual platelets likely span both crops; they are spatially disjoint voxel crops rather than independent cells. Second, the single-fold nnU-Net v2.8.1 baseline was trained for only 51 epochs with isotropic voxel-grid spacing (`[1, 1, 1]`, discarding the $5:1$ axial anisotropy); a fully converged, anisotropy-aware residual-encoder nnU-Net ensemble [12] is expected to be a stronger supervised baseline. Third, Table 8's per-object comparison gives nnInteractive oracle localization and error-guided clicks whereas nnU-Net operates fully automatically; it must therefore be read as an interactive annotation upper bound rather than an automated head-to-head comparison. Fourth, although 20-trial Monte Carlo jitter quantified sensitivity to coordinate noise (showing a $7.7$ pp drop on tiny dense cores), prompts were still generated algorithmically rather than placed by human microscopists. Fifth, only five dense granules and five dense cores exist in `platelet-24`, preventing adequately powered hypothesis testing for those classes. Finally, while `nnInteractive v1.0` had no platelet SBF-SEM in its pretraining catalog [16], neural EM mitochondria (`MitoEM`, `EPFL Mito`, `Drosophila VNC`) were included, so mitochondrial performance reflects cross-tissue EM transfer rather than strictly unseen modality generalization.

---

## Declarations

**Ethics Approval and Consent to Participate:** This study is a secondary methodological analysis of publicly available, de-identified human platelet SBF-SEM images originally collected under Institutional Review Board approval at the University of Arkansas for Medical Sciences with written donor informed consent [8]. No new human subjects were recruited.

**Data Availability:** The human platelet SBF-SEM dataset (Subject 1: platelet-50, platelet-24, and platelet-full) is publicly available from Guay et al. (NIBIB, NIH) [8] (DOI: 10.1038/s41598-021-81590-0).

**Code Availability:** Analysis scripts, prompt-simulation code, figure generators, and configuration files are publicly available at https://github.com/dhinostroza/platelet_em_3d.

**Author Contributions (CRediT Taxonomy):**  
**Daniel Hinostroza:** Conceptualization, Data curation, Formal analysis, Investigation, Methodology, Software, Validation, Visualization, Writing – original draft, Writing – review & editing.  
**Fabricio González-Andrade:** Conceptualization, Methodology, Project administration, Supervision, Validation, Writing – review & editing.

**Funding:** This research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors.

**Competing Interests:** The authors declare no competing financial or non-financial interests.

**Use of Artificial Intelligence Tools:** During manuscript preparation, AI-assisted coding and language-editing tools were used to support script development, formatting, and English copy-editing. All experimental analyses, quantitative results, and scientific interpretations were verified by the authors, who take full responsibility for the publication.

---

## 5. References

1. Pokrovskaya ID, Yadav S, Rao A, McBride E, Kamykowski JA, Zhang G, et al. 3D ultrastructural analysis of $\alpha$-granule, dense granule, mitochondria, and canalicular system arrangement in resting human platelets. *Res Pract Thromb Haemost*. 2020;4(1):72–85. doi:10.1002/rth2.12260.
2. Golebiewska EM, Poole AW. Platelet secretion: from haemostasis to wound healing and beyond. *Blood Rev*. 2015;29(3):153–162. doi:10.1016/j.blre.2014.10.003.
3. Nurden AT, Nurden P. Congenital platelet disorders and understanding of platelet function. *Br J Haematol*. 2014;165(2):165–178. doi:10.1111/bjh.12662.
4. Gresele P, Subcommittee on Platelet Physiology of the International Society on Thrombosis and Haemostasis. Diagnosis of inherited platelet function disorders: guidance from the SSC of the ISTH. *J Thromb Haemost*. 2015;13(2):314–322. doi:10.1111/jth.12792.
5. White JG. Electron microscopy methods for studying platelet structure and function. *Methods Mol Biol*. 2004;272:47–63. doi:10.1385/1-59259-782-3:047.
6. Denk W, Horstmann H. Serial block-face scanning electron microscopy to reconstruct three-dimensional tissue nanostructure. *PLOS Biol*. 2004;2(11):e329. doi:10.1371/journal.pbio.0020329.
7. Peddie CJ, Genoud C, Kreshuk A, Meechan K, Micheva KD, Narayan K, et al. Volume electron microscopy. *Nat Rev Methods Primers*. 2022;2:51. doi:10.1038/s43586-022-00131-9.
8. Guay MD, Emam ZAS, Anderson AB, Aronova MA, Pokrovskaya ID, Storrie B, Leapman RD. Dense cellular segmentation for EM using 2D–3D neural network ensembles. *Sci Rep*. 2021;11:2561. doi:10.1038/s41598-021-81590-0.
9. Heinrich L, Bennett D, Ackerman D, Park W, Bogovic J, Eckstein N, et al. Whole-cell organelle segmentation in volume electron microscopy. *Nature*. 2021;599(7883):141–146. doi:10.1038/s41586-021-03977-3.
10. Gallusser B, Maltese G, Di Caprio G, Vadakkan TJ, Sanyal A, Somerville E, et al. Deep neural network automated segmentation of cellular structures in volume electron microscopy. *J Cell Biol*. 2023;222(2):e202208005. doi:10.1083/jcb.202208005.
11. Isensee F, Jaeger PF, Kohl SAA, Petersen J, Maier-Hein KH. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. *Nat Methods*. 2021;18(2):203–211. doi:10.1038/s41592-020-01008-z.
12. Isensee F, Wald T, Ulrich C, Baumgartner M, Roy S, Maier-Hein K, Jäger PF. nnU-Net revisited: a call for rigorous validation in 3D medical image segmentation. *Lect Notes Comput Sci (MICCAI 2024)*. 2024;15009:488–498. doi:10.1007/978-3-031-72114-4_47.
13. Kirillov A, Mintun E, Ravi N, Mao H, Rolland C, Gustafson L, et al. Segment anything. *Proc IEEE/CVF Int Conf Comput Vis (ICCV)*. 2023:3992–4003. doi:10.1109/ICCV51070.2023.00371.
14. Ma J, He Y, Li F, Han L, You C, Wang B. Segment anything in medical images. *Nat Commun*. 2024;15(1):654. doi:10.1038/s41467-024-44824-z.
15. Archit A, Freckmann L, Nair S, Khalid N, Hilt P, Rajashekar V, et al. Segment anything for microscopy. *Nat Methods*. 2025;22:579–591. doi:10.1038/s41592-024-02580-4.
16. Isensee F, Rokuss M, Krämer L, Dinkelacker S, Ravindran A, Stritzke F, et al. nnInteractive: Redefining 3D Promptable Segmentation. *arXiv*. 2025;2503.08373. doi:10.48550/arXiv.2503.08373.
17. Tejani AS, Klontzas ME, Gatti AA, Mongan JT, Moy L, Park SH, Kahn CE Jr, for the CLAIM 2024 Update Panel. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update. *Radiol Artif Intell*. 2024;6(4):e240300. doi:10.1148/ryai.240300.
18. Dice LR. Measures of the amount of ecologic association between species. *Ecology*. 1945;26(3):297–302. doi:10.2307/1932409.
19. Wilcoxon F. Individual comparisons by ranking methods. *Biom Bull*. 1945;1(6):80–83. doi:10.2307/3001968.
20. Lorensen WE, Cline HE. Marching cubes: a high resolution 3D surface construction algorithm. *ACM SIGGRAPH Comput Graph*. 1987;21(4):163–169. doi:10.1145/37402.37422.

---

## Tables

**Table 1: Evaluated SBF-SEM partitions (Subject 1, single donor)**

| Partition | Voxels ($Z \times Y \times X$) | Physical size ($\mu\text{m}$) | Labeled cell volume | Reference standard |
| :--- | :---: | :---: | :---: | :--- |
| **platelet-24.tif (test)** | $24 \times 800 \times 800$ | $1.2 \times 8.0 \times 8.0$ | $42.1\text{ }\mu\text{m}^3$ ($8{,}414{,}680$ voxels) | 6 classes |
| **platelet-50.tif (training)** | $50 \times 800 \times 800$ | $2.5 \times 8.0 \times 8.0$ | $102.3\text{ }\mu\text{m}^3$ ($20{,}458{,}200$ voxels) | 6 classes |
| **platelet-full.tif** | $250 \times 2000 \times 2000$ | $12.5 \times 20 \times 20$ | — | Only inside the two subvolumes |

**Table 2: nnU-Net v2.8.1 whole-volume performance on platelet-24.tif (with TTA)**

| Class | DSC |
| :--- | :---: |
| 1 Cell / cytoplasm | 92.0 % |
| 2 Mitochondria | 58.1 % |
| 3 $\alpha$-granules | 61.4 % |
| 4 OCS | 78.2 % |
| 5 $\cup$ 6 Whole dense granules | 42.6 % |
| 6 Dense granule core | 52.3 % |

**Table 2B: Automated whole-volume comparison against Guay et al. (2021) published benchmarks on platelet-24.tif**

| Method | $\text{MIoU}^{(\text{org})}$ (classes 2–6) | Binary cell MIoU | Notes |
| :--- | :---: | :---: | :--- |
| Guay et al. Top-4 `2D–3D+3×3×3` ensemble [8] | **0.595** | **0.946** | Published 26-instance Top-4 ensemble (Fig. 3k, p. 9) |
| Guay et al. single `2D–3D+3×3×3` [8] | 0.568 | — | Single hybrid 2D–3D network |
| Guay et al. Deeplab + DRN [8] | 0.522 | — | 2D baseline |
| Guay et al. Original 2D U-Net [8] | 0.515 | — | Best of 500 2D U-Net instances |
| **Click-free hybrid (nnU-Net + nnInteractive v2.1)** | 0.515 | 0.919 | Sensitivity checkpoint (Supplementary Table S5) |
| **Click-free hybrid (nnU-Net + nnInteractive v1.0)** | 0.505 | 0.919 | Primary automated hybrid (zero reference labels) |
| Guay et al. 3D U-Net Thin [8] | 0.502 | — | Published 3D U-Net baseline |
| **Single-fold nnU-Net v2.8.1 alone** | 0.415 | 0.919 | 51 epochs, `[1, 1, 1]` spacing |

*Reference inter-annotator ceiling (Guay et al. [8], Subject 2): Annotator 1 vs. Annotator 2 $\text{MIoU}^{(\text{org})} = 0.571$ (1–2 work days/cell).*

**Table 3: nnInteractive v1.0 per-object DSC on platelet-24.tif (3 largest 6-connected objects per class; maximum / mean $\pm$ SD)**

| Class | 1 click | 2D box | Box + 2 clicks | Mean latency, 2D box (s) |
| :--- | :---: | :---: | :---: | :---: |
| 1 Cell | 21.0 / $8.1 \pm 9.2$ | 82.2 / $76.5 \pm 4.1$ | 88.0 / $80.9 \pm 5.0$ | 15.90 |
| 2 Mitochondria | 50.4 / $41.5 \pm 6.3$ | 83.7 / $67.5 \pm 12.1$ | 86.7 / $79.9 \pm 5.4$ | 1.38 |
| 3 $\alpha$-granule | 82.0 / $66.9 \pm 10.8$ | 82.3 / $72.6 \pm 13.3$ | 86.5 / $85.1 \pm 2.0$ | 1.39 |
| 4 OCS | 28.3 / $21.6 \pm 5.0$ | 38.8 / $30.6 \pm 6.5$ | 49.6 / $42.7 \pm 5.9$ | 2.08 |
| 5 $\cup$ 6 Whole dense granule | 68.8 / $47.7 \pm 16.0$ | 87.1 / $84.0 \pm 2.2$ | 90.7 / $88.8 \pm 1.5$ | 1.58 |
| 6 Dense granule core | 81.6 / $73.9 \pm 8.0$ | 77.5 / $72.5 \pm 3.9$ | 87.6 / $84.5 \pm 3.5$ | 2.25 |

SD denotes the population standard deviation across the 3 largest 6-connected objects (with 3D distance-watershed splitting for touching cells and $\alpha$-granules; measured on Apple M2 Max, 64 GB RAM).

**Table 4: DSC on the largest object of each class in platelet-24.tif ($n = 1$ per class; nnInteractive v1.0)**

| Class | nnU-Net | Box + 2 clicks | nnU-Net-seeded | Dual box + scribble | $5\times$ isotropic $Z$ (box / box + 2 clicks) | + topology |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 Cell | 24.1 % | 78.3 % | 29.0 % | 74.6 % | — | 77.9 % |
| 2 Mitochondrion | 71.0 % | 86.7 % | 49.6 % | 85.2 % | 90.7 % / 91.9 % | 91.9 % |
| 3 $\alpha$-granule | 81.5 % | 86.5 % | 84.1 % | 86.0 % | 85.9 % / 87.2 % | 87.2 % |
| 4 OCS | 83.4 % | 43.4 % | 45.2 % | 42.6 % | 36.3 % / 38.2 % | 38.2 % |
| 5 $\cup$ 6 Whole dense granule | 50.5 % | 90.7 % | 88.1 % | 91.0 % | 92.0 % / 91.9 % | 91.9 % |
| 6 Dense granule core | 60.8 % | 87.6 % | 84.6 % | 79.4 % | 54.2 % / 84.3 % | 84.3 % |

**Table 5: nnInteractive v1.0 per-object DSC on platelet-50.tif (2 largest objects per class; maximum / mean $\pm$ SD)**

| Class | 1 click | 2D box | Box + 2 clicks | Mean latency, 2D box (s) |
| :--- | :---: | :---: | :---: | :---: |
| 1 Cell | 2.6 / $1.3 \pm 1.2$ | 74.6 / $60.5 \pm 14.0$ | 82.2 / $66.4 \pm 15.8$ | 21.37 |
| 2 Mitochondria | 89.1 / $70.7 \pm 18.5$ | 89.7 / $88.4 \pm 1.3$ | 91.8 / $90.9 \pm 0.9$ | 2.22 |
| 3 $\alpha$-granule | 89.8 / $88.2 \pm 1.6$ | 88.9 / $87.0 \pm 1.8$ | 92.0 / $90.9 \pm 1.1$ | 1.46 |
| 4 OCS | 85.7 / $55.6 \pm 30.1$ | 86.8 / $68.2 \pm 18.6$ | 88.9 / $87.4 \pm 1.5$ | 1.40 |
| 5 $\cup$ 6 Whole dense granule | 64.5 / $52.8 \pm 11.8$ | 75.9 / $74.5 \pm 1.5$ | 80.4 / $74.0 \pm 6.4$ | 1.40 |
| 6 Dense granule core | 82.1 / $68.1 \pm 14.0$ | 84.7 / $76.5 \pm 8.2$ | 87.7 / $83.9 \pm 3.8$ | 1.42 |

**Table 6: Organelle volume fractions (% of labeled cell volume) and 3D object counts in the reference standard**

| Compartment | platelet-24 volume fraction | platelet-24 objects | platelet-50 volume fraction | platelet-50 objects |
| :--- | :---: | :---: | :---: | :---: |
| $\alpha$-granules (class 3) | 5.37 % | 47 | 7.27 % | 132 |
| Whole dense granules (5 $\cup$ 6) | 0.30 % | 4 | 0.44 % | 23 |
| Dense cores (class 6) | 0.06 % | 4 | 0.07 % | 16 |
| Mitochondria (class 2) | 2.53 % | 15 | 0.96 % | 21 |
| OCS (class 4) | 4.40 % | — | 4.87 % | — |
| Cytoplasm (class 1) | 87.41 % | — | 86.46 % | — |

Object counts in Table 6 use 3D 26-connectivity with minimum sizes of 350 voxels for mitochondria (after closing), 45 for $\alpha$-granules, 15 for whole dense granules (after closing), and 4 for dense cores (after closing; yielding 4 closed cores vs. 5 unclosed cores in Table 8). Counts include platelets truncated by subvolume boundaries and are not per platelet.

**Table 7: Primary fair automated comparison — Whole-volume DSC and volume recovery on platelet-24.tif: nnU-Net alone vs. click-free hybrid pipeline (nnInteractive v1.0, zero reference labels)**

| Class (nnU-Net seeds) | nnU-Net DSC (Vol %) | Hybrid native DSC (Vol %) | Hybrid $5\times$ iso $Z$ DSC (Vol %) | Best gain |
| :--- | :---: | :---: | :---: | :---: |
| Whole dense granules (6) | 42.6 % (29.6 %) | **65.3 % (61.3 %)** | 64.2 % (51.8 %) | +22.7 pp |
| Dense granule cores (3) | 52.3 % (41.0 %) | 69.4 % (81.4 %) | **70.7 % (72.1 %)** | +18.4 pp |
| Mitochondria (20) | 58.1 % (83.7 %) | 59.5 % (117.7 %) | **63.3 % (106.9 %)** | +5.2 pp |
| $\alpha$-granules (70) | **61.4 % (108.8 %)** | 49.0 % (154.2 %) | 49.6 % (154.2 %) | −11.8 pp |

**Table 8: Interactive annotation upper bound — Paired per-object DSC across all unsplit 26-connected compact organelles in platelet-24.tif ($N = 75$ objects; oracle box + 2 corrective clicks in nnInteractive v1.0 vs. end-to-end nnU-Net)**

| Class | $n$ | nnU-Net mean (95% CI) | nnU-Net median (IQR) | nnInteractive v1.0 mean (95% CI) | nnInteractive v1.0 median (IQR) | Comparison |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Whole dense granules | 5 | 25.4 % (0.0–56.0 %) | 0.0 % (0.0–50.5 %) | **85.2 % (81.3–89.1 %)** | **87.2 % (80.6–88.4 %)** | 5/5 improved (descriptive) |
| Dense granule cores | 5 | 29.6 % (0.0–64.6 %) | 0.0 % (0.0–60.8 %) | **77.4 % (68.9–85.5 %)** | **79.6 % (71.2–86.4 %)** | 4/5 improved (descriptive) |
| Mitochondria | 18 | 45.0 % (29.0–60.8 %) | 54.9 % (1.2–69.9 %) | **80.9 % (71.6–87.0 %)** | **85.3 % (79.8–89.9 %)** | $p = 1.53 \times 10^{-5}$ |
| $\alpha$-granules | 47 | 39.6 % (29.3–50.1 %) | 36.3 % (0.0–77.7 %) | **76.8 % (73.2–80.1 %)** | **78.6 % (72.3–84.7 %)** | $p = 1.03 \times 10^{-9}$ |

**Table 8B: Native 3D (`nnInteractive v1.0`) vs. EM-specific 2D (`µSAM vit_b_em_organelles`) promptable foundation models on platelet-24.tif ($N = 75$ compact organelles + top-3 OCS)**

| Class ($n$, mean $Z$-slices) | $\mu$SAM Box + 3D Prop | $\mu$SAM Box + Prop + 2 Clicks | **nnInteractive v1.0 Box + 2 Clicks** | $\mu$SAM Oracle Every-Slice Boxes | nnI vs. $\mu$SAM (matched) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Whole dense granules ($n=5$, 5.2 sl) | 33.6 % | 34.0 % | **85.2 %** | 92.7 % | +51.2 pp (5/5 wins) |
| Dense granule cores ($n=5$, 3.6 sl) | 13.3 % | 13.5 % | **77.4 %** | 85.6 % | +63.9 pp (5/5 wins) |
| Mitochondria ($n=18$, 10.4 sl) | 42.0 % | 42.5 % | **80.9 %** | 92.8 % | +38.4 pp (18/18, $p=7.63 \times 10^{-6}$) |
| $\alpha$-granules ($n=47$, 6.8 sl) | 30.1 % | 30.5 % | **76.8 %** | 90.8 % | +46.3 pp (46/47, $p=2.84 \times 10^{-14}$) |
| OCS (top 3, 6-conn) | 29.4 % | 29.5 % | **42.7 %** | 48.6 % | +13.2 pp |

**Table 9: Monte Carlo prompt-jitter robustness on the three largest unsplit 26-connected objects per compact organelle class (20 trials per object; nnInteractive v1.0; mean $\pm$ SD DSC)**

| Class | Clean box+2 | $\pm 10\%$ jitter ($\Delta$) | $\pm 15\%$ jitter ($\Delta$) |
| :--- | :---: | :---: | :---: |
| Mitochondria | 83.7 % | $82.6 \pm 4.0\%$ (−1.1 pp) | $82.5 \pm 4.3\%$ (−1.2 pp) |
| Whole dense granules | 88.8 % | $87.0 \pm 4.0\%$ (−1.8 pp) | $85.3 \pm 5.9\%$ (−3.4 pp) |
| $\alpha$-granules (unsplit clusters) | 52.2 % | $52.3 \pm 13.9\%$ (+0.1 pp) | $50.3 \pm 15.4\%$ (−1.8 pp) |
| Dense granule cores | 84.5 % | $78.8 \pm 9.6\%$ (−5.7 pp) | $76.8 \pm 10.7\%$ (−7.7 pp) |

---

## Figures

![Figure 1: 2D axial SBF-SEM slice overlay comparison on platelet-24.tif](figures/Figure1_2D_Overlay_Clean.png)

**Figure 1:** Axial SBF-SEM slice overlay comparison on the unseen test volume (platelet-24.tif, Class 2: mitochondrion, $Z$-slice 10; scale bar = $500\text{ nm}$). **(A)** Original grayscale SBF-SEM slice with the cyan 2D bounding box and red point prompt. **(B)** Expert reference standard. **(C–E)** nnInteractive v1.0 predictions (lime-green reference contour) for a single 3D click (global 3D DSC $50.4\%$), 2D bounding box ($83.7\%$), and 2D bounding box plus two corrective clicks ($86.7\%$).

![Figure 2: 3D volumetric multi-organelle reconstruction of platelet-24.tif](figures/Figure2_3D_Reconstruction_Clean.png)

**Figure 2:** Side-by-side physical-scale 3D surface-mesh reconstructions of human platelet organelles in the central subvolume of platelet-24.tif ($Y$: 250–600, $X$: 200–550; micrometer axes). **(A)** Expert reference standard (platelet-24-labels.tif). **(B)** Combined hybrid segmentation (nnU-Net cytoplasm, OCS, and $\alpha$-granules with click-free nnInteractive v1.0 refinements for mitochondria, whole dense granules, and dense cores).

![Figure 3: Quantitative 3D dataset benchmark and same-object DSC comparison](figures/Figure3_Benchmark_Clean.png)

**Figure 3:** Quantitative benchmark summary across all six platelet compartments on platelet-24.tif. **(A)** nnInteractive v1.0 prompt ablation across the three largest 6-connected objects per class (Table 3). **(B)** Direct head-to-head comparison on the single largest object of each class (nnU-Net v2.8.1 vs. nnInteractive v1.0 box + 2 clicks; Table 4), highlighting nnInteractive's interactive advantage on compact organelles versus nnU-Net's advantage on the branching OCS.

![Figure 4: Physical-scale 3D surface-mesh error comparison on dense granule and OCS](figures/Figure5_3D_Comparison_Clean.png)

**Figure 4:** Physical-scale 3D surface-mesh comparison (micrometer axes; green: true positive, red: false positive, blue: false negative) contrasting the two opposite failure modes on platelet-24.tif. **(A–C)** Largest whole $\delta$-dense granule (classes $5 \cup 6$): nnU-Net v2.8.1 ($50.5\%$ DSC, $\text{HD95} = 136.0\text{ nm}$) severely under-segments volume ($0.0193$ vs. $0.0553\text{ }\mu\text{m}^3$, dominated by blue false negatives), whereas nnInteractive v1.0 with $5\times$ isotropic $Z$-resampling ($91.9\%$ DSC, $\text{HD95} = 22.4\text{ nm}$) closely recovers true volume ($0.0492\text{ }\mu\text{m}^3$). **(D–F)** Largest open canalicular system (OCS, Class 4) component: nnU-Net v2.8.1 ($83.4\%$ DSC, $\text{HD95} = 102.5\text{ nm}$) faithfully preserves the branching volume ($0.2561$ vs. $0.2759\text{ }\mu\text{m}^3$), whereas nnInteractive v1.0 native box plus two clicks ($43.4\%$ DSC, $\text{HD95} = 193.4\text{ nm}$) over-segments surrounding cytoplasm ($0.4374\text{ }\mu\text{m}^3$, large red false-positive region).

![Figure 5: Whole-volume click-free hybrid, all-object paired statistics, and prompt-jitter robustness](figures/Figure6_Hybrid_Stats_Jitter.png)

**Figure 5:** Quantitative summary of extended validation experiments on platelet-24.tif (Tables 7–9; nnInteractive v1.0). **(A)** Primary fair automated comparison: whole-volume 3D DSC for nnU-Net v2.8.1 alone versus the click-free automated hybrid pipeline (native and $5\times$ isotropic $Z$) using zero reference labels. **(B)** Interactive annotation upper bound: paired per-object DSC distributions across all $N = 75$ compact organelles with two-sided Wilcoxon signed-rank $p$-values for $n \ge 18$ (triple asterisk denotes $p < 0.001$, Bonferroni threshold $\alpha = 0.025$) and descriptive win counts for $n = 5$. **(C)** Monte Carlo prompt-jitter robustness across 20 trials per object under $\pm 10\%$ and $\pm 15\%$ bounding-box margin jitter and $\pm 3$ px click noise.
