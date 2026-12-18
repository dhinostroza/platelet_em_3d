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

**Purpose:** Manual three-dimensional (3D) segmentation of platelet organelles in serial block-face scanning electron microscopy (SBF-SEM) is slow, and supervised networks trained on small volumes do not generalize well to rare electron-dense structures. This retrospective methodological study compared a zero-shot promptable 3D foundation model (nnInteractive v2.1) against a supervised 3D baseline (nnU-Net v2.8.1) across six human platelet compartments.

**Materials and Methods:** On the public human platelet SBF-SEM dataset of Guay et al. (Subject 1; $10\text{ nm}$ $XY$, $50\text{ nm}$ $Z$), nnU-Net was trained on a $50 \times 800 \times 800$ subvolume (platelet-50) and tested on a spatially disjoint $24 \times 800 \times 800$ subvolume (platelet-24). nnInteractive was prompted with simulated 3D points, 2D bounding boxes, and boxes plus two clicks on the three largest objects per class and across all 75 compact organelles in platelet-24 (paired Wilcoxon tests, 95% bootstrap confidence intervals). A click-free whole-volume hybrid pipeline (nnU-Net seeds refined by nnInteractive at native and $5\times$ isotropic $Z$ resolution), single-object enhancements, and Monte Carlo prompt-jitter robustness were also evaluated.

**Results:** Across the full test volume, nnU-Net reached $92.0\%$ DSC for cytoplasm, $78.2\%$ for the open canalicular system (OCS), $61.4\%$ for $\alpha$-granules, $58.1\%$ for mitochondria, $52.3\%$ for dense cores, and $42.6\%$ for whole $\delta$-dense granules (recovering only $29.6\%$ of their volume). Across all 75 compact organelles, nnInteractive v2.1 (box plus two clicks) outperformed nnU-Net on mitochondria ($83.2\%$ vs. $45.0\%$, $p = 1.53 \times 10^{-5}$, $n = 18$), $\alpha$-granules ($78.7\%$ vs. $39.6\%$, $p = 1.79 \times 10^{-11}$, $n = 47$), whole dense granules ($86.7\%$ vs. $25.4\%$, 5/5 objects, $p = 0.0625$), and dense cores ($76.0\%$ vs. $29.6\%$, 5/5 objects, $p = 0.0625$), while nnU-Net remained superior on the OCS ($78.2\%$ vs. $51.1\%$). With $\pm 15\%$ box and $\pm 3$ px click jitter, nnInteractive dropped by at most $1.4$ percentage points on mitochondria and dense granules. In the click-free whole-volume hybrid pipeline, nnInteractive v2.1 raised whole-volume DSC to $68.1\%$ for dense granules (doubling volume recovery to $60.3\%$), $70.9\%$ for dense cores, and $63.8\%$ for mitochondria, but lowered $\alpha$-granule DSC to $50.6\%$.

**Conclusion:** Zero-shot promptable 3D segmentation outperforms single-volume supervised training on compact platelet organelles, whereas supervised training remains better for the branching OCS and cell envelope. A class-selective, click-free hybrid workflow substantially improves rare-organelle volume recovery. Because all volumes come from one donor, these results do not support clinical diagnostic use.

**Keywords:** Blood platelets; Volume electron microscopy; Deep learning; 3D segmentation; Promptable foundation models; Ultrastructural morphometry

---

## 1. Introduction

Blood platelets are anucleate discoid fragments shed by bone-marrow megakaryocytes. Normal hemostasis depends on four main intracellular compartments: $\alpha$-granules (storing von Willebrand factor, fibrinogen, and P-selectin), $\delta$-dense granules (containing an electron-dense core of calcium, polyphosphate, serotonin, and ADP), mitochondria, and the open canalicular system (OCS), a surface-connected network of membrane invaginations [1, 2]. Ultrastructural electron microscopy of platelet granules plays an established role in the diagnostic workup of inherited platelet function disorders, including $\delta$-storage pool deficiency, Hermansky–Pudlak syndrome, Chediak–Higashi syndrome, and gray platelet syndrome [3–5]. Conventional transmission electron microscopy samples thin planar sections, leaving 3D organelle counts and volumes vulnerable to sectioning bias. Volume electron microscopy (vEM), and serial block-face scanning electron microscopy (SBF-SEM) in particular, resolves intact platelets across three dimensions [1, 6, 7].

Manual annotation remains the primary bottleneck in vEM. A single SBF-SEM acquisition of $250 \times 2000 \times 2000$ voxels contains $10^9$ voxels, and manual 3D segmentation of 30 human platelets required two annotators working for nine months in Guay et al. [8]. Deep convolutional networks have made automated organelle segmentation feasible across whole-cell vEM datasets [8–10]. Self-configuring frameworks such as nnU-Net [11, 12] can be trained on smaller labeled crops, yet rare, small, electron-dense structures such as $\delta$-dense granules remain difficult to delineate accurately when annotated training data are scarce.

Promptable vision foundation models have changed interactive image segmentation. Following the 2D Segment Anything Model (SAM) [13], domain-adapted variants emerged for clinical imaging (MedSAM) [14] and microscopy ($\mu$SAM) [15], though slice-by-slice 2D prompting still struggles with 3D consistency across anisotropic stacks. More recently, Isensee et al. [16] introduced nnInteractive, a native 3D promptable foundation model pretrained across more than 120 public volumetric datasets spanning CT, MRI, PET, and 3D microscopy. From a single 2D point, bounding box, scribble, or lasso drawn on one slice, it outputs a full 3D mask without fine-tuning. This study compared zero-shot nnInteractive v2.1 against a domain-trained nnU-Net v2.8.1 baseline across six human platelet compartments, evaluating three questions: (1) whether a 2D bounding box plus two corrective clicks in nnInteractive reaches at least $85\%$ DSC on compact organelles and outperforms nnU-Net on identical objects; (2) whether $5\times$ axial resampling to isotropic voxels and click-free automatic seeding from nnU-Net improve or preserve accuracy; and (3) how strongly nnU-Net's segmentation errors on small dense granules bias measured organelle volume.

---

## 2. Materials and Methods

### 2.1 Study Design and Reporting Standards
This retrospective methodological benchmark is reported in accordance with the 2024 update of the Checklist for Artificial Intelligence in Medical Imaging (CLAIM 2024) [17]; the completed item-by-item checklist is supplied as Supporting Information (CLAIM 2024 Checklist). Expert manual annotations are referred to as the "reference standard," and three partitions of the acquisition are distinguished: the training subvolume (platelet-50), the spatially disjoint internal test subvolume (platelet-24), and the unlabeled remainder of the stack (platelet-full).

### 2.2 Dataset, Acquisition, and Reference Standard
All volumes were obtained from the public human platelet SBF-SEM dataset released by Guay et al. (Laboratory of Cellular Imaging and Macromolecular Biophysics, NIBIB, NIH, in collaboration with the University of Arkansas for Medical Sciences) [8]. Blood collection protocols received Institutional Review Board approval at the University of Arkansas for Medical Sciences with written informed consent from donors [8]. NIBIB reviewed the dataset, removed all personally identifiable or protected health information, and cleared it for public release. All three subvolumes analyzed here originate from one donor (Subject 1), and no slices were excluded.

Images were acquired on a Zeiss Sigma 3View SBF-SEM system as 16-bit grayscale TIFF stacks with $10\text{ nm}$ lateral pixel spacing ($XY$) and a $50\text{ nm}$ axial cutting step ($Z$), giving a voxel volume of $5000\text{ nm}^3$ ($5 \times 10^{-6}\text{ }\mu\text{m}^3$); full sample preparation details are described by Guay et al. [8]. Voxel-level reference labels (platelet-50-labels.tif and platelet-24-labels.tif) were created via tool-assisted manual segmentation in Amira by laboratory staff and iteratively reviewed and corrected by domain experts [8]. Labels define seven mutually exclusive classes: 0, background; 1, cell cytoplasm; 2, mitochondria; 3, $\alpha$-granules; 4, OCS; 5, dense granule vesicle; and 6, dense granule core. Whole $\delta$-dense granules were defined as the union of classes 5 and 6.

### 2.3 Data Partitions
Using 0-indexed coordinates in the Subject 1 volume [8], the training partition (platelet-50.tif) spans $50 \times 800 \times 800$ voxels ($2.5 \times 8.0 \times 8.0\text{ }\mu\text{m}$; $z$ 81–130, $y$ 1073–1872, $x$ 620–1419) and was used exclusively to train nnU-Net. The internal test partition (platelet-24.tif, the evaluation volume of Guay et al.) spans $24 \times 800 \times 800$ voxels ($1.2 \times 8.0 \times 8.0\text{ }\mu\text{m}$; $z$ 100–123, $y$ 200–999, $x$ 620–1419). Because platelet-24 and platelet-50 do not overlap along $y$, they are spatially disjoint, although both come from the same donor and imaging session. The full unlabeled acquisition (platelet-full.tif; $250 \times 2000 \times 2000$ voxels, $12.5 \times 20 \times 20\text{ }\mu\text{m}$, $2.52\text{ GB}$) was inspected qualitatively across three $50 \times 450 \times 450$-voxel crops streamed slice by slice with tifffile (Table 1).

### 2.4 Models, Prompt Simulation, and Algorithmic Enhancements
nnInteractive v2.1 is a residual-encoder 3D U-Net that takes a normalized float32 image tensor `(1, Z, Y, X)` together with previous-prediction and interaction channels, running with automatic zoom enabled (`do_autozoom=True`) [16]. The official pretrained checkpoint (`MIC-DKFZ/nnInteractive` v2.1, Hugging Face, `nninteractive` v2.8.2) was used without fine-tuning. To evaluate prompt sensitivity reproducibly as a proxy for a human operator, prompts were simulated from the reference standard: a 1-click prompt at the interior point farthest from the object boundary, a 2D bounding box on the axial slice with maximum cross-sectional area, and two corrective clicks placed at the centers of the largest remaining false-negative or false-positive regions.

On the single largest object of each class in platelet-24, four extensions to the baseline prompt protocol were tested. To address the $5:1$ axial anisotropy, a local crop around the object was upsampled $5\times$ along $Z$ via linear interpolation (`scipy.ndimage.zoom`, order 1) from $50\text{ nm}$ to isotropic $10\text{ nm}$ voxels, segmented, and projected back onto the native grid. To test click-free seeding, a 2D bounding box and interior point were extracted directly from the 3D connected component of the nnU-Net prediction overlapping the target object most strongly; here the reference standard only identified which object to score, while the prompt came solely from nnU-Net. An orthogonal dual-box prompt (axial $XY$ and coronal $XZ$) combined with a 3D centerline scribble was also evaluated. Finally, morphological topology rules (3D hole filling for compact organelles, dense-core-in-vesicle containment, and organelle-in-cell containment within the nnU-Net cell envelope) were applied to a pre-specified prediction (the isotropic result where available, and box plus two clicks otherwise).

For the supervised baseline, nnU-Net v2.8.1 was trained in its 3D full-resolution (`3d_fullres`) configuration (fold 0 only, `patch_size` $32 \times 256 \times 256$, operating on voxel-grid spacing `[1, 1, 1]`) on platelet-50 for 51 epochs on Apple Silicon using the Metal Performance Shaders (MPS) backend [11]. Because platelet-50 consists of one labeled volume, nnU-Net's internal validation split evaluated patches from that same volume; the checkpoint with the highest in-sample exponential-moving-average (EMA) pseudo-Dice (epoch 45) was retained, reserving platelet-24 as the sole spatially disjoint test volume. Inference used mirroring test-time augmentation (TTA). Small-component size thresholds (150 voxels for cytoplasm, 25 for mitochondria, 15 for $\alpha$-granules and OCS, 8 for dense granules, and 4 for dense cores) changed test DSC by at most $0.5$ percentage points. All experiments ran in Python 3.11 with PyTorch (`PYTORCH_ENABLE_MPS_FALLBACK=1`), nninteractive, tifffile, scikit-image, scipy, plotly, and streamlit.

To test whether automatic seeding scales across an entire test volume without reference labels or manual clicks, a whole-volume hybrid pipeline was implemented in which every 3D connected component predicted by nnU-Net above class size thresholds (8 voxels for whole dense granules, 4 for dense cores, 25 for mitochondria, and 15 for $\alpha$-granules) generated a 2D bounding box and interior point prompt (applied sequentially with prediction after each prompt) for nnInteractive v2.1. Each refined mask was filtered to retain components overlapping its seed, hole-filled, constrained to the nnU-Net cell envelope, and unioned into a full-volume prediction evaluated at both native and $5\times$ isotropic $Z$ resolution. Prompt-placement robustness was assessed over five Monte Carlo trials per object on the three largest objects of each compact organelle class in platelet-24, perturbing bounding-box edges independently by $\pm 10\%$ and $\pm 15\%$ of width and height (minimum $\pm 2$ px), shifting the prompted $Z$-slice by $\pm 1$ when the object spanned at least three slices, and jittering both corrective clicks by $\pm 3$ px ($30\text{ nm}$) in $XY$.

### 2.5 Evaluation Metrics and Statistical Analysis
Overlap accuracy was measured with the 3D Sørensen–Dice coefficient ($\text{DSC} = \frac{2|P \cap G|}{|P| + |G|}$) [18] and intersection-over-union ($\text{IoU} = \frac{|P \cap G|}{|P \cup G|}$). Whole-volume DSC and volume recovery (predicted divided by reference voxels) were compared directly between nnU-Net alone and the click-free hybrid pipeline across platelet-24. For per-object benchmarking, nnInteractive was first evaluated on the three largest objects per class in platelet-24 and the two largest in platelet-50 (using 3D distance-watershed splitting for touching cell bodies and $\alpha$-granules; summarized as maximum and mean $\pm$ population SD), and then expanded across all unsplit 3D connected-component compact organelles in platelet-24 above standard size thresholds without morphological closing ($n = 5$ whole dense granules, $n = 5$ dense cores, $n = 18$ mitochondria, and $n = 47$ $\alpha$-granules; $N = 75$ objects total), each paired against the best-overlapping 3D nnU-Net component. Because missed detections ($0\%$ DSC) skewed per-object nnU-Net distributions, both mean with 10,000-resample bootstrap 95% confidence intervals (CIs) and median with interquartile range (IQR) are reported alongside two-sided paired Wilcoxon signed-rank tests (`scipy.stats.wilcoxon`) [19] evaluated against a Bonferroni-adjusted threshold ($\alpha = 0.05 / 4 = 0.0125$).

Morphometric quantities included physical volume ($V = N_{\text{vox}} \times 5 \times 10^{-6}\text{ }\mu\text{m}^3$), Marching Cubes surface area ($A$) [20], and sphericity ($\Psi = \frac{\pi^{1/3}(6V)^{2/3}}{A}$). Reference-standard ultrastructure (Table 6) was summarized as organelle volume fraction (percentage of labeled cell volume) and 3D connected-component counts after morphological closing for mitochondria and dense granules (yielding 4 dense granules and 15 mitochondria in platelet-24, versus 5 and 18 without closing in Table 8); counts were not normalized per platelet because most platelets are truncated by subvolume boundaries.

---

## 3. Results

### 3.1 Volumetric Data Summary
Table 1 summarizes the dimensions, physical extents, and labeled cell volumes of the three SBF-SEM partitions from Subject 1 (`platelet-24.tif`: $42.1\text{ }\mu\text{m}^3$, $8{,}414{,}680$ cell voxels; `platelet-50.tif`: $102.3\text{ }\mu\text{m}^3$, $20{,}458{,}200$ cell voxels).

### 3.2 Segmentation Performance on the Internal Test Volume (platelet-24.tif)
During training on platelet-50, nnU-Net reached an in-sample training-volume EMA pseudo-Dice of $87.39\%$ at epoch 45, with high per-class fit across all six compartments ($96.8\%$ cytoplasm, $90.5\%$ mitochondria, $90.8\%$ $\alpha$-granules, $87.8\%$ OCS, $82.7\%$ dense granules, and $89.0\%$ dense cores). On the spatially disjoint test volume (platelet-24; Table 2), whole-volume DSC dropped markedly for small organelles: performance stayed high for cytoplasm ($92.0\%$) and OCS ($78.2\%$), moderate for $\alpha$-granules ($61.4\%$) and mitochondria ($58.1\%$), and low for whole dense granules ($42.6\%$) and dense cores ($52.3\%$), indicating a generalization gap from single-volume training rather than simple underfitting.

Per-object accuracy and 2D-box inference latency for nnInteractive v2.1 across the three largest objects of each class in platelet-24 are listed in Table 3, with representative 2D axial overlays across prompt regimes shown in Figure 1. A single 3D click produced variable overlap, whereas a 2D bounding box plus two corrective clicks raised mean DSC to $82.7\%$ for mitochondria, $88.2\%$ for $\alpha$-granules, $89.1\%$ for whole dense granules, and $82.6\%$ for dense cores, in $1.30\text{–}1.79\text{ s}$ per box on Apple Silicon. Mean OCS accuracy remained modest ($51.1\%$).

### 3.3 Direct Single-Object Comparison and Enhancements
Table 4 and Figure 3 compare nnU-Net and nnInteractive directly on the single largest object of each class in platelet-24 alongside the four enhancements, and Figure 2 shows the side-by-side 3D multi-organelle reconstruction of the central test subvolume. For nnU-Net, the compared mask was the 3D connected component overlapping the reference object most strongly; for the cell class, nnU-Net merged adjacent touching platelets, lowering single-object DSC to $24.1\%$. On compact organelles, nnInteractive v2.1 (box plus two clicks) outperformed nnU-Net on the mitochondrion ($89.9\%$ vs. $71.0\%$), $\alpha$-granule ($87.7\%$ vs. $81.5\%$), whole dense granule ($90.1\%$ vs. $50.5\%$), and dense core ($74.5\%$ vs. $60.8\%$), while nnU-Net remained substantially stronger on the OCS ($83.4\%$ vs. $52.6\%$).

Isotropic $5\times$ $Z$-resampling improved overlap for the mitochondrion (reaching $91.6\%$), $\alpha$-granule ($88.6\%$), whole dense granule ($90.9\%$), and dense core ($85.7\%$), while post-hoc topology rules produced no further change on those compact organelles. Seeding nnInteractive automatically from nnU-Net raised dense-granule DSC from $50.5\%$ to $90.7\%$, dense-core DSC from $60.8\%$ to $79.0\%$, and $\alpha$-granule DSC from $81.5\%$ to $87.2\%$ without clicks or reference labels, though it degraded performance on the mitochondrion ($51.0\%$) and cell ($13.1\%$).

### 3.4 Evaluation on platelet-50.tif
Because nnInteractive was never trained on platelet-50, zero-shot performance was also tested on the two largest objects of each class in that volume (Table 5). With a 2D box and two clicks, mean DSC reached $90.0\%$ for mitochondria, $92.4\%$ for $\alpha$-granules, $88.6\%$ for the OCS, $78.7\%$ for whole dense granules, and $86.2\%$ for dense cores.

### 3.5 Reference Ultrastructure and Volume Bias
Table 6 lists organelle volume fractions and 3D object counts in the reference standard for both labeled subvolumes. Across the full platelet-24 test volume (without morphological closing, minimum sizes 8 voxels for dense granules, 15 for $\alpha$-granules, and 25 for mitochondria), nnU-Net predicted 6 dense-granule components versus 5 in the reference. This seemingly accurate aggregate count masked two compounding errors: per-object overlap matching (Section 3.8) showed that nnU-Net overlapped only 2 of the 5 true reference dense granules (missing 3 completely while generating false-positive components elsewhere) and severely under-segmented the largest detected granule, yielding only $7{,}406$ predicted voxels against $25{,}009$ in the reference ($29.6\%$ volume recovery). Under the same connectivity rules, nnU-Net produced 70 $\alpha$-granule components versus 47 in the reference and 20 mitochondria versus 18.

### 3.6 Failure Analysis
Two opposite failure modes explain the performance gap between models (Figure 4). nnU-Net's low DSC on whole dense granules ($42.6\%$) resulted from both missed granules (3 of 5 reference objects missed completely) and heavy under-segmentation of detected granules (Figure 4A–C); removing small components changed test DSC by at most $0.5$ percentage points. nnInteractive had the opposite weakness on the OCS in platelet-24 (mean per-object DSC $51.1\%$ vs. $78.2\%$ whole-volume DSC for nnU-Net): because the OCS branches extensively across the cytoplasm, a local 2D box captures one branch while missing distant canaliculi or spilling into adjacent cytoplasm (Figure 4D–F). In platelet-50, where the two largest OCS objects were more compact, nnInteractive reached $88.6\%$.

### 3.7 Whole-Volume Automated Click-Free Hybrid Pipeline
Table 7 and Figure 5A compare nnU-Net alone against the click-free hybrid pipeline across the entire platelet-24 volume (zero reference labels used for prompting). Refining nnU-Net candidate seeds with nnInteractive v2.1 raised whole-volume dense-granule DSC from $42.6\%$ to $68.1\%$ (+25.5 percentage points) at native resolution, more than doubling volume recovery from $29.6\%$ ($7{,}406 / 25{,}009$ voxels) to $60.3\%$ ($15{,}086$ voxels) in $26.6\text{ s}$, and raised mitochondrial DSC from $58.1\%$ to $63.8\%$ (+5.7 pp, $114.5\%$ volume ratio in $89.4\text{ s}$). Using $5\times$ isotropic $Z$ resampling, dense-core DSC rose from $52.3\%$ to $70.9\%$ (+18.6 pp, $68.8\%$ volume recovery in $9.8\text{ s}$). On $\alpha$-granules, refining nnU-Net's 70 seeds lowered whole-volume DSC from $61.4\%$ to $50.0\text{–}50.6\%$ because false-positive and merged seeds were expanded to $146.3\text{–}162.6\%$ of reference volume.

### 3.8 Expanded All-Object Paired Evaluation
Evaluating every unsplit compact organelle object in platelet-24 ($N = 75$ objects total; Table 8, Figure 5B) confirmed that nnInteractive v2.1 (2D box plus two clicks) outperformed nnU-Net across all four compact classes. Differences remained highly significant after Bonferroni correction ($\alpha = 0.0125$) for mitochondria (median $88.0\%$ vs. $54.9\%$, Wilcoxon $p = 1.53 \times 10^{-5}$, $n = 18$) and $\alpha$-granules (median $81.5\%$ vs. $36.3\%$, $p = 1.79 \times 10^{-11}$, $n = 47$). On whole dense granules ($n = 5$) and dense cores ($n = 5$), nnInteractive beat nnU-Net on all five objects (medians $89.1\%$ and $74.5\%$ vs. $0.0\%$; nnU-Net missed three of five completely), reaching the minimum possible two-sided Wilcoxon $p$-value for $n = 5$ ($p = 0.0625$).

### 3.9 Prompt-Jitter Robustness
Under Monte Carlo prompt perturbations simulating human placement variability ($\pm 10\%$ and $\pm 15\%$ box-margin jitter, $\pm 1$ $Z$-slice shift, and $\pm 3$ px click jitter across five trials per object on the three largest unsplit components per class; Table 9, Figure 5C), nnInteractive v2.1 degraded by only $1.4\text{–}3.5$ percentage points on mitochondria and $0.1\text{–}1.3$ percentage points on whole dense granules. For $\alpha$-granules, the three largest unsplit components represent touching multi-granule clusters (49,523–93,811 voxels), explaining their lower clean baseline ($64.2\%$) compared with watershed-separated single granules in Table 3 ($88.2\%$). Tiny dense granule cores showed larger sensitivity ($6.1\text{–}8.7$ pp drop), reflecting that a $30\text{ nm}$ ($\pm 3$ px) click shift is substantial relative to core diameter.

---

## 4. Discussion

### 4.1 Principal Findings
With a 2D bounding box and two corrective clicks, zero-shot nnInteractive v2.1 segmented compact platelet organelles in $1.3\text{–}1.8\text{ s}$ per box on Apple Silicon with no EM fine-tuning. Across all 75 compact organelles in platelet-24, it outperformed single-fold nnU-Net v2.8.1 on mitochondria ($83.2\%$ vs. $45.0\%$, $p = 1.53 \times 10^{-5}$), $\alpha$-granules ($78.7\%$ vs. $39.6\%$, $p = 1.79 \times 10^{-11}$), whole dense granules ($86.7\%$ vs. $25.4\%$, winning all five objects), and dense cores ($76.0\%$ vs. $29.6\%$, winning all five objects). Relative to the pre-specified $85\%$ DSC target, nnInteractive v2.1 met the threshold across all whole dense granules ($86.7\%$ mean, $89.1\%$ median) and on the largest watershed-separated $\alpha$-granules ($88.2\%$), scoring $78.7\text{–}83.2\%$ when smaller and edge-cut organelles were included. Whereas Guay et al. [8] relied on task-specific 2D–3D neural network ensembles trained on platelet-50 to segment this evaluation volume, a general-purpose promptable 3D model achieved strong compact-organelle overlap out of the box. nnU-Net remained clearly superior for the branching OCS ($78.2\%$ whole-volume / $83.4\%$ single-object vs. $51.1\%$ / $52.6\%$) and whole-cell cytoplasm ($92.0\%$).

Extending the click-free hybrid workflow across the full test volume confirmed that class-selective nnInteractive v2.1 refinement rescues much of nnU-Net's rare-organelle error (+25.5 pp on whole dense granules, doubling volume recovery from $29.6\%$ to $60.3\%$; +18.6 pp on dense cores; +5.7 pp on mitochondria at native resolution). It also revealed a clear boundary condition: refining densely packed $\alpha$-granules from noisy supervised seeds lowers whole-volume DSC by expanding false-positive seeds. Under Monte Carlo jitter ($\pm 15\%$ box and $\pm 3$ px click noise), mitochondria and whole dense granule accuracy dropped by less than $1.5$ percentage points.

### 4.2 Methodological and Clinical Implications
Dense-granule count and volume are directly relevant when evaluating inherited platelet storage pool disorders [3–5]. These findings show that an automated network can report a plausible aggregate granule count (6 predicted vs. 5 reference) while missing three of five true granules and underestimating total dense-granule volume by roughly $70\%$. A practical path forward is a class-selective hybrid workflow: retain a supervised 3D network for the cell envelope, branching OCS, and dense $\alpha$-granule populations, and apply click-free or human-verified promptable refinement to rare electron-dense granules and mitochondria. Because no patient cohorts were analyzed, these findings do not support clinical diagnostic deployment.

### 4.3 Limitations
Several factors limit generalizability. All three volumes come from one donor and one SBF-SEM session (Subject 1 of Guay et al.), so training and test crops share sample preparation and contrast despite spatial disjointness. Although Monte Carlo jitter quantified sensitivity to coordinate noise, prompts were still generated algorithmically rather than placed by human microscopists. Only five dense granules and five dense cores were present in platelet-24, limiting statistical power for those two classes, and the single-object enhancement ablation (Table 4) used $n = 1$ per class. nnU-Net was trained as a single fold for 51 epochs on one small volume using voxel-grid spacing (`[1, 1, 1]`); although its epoch-45 in-sample pseudo-Dice had already reached $82.7\text{–}96.8\%$ across all six classes (pointing to single-volume data scarcity rather than simple underfitting), multi-donor training data, explicit $5:1$ anisotropic spacing metadata, or a five-fold residual-encoder ensemble [12] would likely improve supervised generalization. Finally, the $5\times$ axial anisotropy ($50\text{ nm}$ in $Z$ vs. $10\text{ nm}$ in $XY$) limits axial boundary precision compared with isotropic FIB-SEM.

### 4.4 Future Directions
Two recent tools merit consideration as next steps while keeping native 16-bit TIFF stacks for SBF-SEM. Training-free, text-prompted 3D pipelines such as RadContour [21] use frozen multimodal large language models to localize targets and trace keyframe outlines assembled deterministically into 3D masks; because such methods have been benchmarked only on macroscopic radiology (CT, MRI, and PET), their ability to distinguish nanoscale platelet organelles or branching OCS in grayscale SBF-SEM remains untested. Separately, if promptable 3D workflows are later extended from TIFF microscopy stacks to clinical DICOM volumes or DICOM whole-slide imaging, fast Rust-based toolkits with Python bindings such as dcmnorm [22] can support standardized parsing, normalization, and volumetric export without altering native EM storage.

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
21. Hamdi A, Hinojosa C. RadContour: Can Frozen Multimodal LLMs Segment 3D Medical Images? *arXiv*. 2026;2611.36109. https://arxiv.org/abs/2611.36109.
22. Klotzer J, Pambrun JF. dcmnorm: A CLI and SDK to normalize and generally work with DICOM, built in Rust (v0.26.0). GitHub. 2026. https://github.com/pohcee/dcmnorm.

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

**Table 3: nnInteractive v2.1 per-object DSC on platelet-24.tif (3 largest objects per class; maximum / mean $\pm$ SD)**

| Class | 1 click | 2D box | Box + 2 clicks | Mean latency, 2D box (s) |
| :--- | :---: | :---: | :---: | :---: |
| 1 Cell | 17.2 / $7.3 \pm 7.1$ | 83.2 / $77.4 \pm 4.1$ | 88.5 / $83.1 \pm 4.2$ | 14.07 |
| 2 Mitochondria | 50.0 / $41.2 \pm 6.4$ | 81.2 / $66.7 \pm 10.4$ | 89.9 / $82.7 \pm 6.0$ | 1.30 |
| 3 $\alpha$-granule | 84.5 / $70.7 \pm 9.8$ | 86.3 / $84.2 \pm 3.0$ | 90.1 / $88.2 \pm 1.4$ | 1.30 |
| 4 OCS | 26.1 / $20.2 \pm 4.9$ | 47.3 / $36.3 \pm 8.7$ | 62.7 / $51.1 \pm 10.1$ | 1.79 |
| 5 $\cup$ 6 Whole dense granule | 80.2 / $51.2 \pm 20.5$ | 91.1 / $87.8 \pm 3.0$ | 90.1 / $89.1 \pm 0.8$ | 1.31 |
| 6 Dense granule core | 85.7 / $73.1 \pm 13.8$ | 78.5 / $70.6 \pm 10.3$ | 88.8 / $82.6 \pm 6.0$ | 1.32 |

SD denotes the population standard deviation across the 3 evaluated objects (with 3D distance-watershed splitting for touching cells and $\alpha$-granules).

**Table 4: DSC on the largest object of each class in platelet-24.tif ($n = 1$ per class)**

| Class | nnU-Net | Box + 2 clicks | nnU-Net-seeded | Dual box + scribble | $5\times$ isotropic $Z$ (box / box + 2 clicks) | + topology |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 Cell | 24.1 % | 78.3 % | 13.1 % | 62.7 % | — | 78.3 % |
| 2 Mitochondrion | 71.0 % | 89.9 % | 51.0 % | 87.8 % | 71.7 % / 91.6 % | 91.6 % |
| 3 $\alpha$-granule | 81.5 % | 87.7 % | 87.2 % | 86.8 % | 84.6 % / 88.6 % | 88.6 % |
| 4 OCS | 83.4 % | 52.6 % | 48.2 % | 47.0 % | 48.2 % / 41.7 % | 41.6 % |
| 5 $\cup$ 6 Whole dense granule | 50.5 % | 90.1 % | 90.7 % | 90.3 % | 89.9 % / 90.9 % | 90.9 % |
| 6 Dense granule core | 60.8 % | 74.5 % | 79.0 % | 64.0 % | 59.5 % / 85.7 % | 85.7 % |

**Table 5: nnInteractive v2.1 per-object DSC on platelet-50.tif (2 largest objects per class; maximum / mean $\pm$ SD)**

| Class | 1 click | 2D box | Box + 2 clicks | Mean latency, 2D box (s) |
| :--- | :---: | :---: | :---: | :---: |
| 1 Cell | 6.6 / $4.6 \pm 2.0$ | 68.9 / $56.7 \pm 12.2$ | 78.6 / $61.8 \pm 16.8$ | 20.42 |
| 2 Mitochondria | 86.9 / $68.8 \pm 18.0$ | 89.2 / $87.9 \pm 1.3$ | 90.4 / $90.0 \pm 0.4$ | 2.07 |
| 3 $\alpha$-granule | 92.8 / $89.6 \pm 3.2$ | 90.7 / $90.7 \pm 0.0$ | 92.6 / $92.4 \pm 0.2$ | 1.35 |
| 4 OCS | 86.1 / $69.2 \pm 16.8$ | 87.0 / $73.7 \pm 13.2$ | 89.4 / $88.6 \pm 0.8$ | 1.34 |
| 5 $\cup$ 6 Whole dense granule | 60.7 / $50.1 \pm 10.6$ | 74.4 / $73.5 \pm 0.9$ | 80.2 / $78.7 \pm 1.5$ | 1.31 |
| 6 Dense granule core | 88.6 / $83.4 \pm 5.2$ | 87.7 / $85.3 \pm 2.5$ | 87.9 / $86.2 \pm 1.7$ | 1.27 |

**Table 6: Organelle volume fractions (% of labeled cell volume) and 3D object counts in the reference standard**

| Compartment | platelet-24 volume fraction | platelet-24 objects | platelet-50 volume fraction | platelet-50 objects |
| :--- | :---: | :---: | :---: | :---: |
| $\alpha$-granules (class 3) | 5.37 % | 47 | 7.27 % | 132 |
| Whole dense granules (5 $\cup$ 6) | 0.30 % | 4 | 0.44 % | 23 |
| Dense cores (class 6) | 0.06 % | 4 | 0.07 % | 16 |
| Mitochondria (class 2) | 2.53 % | 15 | 0.96 % | 21 |
| OCS (class 4) | 4.40 % | — | 4.87 % | — |
| Cytoplasm (class 1) | 87.41 % | — | 86.46 % | — |

Object counts in Table 6 use 3D connectivity with minimum sizes of 350 voxels for mitochondria (after closing), 45 for $\alpha$-granules, 15 for whole dense granules (after closing), and 4 for dense cores. Counts include platelets truncated by subvolume boundaries and are not per platelet.

**Table 7: Whole-volume DSC and volume recovery on platelet-24.tif: nnU-Net alone vs. click-free hybrid pipeline (zero reference labels)**

| Class (nnU-Net seeds) | nnU-Net DSC (Vol %) | Hybrid native DSC (Vol %) | Hybrid $5\times$ iso $Z$ DSC (Vol %) | Best gain |
| :--- | :---: | :---: | :---: | :---: |
| Whole dense granules (6) | 42.6 % (29.6 %) | **68.1 % (60.3 %)** | 60.8 % (49.8 %) | +25.5 pp |
| Dense granule cores (3) | 52.3 % (41.0 %) | 64.9 % (98.4 %) | **70.9 % (68.8 %)** | +18.6 pp |
| Mitochondria (20) | 58.1 % (83.7 %) | **63.8 % (114.5 %)** | 62.1 % (103.6 %) | +5.7 pp |
| $\alpha$-granules (70) | **61.4 % (108.8 %)** | 50.6 % (162.6 %) | 50.0 % (146.3 %) | −10.8 pp |

**Table 8: Paired per-object DSC across all unsplit compact organelles in platelet-24.tif ($N = 75$ objects)**

| Class | $n$ | nnU-Net mean (95% CI) | nnU-Net median (IQR) | nnInteractive mean (95% CI) | nnInteractive median (IQR) | Wilcoxon $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Whole dense granules | 5 | 25.4 % (0.0–56.0 %) | 0.0 % (0.0–50.5 %) | **86.7 % (81.2–90.1 %)** | **89.1 % (88.2–90.1 %)** | 0.0625 |
| Dense granule cores | 5 | 29.6 % (0.0–64.6 %) | 0.0 % (0.0–60.8 %) | **76.0 % (67.6–84.5 %)** | **74.5 % (71.5–84.6 %)** | 0.0625 |
| Mitochondria | 18 | 45.0 % (29.0–60.8 %) | 54.9 % (1.2–69.9 %) | **83.2 % (74.7–88.5 %)** | **88.0 % (83.4–89.7 %)** | $1.53 \times 10^{-5}$ |
| $\alpha$-granules | 47 | 39.6 % (29.3–50.1 %) | 36.3 % (0.0–77.7 %) | **78.7 % (74.8–82.2 %)** | **81.5 % (74.1–88.2 %)** | $1.79 \times 10^{-11}$ |

**Table 9: Monte Carlo prompt-jitter robustness on the three largest unsplit objects per compact organelle class (5 trials per object; mean $\pm$ SD DSC)**

| Class | Clean box+2 | $\pm 10\%$ jitter ($\Delta$) | $\pm 15\%$ jitter ($\Delta$) |
| :--- | :---: | :---: | :---: |
| Mitochondria | 87.3 % | $83.8 \pm 8.2\%$ (−3.5 pp) | $85.9 \pm 3.8\%$ (−1.4 pp) |
| Whole dense granules | 89.1 % | $89.1 \pm 2.0\%$ (−0.1 pp) | $87.8 \pm 3.1\%$ (−1.3 pp) |
| $\alpha$-granules (unsplit clusters) | 64.2 % | $58.3 \pm 12.8\%$ (−5.8 pp) | $55.5 \pm 16.9\%$ (−8.7 pp) |
| Dense granule cores | 82.6 % | $73.9 \pm 14.1\%$ (−8.7 pp) | $76.5 \pm 9.2\%$ (−6.1 pp) |

---

## Figures

![Figure 1: 2D axial SBF-SEM slice overlay comparison on platelet-24.tif](figures/Figure1_2D_Overlay_Clean.png)

**Figure 1:** Axial SBF-SEM slice overlay comparison on the unseen test volume (platelet-24.tif, Class 2: mitochondrion, $Z$-slice 10; scale bar = $500\text{ nm}$). **(A)** Original grayscale SBF-SEM slice with the cyan 2D bounding box and red point prompt. **(B)** Expert reference standard. **(C–E)** nnInteractive v2.1 predictions (lime-green reference contour) for a single 3D click (global 3D DSC $50.0\%$), 2D bounding box ($81.2\%$), and 2D bounding box plus two corrective clicks ($89.9\%$).

![Figure 2: 3D volumetric multi-organelle reconstruction of platelet-24.tif](figures/Figure2_3D_Reconstruction_Clean.png)

**Figure 2:** Side-by-side physical-scale 3D surface-mesh reconstructions of human platelet organelles in the central subvolume of platelet-24.tif ($Y$: 250–600, $X$: 200–550; micrometer axes). **(A)** Expert reference standard (platelet-24-labels.tif). **(B)** Combined hybrid segmentation (nnU-Net cytoplasm, OCS, and $\alpha$-granules with click-free nnInteractive refinements for mitochondria, whole dense granules, and dense cores).

![Figure 3: Quantitative 3D dataset benchmark and same-object DSC comparison](figures/Figure3_Benchmark_Clean.png)

**Figure 3:** Quantitative benchmark summary across all six platelet compartments on platelet-24.tif. **(A)** nnInteractive v2.1 prompt ablation across the three largest objects per class (Table 3). **(B)** Direct head-to-head comparison on the single largest object of each class (nnU-Net v2.8.1 vs. nnInteractive v2.1 box + 2 clicks; Table 4), highlighting nnInteractive's advantage on compact organelles versus nnU-Net's advantage on the branching OCS.

![Figure 4: Physical-scale 3D surface-mesh error comparison on dense granule and OCS](figures/Figure5_3D_Comparison_Clean.png)

**Figure 4:** Physical-scale 3D surface-mesh comparison (micrometer axes; green: true positive, red: false positive, blue: false negative) contrasting the two opposite failure modes on platelet-24.tif. **(A–C)** Largest whole $\delta$-dense granule (Class 5): nnU-Net v2.8.1 ($50.5\%$ DSC) severely under-segments volume ($0.0193$ vs. $0.0553\text{ }\mu\text{m}^3$, dominated by blue false negatives), whereas nnInteractive v2.1 ($90.9\%$ DSC) closely recovers true volume ($0.0486\text{ }\mu\text{m}^3$). **(D–F)** Largest open canalicular system (OCS, Class 4) component: nnU-Net v2.8.1 ($83.4\%$ DSC) faithfully preserves the branching volume ($0.2561$ vs. $0.2759\text{ }\mu\text{m}^3$), whereas nnInteractive v2.1 ($52.6\%$ DSC) over-segments surrounding cytoplasm ($0.3568\text{ }\mu\text{m}^3$, large red false-positive region).

![Figure 5: Whole-volume click-free hybrid, all-object paired statistics, and prompt-jitter robustness](figures/Figure6_Hybrid_Stats_Jitter.png)

**Figure 5:** Quantitative summary of extended validation experiments on platelet-24.tif (Tables 7–9). **(A)** Whole-volume 3D DSC for nnU-Net v2.8.1 alone versus the click-free automated hybrid pipeline (native and $5\times$ isotropic $Z$) using zero reference labels. **(B)** Paired per-object DSC distributions across all $N = 75$ compact organelles with two-sided Wilcoxon signed-rank $p$-values (`***` denotes $p < 0.001$, Bonferroni threshold $\alpha = 0.0125$). **(C)** Monte Carlo prompt-jitter robustness across five trials per object under $\pm 10\%$ and $\pm 15\%$ bounding-box margin jitter and $\pm 3$ px click noise.
