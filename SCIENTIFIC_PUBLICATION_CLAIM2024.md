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

**Purpose:** Three-dimensional (3D) segmentation of platelet organelles in serial block-face scanning electron microscopy (SBF-SEM) is slow to perform manually, and task-specific networks trained on a single small labeled volume often generalize poorly to small electron-dense structures. In this retrospective methodological study, we compared a zero-shot promptable 3D foundation model (nnInteractive v1.0, without fine-tuning) against a supervised 3D baseline (nnU-Net v2.8.1) across six human platelet compartments.

**Materials and Methods:** We analyzed the publicly available human platelet SBF-SEM dataset of Guay et al. (NIBIB, NIH; Subject 1: $250 \times 2000 \times 2000$ voxels, $10\text{ nm}$ lateral resolution and $50\text{ nm}$ axial step, $12.5 \times 20 \times 20\text{ }\mu\text{m}$). nnU-Net was trained on a labeled $50 \times 800 \times 800$ subvolume (platelet-50) and evaluated on a spatially disjoint labeled $24 \times 800 \times 800$ subvolume (platelet-24). nnInteractive was prompted with a single 3D point, a single 2D bounding box, or a 2D box plus two corrective clicks—all simulated from the expert reference labels—on the three largest objects of each class. On the largest object per class, we additionally evaluated $5\times$ axial resampling to isotropic $10\text{ nm}$ voxels, orthogonal dual boxes with a 3D scribble, an automatic nnU-Net-seeded prompt, and morphological topology rules. Overlap accuracy was quantified with the 3D Sørensen–Dice coefficient (DSC).

**Results:** Over the entire test volume, nnU-Net achieved a DSC of $92.0\%$ for the cell cytoplasm, $58.1\%$ for mitochondria, $61.4\%$ for $\alpha$-granules, $78.2\%$ for the open canalicular system (OCS), $42.6\%$ for whole $\delta$-dense granules, and $52.3\%$ for dense cores. Evaluated per object, nnInteractive prompted with a 2D box plus two clicks reached mean DSC values of $79.9\%$ for mitochondria, $85.1\%$ for $\alpha$-granules, $88.8\%$ for whole dense granules, and $84.5\%$ for dense cores, but only $42.7\%$ for the OCS. On identical single objects, nnU-Net versus nnInteractive (box plus two clicks) scored $71.0\%$ versus $86.7\%$ on a mitochondrion, $50.5\%$ versus $90.7\%$ on a dense granule, and $83.4\%$ versus $43.4\%$ on the OCS. When seeded automatically from the nnU-Net prediction without manual clicks, nnInteractive reached $88.1\%$ on the dense granule. Across the test volume, nnU-Net detected dense granules reliably in count (6 objects versus 5 in the reference) but recovered only about $30\%$ of their volume.

**Conclusion:** With minimal user interaction, a pretrained promptable 3D foundation model segments compact platelet organelles more accurately than a supervised network trained on a single small subvolume, whereas the supervised model remains superior for the branching OCS and whole-cell envelope. Because these findings derive from one donor volume, simulated prompts, and a small number of objects per class, they represent a methodological benchmark and do not support clinical diagnostic use.

**Keywords:** serial block-face scanning electron microscopy; human platelets; 3D segmentation; promptable foundation models; nnInteractive; nnU-Net; ultrastructural morphometry

---

## 1. Introduction

Blood platelets are anucleate discoid cell fragments derived from bone-marrow megakaryocytes whose hemostatic activity relies on specialized intracellular compartments: $\alpha$-granules (storing von Willebrand factor, fibrinogen, and P-selectin), $\delta$-dense granules (containing an electron-dense core of calcium, polyphosphate, serotonin, and ADP), mitochondria, and the open canalicular system (OCS), a surface-connected network of membrane invaginations [1, 2]. Ultrastructural electron microscopy of these compartments plays an established role in characterizing inherited platelet disorders, including $\delta$-storage pool deficiency, Hermansky–Pudlak syndrome, Chediak–Higashi syndrome, and gray platelet syndrome [2, 3]. While conventional transmission electron microscopy samples thin two-dimensional sections, volume electron microscopy techniques such as serial block-face scanning electron microscopy (SBF-SEM) capture intact platelets across three dimensions [1, 4].

Volumetric SBF-SEM comes with a steep annotation cost. A single acquisition of $250 \times 2000 \times 2000$ voxels contains $10^9$ voxels, and manual 3D segmentation of 30 platelets required two annotators working for nine months in the benchmark study by Guay et al. [4]. Task-specific 3D convolutional architectures such as nnU-Net [5] can be trained on smaller labeled crops, yet rare or small electron-dense organelles such as $\delta$-dense granules remain difficult to delineate accurately when training data are scarce.

More recently, Isensee et al. [6] introduced nnInteractive (v1.0), a promptable 3D foundation model pretrained across more than 120 public volumetric datasets spanning CT, MRI, PET, and 3D microscopy. Given a 2D point, bounding box, scribble, or lasso drawn on a single slice, the network predicts a full 3D mask without domain-specific fine-tuning. In this study, we compared the 3D segmentation accuracy and inference latency of zero-shot nnInteractive v1.0 against a domain-trained nnU-Net v2.8.1 baseline across six platelet compartments. Specifically, we tested whether: (1) a 2D bounding box plus two corrective clicks in nnInteractive reaches a DSC of at least $85\%$ on compact organelles (mitochondria, $\alpha$-granules, whole dense granules, and dense cores) and outperforms nnU-Net on the same objects; (2) $5\times$ axial resampling to isotropic voxels and automatic prompts seeded from nnU-Net improve or preserve segmentation accuracy; and (3) segmentation errors made by nnU-Net on small dense granules introduce substantial bias into measured organelle volume.

---

## 2. Materials and Methods

### 2.1 Study Design and Reporting Standards
This retrospective methodological benchmark is reported in accordance with the 2024 update of the Checklist for Artificial Intelligence in Medical Imaging (CLAIM 2024) [7]; the completed item-by-item checklist is provided as Supplementary Material (`CLAIM_2024_CHECKLIST.md`). Throughout the manuscript, we refer to the expert manual annotations as the "reference standard" and distinguish three partitions of the acquisition: the training subvolume (platelet-50), the spatially disjoint internal test subvolume (platelet-24), and the unlabeled remainder of the stack (platelet-full).

### 2.2 Dataset, Acquisition, and Reference Standard
All volumes were obtained from the public human platelet SBF-SEM dataset released by Guay et al. (Laboratory of Cellular Imaging and Macromolecular Biophysics, NIBIB, NIH, in collaboration with the University of Arkansas for Medical Sciences) [4]. Blood collection protocols were approved by the Institutional Review Board of the University of Arkansas for Medical Sciences with written informed consent from donors [4]. The dataset was reviewed by NIBIB, stripped of all personally identifiable or protected health information, and cleared for public release. All three subvolumes analyzed here originate from a single donor (Subject 1), and no slices were excluded.

Images were acquired on a Zeiss Sigma 3View SBF-SEM system as 16-bit grayscale TIFF stacks with a lateral pixel size of $10\text{ nm}$ ($XY$) and an axial cutting step of $50\text{ nm}$ ($Z$), corresponding to a voxel volume of $5000\text{ nm}^3$ ($5 \times 10^{-6}\text{ }\mu\text{m}^3$); full sample preparation details are reported in Guay et al. [4]. Voxel-level reference labels (platelet-50-labels.tif and platelet-24-labels.tif) were produced via tool-assisted manual segmentation in Amira by laboratory staff and iteratively reviewed and corrected by domain experts until quality criteria were met [4]. Labels comprise seven mutually exclusive classes: 0, background; 1, cell cytoplasm; 2, mitochondria; 3, $\alpha$-granules; 4, OCS; 5, dense granule vesicle; and 6, dense granule core. Whole $\delta$-dense granules were defined as the union of classes 5 and 6.

### 2.3 Data Partitions
Coordinates below are 0-indexed within the Subject 1 volume [4]. The training partition (platelet-50.tif) spans $50 \times 800 \times 800$ voxels ($2.5 \times 8.0 \times 8.0\text{ }\mu\text{m}$; $z$ 81–130, $y$ 1073–1872, $x$ 620–1419) and was used exclusively to train nnU-Net. The internal test partition (platelet-24.tif, corresponding to the evaluation volume of Guay et al.) spans $24 \times 800 \times 800$ voxels ($1.2 \times 8.0 \times 8.0\text{ }\mu\text{m}$; $z$ 100–123, $y$ 200–999, $x$ 620–1419). Because platelet-24 and platelet-50 do not overlap along $y$, they are spatially disjoint, though they come from the same donor and imaging session. The full unlabeled acquisition (platelet-full.tif; $250 \times 2000 \times 2000$ voxels, $12.5 \times 20 \times 20\text{ }\mu\text{m}$, $2.52\text{ GB}$) was inspected qualitatively across three $50 \times 450 \times 450$-voxel crops streamed slice by slice using tifffile.

### 2.4 Models, Prompt Simulation, and Algorithmic Enhancements
nnInteractive v1.0 is a residual-encoder 3D U-Net that ingests the normalized float32 image tensor `(1, Z, Y, X)` together with previous-prediction and interaction channels, running with automatic zoom enabled (`do_autozoom=True`) [6]. We used the official pretrained checkpoint (`MIC-DKFZ/nnInteractive` v1.0 from Hugging Face) without fine-tuning. To evaluate prompt sensitivity reproducibly as a stand-in for a human annotator, prompts were simulated from the reference standard: a single-click prompt was placed at the interior point farthest from the object boundary; a 2D bounding box was drawn on the axial slice with the largest cross-sectional area; and two corrective clicks were placed at the centers of the largest remaining false-negative or false-positive error regions.

On the single largest object of each class in platelet-24, we tested four extensions to the baseline prompt protocol. First, to address the $5:1$ axial anisotropy, a local crop around the object was upsampled $5\times$ along $Z$ by linear interpolation (`scipy.ndimage.zoom`, order 1) from $50\text{ nm}$ to isotropic $10\text{ nm}$ voxels, segmented, and projected back onto the native grid. Second, to test click-free seeding, we extracted a 2D bounding box and an interior point directly from the 3D connected component of the nnU-Net prediction with the greatest overlap with the target object; here the reference standard only identified which object to score, while the prompt itself came solely from nnU-Net. Third, we supplied an orthogonal dual-box prompt (axial $XY$ and coronal $XZ$) combined with a 3D centerline scribble. Fourth, we applied morphological topology rules—3D hole filling for compact organelles, containment of dense cores within dense-granule vesicles, and containment of all organelles within the nnU-Net-predicted whole-cell envelope—to a pre-specified prediction (the isotropic result where available, and box plus two clicks otherwise).

For the supervised baseline, we trained nnU-Net v2.8.1 in its 3D full-resolution (`3d_fullres`) configuration (fold 0 only) on platelet-50 for 51 epochs on Apple Silicon using the Metal Performance Shaders (MPS) backend, retaining the checkpoint with the highest exponential-moving-average (EMA) pseudo-Dice (epoch 45). Test-time inference used mirroring test-time augmentation (TTA). Post-processing size thresholds to remove tiny fragments (150 voxels for cell cytoplasm, 25 for mitochondria, 15 for $\alpha$-granules and OCS, 8 for dense granules, and 4 for dense cores) altered test DSC by at most $0.5$ percentage points. All experiments ran in Python 3.11 with PyTorch (`PYTORCH_ENABLE_MPS_FALLBACK=1`), nninteractive, tifffile, scikit-image, scipy, plotly, and streamlit.

### 2.5 Evaluation Metrics and Analysis
Segmentation accuracy was measured using the 3D Sørensen–Dice coefficient, $\text{DSC} = \frac{2|P \cap G|}{|P| + |G|}$, and the intersection-over-union, $\text{IoU} = \frac{|P \cap G|}{|P \cup G|}$. For nnU-Net, metrics were computed per class across the entire test volume. For nnInteractive, metrics were computed per object on the three largest objects of each class in platelet-24 and the two largest in platelet-50, summarized as maximum and mean $\pm$ population standard deviation (SD). Because whole-volume and per-object DSC are not directly interchangeable, head-to-head model comparisons were restricted to identical single objects.

Morphometric quantities included physical volume ($V = N_{\text{vox}} \times 5 \times 10^{-6}\text{ }\mu\text{m}^3$), Marching Cubes surface area ($A$), and sphericity ($\Psi = \frac{\pi^{1/3}(6V)^{2/3}}{A}$). Reference-standard ultrastructure was summarized as organelle volume fraction (percentage of labeled cell volume) and 3D connected-component counts in each subvolume; counts were not normalized per platelet because most platelets are truncated by subvolume boundaries. Given the small number of evaluated objects per class (2–3 per class for nnInteractive and 1 per class for enhancements), no inferential hypothesis tests or confidence intervals were computed.

---

## 3. Results

### 3.1 Volumetric Data Summary
Table 1 summarizes the dimensions, physical extents, and labeled cell volumes of the three SBF-SEM partitions from Subject 1.

**Table 1: Evaluated SBF-SEM partitions (Subject 1, single donor)**

| Partition | Voxels ($Z \times Y \times X$) | Physical size ($\mu\text{m}$) | Labeled cell volume | Reference standard |
| :--- | :---: | :---: | :---: | :--- |
| **platelet-24.tif (test)** | $24 \times 800 \times 800$ | $1.2 \times 8.0 \times 8.0$ | $42.1\text{ }\mu\text{m}^3$ ($8{,}414{,}680$ voxels) | 6 classes |
| **platelet-50.tif (training)** | $50 \times 800 \times 800$ | $2.5 \times 8.0 \times 8.0$ | $102.3\text{ }\mu\text{m}^3$ ($20{,}458{,}200$ voxels) | 6 classes |
| **platelet-full.tif** | $250 \times 2000 \times 2000$ | $12.5 \times 20 \times 20$ | — | Only inside the two subvolumes |

### 3.2 Segmentation Performance on the Internal Test Volume (platelet-24.tif)
During training on platelet-50, nnU-Net reached an internal validation EMA pseudo-Dice of $87.39\%$. On the disjoint test volume (platelet-24), whole-volume DSC values are listed in Table 2. Performance was highest for cell cytoplasm ($92.0\%$) and the OCS ($78.2\%$), moderate for $\alpha$-granules ($61.4\%$) and mitochondria ($58.1\%$), and lowest for whole dense granules ($42.6\%$) and dense cores ($52.3\%$).

**Table 2: nnU-Net v2.8.1 whole-volume performance on platelet-24.tif (with TTA)**

| Class | DSC |
| :--- | :---: |
| 1 Cell / cytoplasm | 92.0 % |
| 2 Mitochondria | 58.1 % |
| 3 $\alpha$-granules | 61.4 % |
| 4 OCS | 78.2 % |
| 5 $\cup$ 6 Whole dense granules | 42.6 % |
| 6 Dense granule core | 52.3 % |

Per-object accuracy and 2D-box inference latency for nnInteractive v1.0 across the three largest objects of each class in platelet-24 are presented in Table 3, and representative 2D axial overlays across prompt regimes are shown in Figure 1. A single 3D click produced variable overlap, whereas adding a 2D bounding box and two corrective clicks raised mean DSC to $79.9\%$ for mitochondria, $85.1\%$ for $\alpha$-granules, $88.8\%$ for whole dense granules, and $84.5\%$ for dense cores, with mean 2D-box inference times of $1.38\text{–}2.25\text{ s}$ per organelle on Apple Silicon. In contrast, mean OCS accuracy remained low ($42.7\%$).

![Figure 1: 2D axial SBF-SEM slice overlay comparison on platelet-24.tif](figures/Figure1_2D_Overlay.png)

**Figure 1:** Axial SBF-SEM slice overlay comparison on the unseen test volume (`platelet-24.tif`, Class 2: mitochondrion, $Z$-slice 10). From left to right: original grayscale SBF-SEM slice with the cyan 2D bounding box and red point prompt, expert reference standard, nnInteractive v1.0 with a single 3D click (global 3D DSC $50.4\%$), 2D bounding box ($83.7\%$), and 2D bounding box plus two corrective clicks ($86.7\%$).

**Table 3: nnInteractive v1.0 per-object DSC on platelet-24.tif (3 largest objects per class; maximum / mean $\pm$ SD)**

| Class | 1 click | 2D box | Box + 2 clicks | Mean latency, 2D box (s) |
| :--- | :---: | :---: | :---: | :---: |
| 1 Cell | 21.0 / $8.1 \pm 9.2$ | 82.2 / $76.5 \pm 4.1$ | 88.0 / $80.9 \pm 5.0$ | 15.90 |
| 2 Mitochondria | 50.4 / $41.5 \pm 6.3$ | 83.7 / $67.5 \pm 12.1$ | 86.7 / $79.9 \pm 5.4$ | 1.38 |
| 3 $\alpha$-granule | 82.0 / $66.9 \pm 10.8$ | 82.3 / $72.6 \pm 13.3$ | 86.5 / $85.1 \pm 2.0$ | 1.39 |
| 4 OCS | 28.3 / $21.6 \pm 5.0$ | 38.8 / $30.6 \pm 6.5$ | 49.6 / $42.7 \pm 5.9$ | 2.08 |
| 5 $\cup$ 6 Whole dense granule | 68.8 / $47.7 \pm 16.0$ | 87.1 / $84.0 \pm 2.2$ | 90.7 / $88.8 \pm 1.5$ | 1.58 |
| 6 Dense granule core | 81.6 / $73.9 \pm 8.0$ | 77.5 / $72.5 \pm 3.9$ | 87.6 / $84.5 \pm 3.5$ | 2.25 |

SD denotes the population standard deviation across the 3 evaluated objects.

### 3.3 Direct Single-Object Comparison and Enhancements
Table 4 and Figure 4 compare nnU-Net and nnInteractive directly on the single largest object of each class in platelet-24, alongside the four algorithmic enhancements, and Figure 2 shows the side-by-side 3D volumetric multi-organelle reconstruction of the test subvolume. For nnU-Net, the compared mask was the 3D connected component overlapping the reference object most strongly; for the cell class, nnU-Net merged adjacent touching platelets, reducing single-object DSC to $24.1\%$. On compact organelles, nnInteractive (box plus two clicks) outperformed nnU-Net on the mitochondrion ($86.7\%$ vs. $71.0\%$), $\alpha$-granule ($86.5\%$ vs. $81.5\%$), whole dense granule ($90.7\%$ vs. $50.5\%$), and dense core ($87.6\%$ vs. $60.8\%$), whereas nnU-Net remained substantially stronger on the OCS ($83.4\%$ vs. $43.4\%$).

![Figure 2: 3D volumetric multi-organelle reconstruction of platelet-24.tif](figures/Figure2_3D_Reconstruction.png)

**Figure 2:** Side-by-side 3D surface mesh reconstructions of human platelet organelles in the central subvolume of `platelet-24.tif` ($Y$: 250–600, $X$: 200–550; physical scale in nanometers). Left: expert reference standard (`platelet-24-labels.tif`). Right: combined segmentation (`nnU-Net` whole-volume cytoplasm/OCS with `nnInteractive` box-plus-two-clicks organelle refinements) depicting cytoplasm (translucent blue), mitochondria (green), $\alpha$-granules (gold), OCS (purple), and $\delta$-dense granules and cores (orange/red).

**Table 4: DSC on the largest object of each class in platelet-24.tif ($n = 1$ per class)**

| Class | nnU-Net | Box + 2 clicks | nnU-Net-seeded | Dual box + scribble | $5\times$ isotropic $Z$ (box / box + 2 clicks) | + topology |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 Cell | 24.1 % | 78.3 % | 29.0 % | 74.6 % | — | 77.9 % |
| 2 Mitochondrion | 71.0 % | 86.7 % | 49.6 % | 85.2 % | 90.7 % / 91.9 % | 91.9 % |
| 3 $\alpha$-granule | 81.5 % | 86.5 % | 84.1 % | 86.0 % | 85.9 % / 87.2 % | 87.2 % |
| 4 OCS | 83.4 % | 43.4 % | 45.2 % | 42.6 % | 36.3 % / 38.2 % | 38.2 % |
| 5 $\cup$ 6 Whole dense granule | 50.5 % | 90.7 % | 88.1 % | 91.0 % | 92.0 % / 91.9 % | 91.9 % |
| 6 Dense granule core | 60.8 % | 87.6 % | 84.6 % | 79.4 % | 54.2 % / 84.3 % | 84.3 % |

Isotropic $5\times$ $Z$-resampling improved overlap for the mitochondrion (reaching $91.9\%$) and the whole dense granule ($92.0\%$ with a box alone), while post-hoc topology rules produced no further change on those organelle predictions. Seeding nnInteractive automatically from the nnU-Net output raised dense-granule DSC from $50.5\%$ to $88.1\%$ and dense-core DSC from $60.8\%$ to $84.6\%$ without manual clicks or reference labels, though it degraded performance on the mitochondrion ($49.6\%$) and cell ($29.0\%$).

![Figure 4: Quantitative 3D dataset benchmark and same-object DSC comparison](figures/Figure4_Benchmark_Comparison.png)

**Figure 4:** Quantitative benchmark summary across all six platelet compartments on `platelet-24.tif`, pairing the full-volume nnU-Net v2.8.1 and per-object nnInteractive v1.0 DSC table with the direct same-object grouped bar comparison (`nnU-Net` vs. `nnInteractive` 2D box + 2 clicks).

### 3.4 Evaluation on platelet-50.tif
Because nnInteractive was not trained on platelet-50, we also tested its zero-shot performance on the two largest objects of each class in that volume (Table 5). With a 2D box and two clicks, mean DSC reached $90.9\%$ for both mitochondria and $\alpha$-granules, $87.4\%$ for the OCS, $74.0\%$ for whole dense granules, and $83.9\%$ for dense cores.

**Table 5: nnInteractive v1.0 per-object DSC on platelet-50.tif (2 largest objects per class; maximum / mean $\pm$ SD)**

| Class | 1 click | 2D box | Box + 2 clicks | Mean latency, 2D box (s) |
| :--- | :---: | :---: | :---: | :---: |
| 1 Cell | 2.6 / $1.3 \pm 1.2$ | 74.6 / $60.5 \pm 14.0$ | 82.2 / $66.4 \pm 15.8$ | 21.37 |
| 2 Mitochondria | 89.1 / $70.7 \pm 18.5$ | 89.7 / $88.4 \pm 1.3$ | 91.8 / $90.9 \pm 0.9$ | 2.22 |
| 3 $\alpha$-granule | 89.8 / $88.2 \pm 1.6$ | 88.9 / $87.0 \pm 1.8$ | 92.0 / $90.9 \pm 1.1$ | 1.46 |
| 4 OCS | 85.7 / $55.6 \pm 30.1$ | 86.8 / $68.2 \pm 18.6$ | 88.9 / $87.4 \pm 1.5$ | 1.40 |
| 5 $\cup$ 6 Whole dense granule | 64.5 / $52.8 \pm 11.8$ | 75.9 / $74.5 \pm 1.5$ | 80.4 / $74.0 \pm 6.4$ | 1.40 |
| 6 Dense granule core | 82.1 / $68.1 \pm 14.0$ | 84.7 / $76.5 \pm 8.2$ | 87.7 / $83.9 \pm 3.8$ | 1.42 |

### 3.5 Reference Ultrastructure and Volume Bias
Table 6 summarizes the organelle volume fractions and 3D object counts in the reference standard for both labeled subvolumes. Across the full platelet-24 test volume, nnU-Net detected 6 dense-granule components compared with 5 in the reference (evaluated without morphological closing, using minimum sizes of 8 voxels for dense granules, 15 for $\alpha$-granules, and 25 for mitochondria). Despite this close object count, nnU-Net predicted only $7{,}406$ dense-granule voxels against $25{,}009$ in the reference—recovering roughly $30\%$ of the true dense-granule volume. Under the same connectivity criteria, nnU-Net produced 70 $\alpha$-granule components versus 47 in the reference (reflecting split or merged granules) and 20 mitochondria versus 18.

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

### 3.6 Failure Analysis
Two contrasting failure modes explain the main performance differences between the two models (Figures 3A and 3B). First, nnU-Net's low DSC on whole dense granules ($42.6\%$) stemmed primarily from severe per-granule under-segmentation rather than missed detections (Figure 3A); filtering out small components changed DSC by no more than $0.5$ percentage points. Second, nnInteractive struggled on the OCS in platelet-24 (mean per-object DSC $42.7\%$ versus $78.2\%$ whole-volume DSC for nnU-Net) because the OCS forms an extended, branching membrane network throughout the cytoplasm: a local 2D box captures the prompted branch but misses disconnected canaliculi or over-segments surrounding regions (Figure 3B). Notably, in platelet-50—where the two largest OCS components were more spatially compact—nnInteractive reached a mean DSC of $87.4\%$.

![Figure 3A: 3D volumetric error analysis on a compact dense granule](figures/Figure3A_DenseGranule_Failure.png)

**Figure 3A:** 3D volumetric error-map comparison (green: true positive; red: false positive; blue: false negative) and morphometry for the largest whole $\delta$-dense granule (Class 5) in `platelet-24.tif`. nnU-Net v2.8.1 ($50.5\%$ DSC) exhibits pronounced false-negative volumetric under-segmentation ($0.0193$ vs. $0.0553\text{ }\mu\text{m}^3$), whereas optimized nnInteractive v1.0 ($91.9\%$ DSC) closely recovers both volume ($0.0492\text{ }\mu\text{m}^3$) and sphericity ($\Psi = 0.796$ vs. $0.745$).

![Figure 3B: 3D volumetric error analysis on the branching open canalicular system](figures/Figure3B_OCS_Failure.png)

**Figure 3B:** Complementary 3D volumetric error-map comparison and morphometry for the largest open canalicular system (OCS, Class 4) component in `platelet-24.tif`. nnU-Net v2.8.1 ($83.4\%$ DSC) faithfully preserves the branching volume ($0.2561$ vs. $0.2759\text{ }\mu\text{m}^3$, $\Psi = 0.275$ vs. $0.258$), whereas nnInteractive v1.0 ($43.3\%$ DSC) over-segments surrounding tissue ($0.4371\text{ }\mu\text{m}^3$, large red false-positive regions).

---

## 4. Discussion

### 4.1 Principal Findings
Prompted with a 2D bounding box and two corrective clicks, zero-shot nnInteractive v1.0 segmented compact platelet organelles with mean per-object DSCs of approximately $80\text{–}89\%$ in $1.4\text{–}2.3\text{ s}$ per box on Apple Silicon, without any fine-tuning on electron microscopy data. On identical objects in the test volume, it outperformed the single-fold nnU-Net baseline for the mitochondrion ($86.7\%$ vs. $71.0\%$), whole dense granule ($90.7\%$ vs. $50.5\%$), and dense core ($87.6\%$ vs. $60.8\%$), while nnU-Net remained superior for the branching OCS ($83.4\%$ vs. $43.4\%$). These results support our primary accuracy hypothesis for compact organelles, with the caveat that prompts were simulated and few objects were sampled. Evidence for the algorithmic enhancements was mixed: $5\times$ isotropic $Z$-resampling improved two of the five organelle classes (mitochondrion and dense granule), and click-free nnU-Net seeding markedly improved dense-granule and dense-core overlap ($88.1\%$ and $84.6\%$) while failing on the mitochondrion and cell. Finally, our volumetric analysis confirmed that nnU-Net's dense-granule errors substantially bias morphometry, underestimating total dense-granule volume by roughly $70\%$ even when object counts appear accurate.

### 4.2 Methodological and Clinical Implications
Quantitative morphometry of platelet granules—particularly dense-granule count and volume—is directly relevant to the ultrastructural assessment of inherited platelet storage pool disorders [2, 3]. Our results show that automated segmentation models can produce misleadingly plausible granule counts while severely underestimating granule volume. A hybrid workflow in which a supervised model segments the cell envelope and OCS while a promptable foundation model refines compact organelles under human verification may offer a practical path toward accurate 3D ultrastructural quantification. Because this study did not include clinical patient cohorts, these findings do not support diagnostic deployment.

### 4.3 Limitations
Several limitations constrain the generalizability of this benchmark. First, all three volumes derive from a single donor and a single SBF-SEM session (Subject 1 of Guay et al.), so the training and test partitions share sample preparation and imaging contrast even though they are spatially disjoint. Second, prompts for nnInteractive were simulated deterministically from the reference labels rather than placed by human annotators, whose clicks and boxes will vary in practice. Third, per-object evaluation was restricted to 2–3 large objects per class (and 1 object per class for the enhancements), precluding statistical hypothesis testing or confidence intervals. Fourth, nnU-Net was evaluated per volume whereas nnInteractive was evaluated per object, leaving Table 4 as the only strictly paired comparison. Fifth, nnU-Net was trained as a single fold on one small subvolume; a five-fold ensemble or larger annotated training set would likely improve its performance. Finally, the $5\times$ axial anisotropy ($50\text{ nm}$ in $Z$ vs. $10\text{ nm}$ in $XY$) limits axial boundary precision compared with isotropic acquisitions such as focused ion beam SEM (FIB-SEM).

### 4.4 Future Directions
Two recent developments are relevant to extending this workflow while retaining native 16-bit TIFF stacks for SBF-SEM analysis. First, training-free, text-prompted 3D segmentation pipelines such as RadContour [8] use frozen multimodal large language models to localize targets and trace keyframe outlines that are assembled deterministically into 3D masks; however, because such methods have been developed and benchmarked on macroscopic radiology (CT, MRI, and PET), their ability to distinguish nanoscale platelet organelles or trace the branching OCS in grayscale SBF-SEM remains unproven. Second, whereas SBF-SEM acquisitions are stored as native 16-bit TIFF stacks, translating promptable 3D segmentation workflows to clinical DICOM volumes or DICOM whole-slide imaging could leverage fast Rust-based toolkits with Python bindings such as dcmnorm [9] for standardized parsing, normalization, and volumetric export.

---

## Declarations

**Ethics Approval and Consent to Participate:** This study is a secondary methodological analysis of publicly available, de-identified human platelet SBF-SEM images originally collected under Institutional Review Board approval at the University of Arkansas for Medical Sciences with written donor informed consent [4]. No new human subjects were recruited.

**Data Availability:** The human platelet SBF-SEM dataset (Subject 1: `platelet-50`, `platelet-24`, and `platelet-full`) is publicly available from Guay et al. (NIBIB, NIH) [4] (DOI: `10.1038/s41598-021-81590-0`).

**Code Availability:** Analysis scripts, prompt-simulation code, and configuration files are publicly available at https://github.com/dhinostroza/platelet_em_3d.

**Author Contributions:** D.H. conceived the study, implemented the segmentation and evaluation pipeline, analyzed the data, and drafted the manuscript. F.G.-A. supervised the clinical hematology framing, interpreted the ultrastructural findings, and critically revised the manuscript. Both authors approved the final version.

**Funding:** This research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors.

**Competing Interests:** The authors declare no competing financial or non-financial interests.

**Use of Artificial Intelligence Tools:** During the preparation of this manuscript, the authors used AI-assisted coding and language-editing tools to support script development, formatting, and English copy-editing. All experimental analyses, quantitative results, and scientific interpretations were verified by the authors, who take full responsibility for the content of the publication.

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
