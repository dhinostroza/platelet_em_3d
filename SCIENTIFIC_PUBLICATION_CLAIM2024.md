# Promptable 3D Deep Learning for Volumetric Segmentation of Human Platelet Organelles in Serial Block-Face Scanning Electron Microscopy: A CLAIM 2024–Compliant Comparative Study

> Corrected on 29-oct-2026. The previous version is in `versiones/`; what changed, and why, is in `CORRECCIONES_2026-10-29.md`.

**Authors:**  
**Daniel Hinostroza$^{1}$, Fabricio González-Andrade$^{2}$**

**Affiliations:**  
$^{1}$Artificial Intelligence Laboratory, Indoamerica Technological University, Machala and Sabanilla Street, Quito 170301, Ecuador.  
$^{2}$Dean's Office of Graduate Studies in Health Sciences, Faculty of Health and Wellbeing Sciences, Indoamerica Technological University, Machala and Sabanilla Street, Quito 170301, Ecuador.

**Running Title:** 3D Promptable Deep Learning for Platelet SBF-SEM Ultrastructure

**Category of Technology (CLAIM Item 1):** Promptable three-dimensional deep learning foundation model (`nnInteractive` v1.0, residual encoder 3D U-Net) vs. task-specific supervised 3D convolutional neural network (`nnU-Net` v2.8.1).

---

## Abstract

### Purpose / Study Design (CLAIM Items 1, 2, 5, 6)
Three-dimensional (3D) segmentation of platelet organelles in serial block-face scanning electron microscopy (SBF-SEM) is slow to do by hand, and task-specific networks trained on one small labeled volume generalize poorly to small electron-dense structures. In this retrospective methodological study we compared a promptable 3D foundation model (`nnInteractive` v1.0, no fine-tuning) with a supervised 3D baseline (`nnU-Net` v2.8.1) across six platelet compartments.

### Materials and Methods (CLAIM Items 2, 7, 13, 14, 19, 22, 28)
We used the public human platelet SBF-SEM dataset of Guay et al. (NIBIB, NIH; Subject 1: $250 \times 2000 \times 2000$ voxels, $10\text{ nm}$ in $XY$ and $50\text{ nm}$ in $Z$, $12.5 \times 20 \times 20\text{ }\mu\text{m}$). nnU-Net was trained on a labeled $50 \times 800 \times 800$ subvolume (`platelet-50`) and tested on a disjoint labeled $24 \times 800 \times 800$ subvolume (`platelet-24`). nnInteractive was prompted with a single 3D point, a single 2D bounding box, or a box plus two corrective clicks, all simulated from the expert labels, on the three largest objects of each class. On one object per class we also tested $5\times$ $Z$ resampling to isotropic $10\text{ nm}$ voxels, orthogonal dual boxes with a 3D scribble, an nnU-Net-seeded prompt, and topology rules. Accuracy was measured with the 3D Sørensen-Dice coefficient (DSC).

### Results (CLAIM Items 2, 35, 37, 38)
On the whole test volume, nnU-Net reached DSC $92.0\%$ (cell), $58.1\%$ (mitochondria), $61.4\%$ ($\alpha$-granules), $78.2\%$ (open canalicular system, OCS), $42.6\%$ (whole $\delta$-dense granules) and $52.3\%$ (dense cores). Per object, nnInteractive with a box plus two clicks reached mean DSC $79.9\%$ (mitochondria), $85.1\%$ ($\alpha$-granules), $88.8\%$ (whole dense granules) and $84.5\%$ (dense cores), but only $42.7\%$ on the OCS. On the same object, nnU-Net vs. nnInteractive (box + 2 clicks) was $71.0\%$ vs. $86.7\%$ (mitochondrion), $50.5\%$ vs. $90.7\%$ (dense granule) and $83.4\%$ vs. $43.4\%$ (OCS). Prompted only from the nnU-Net prediction, without clicks, nnInteractive reached $88.1\%$ on the dense granule. nnU-Net detected the dense granules (6 objects vs. 5 in the reference) but captured only about $30\%$ of their volume.

### Conclusion (CLAIM Items 2, 41, 43)
With a few prompts, a promptable 3D foundation model segments compact platelet organelles more accurately than a supervised network trained on one small volume, while the supervised network remains better for the branching OCS and the whole cell. Results come from a single donor volume, simulated prompts and few objects per class; they do not support diagnostic use.

---

## 1. Introduction

### 1.1 Scientific and Clinical Background (CLAIM Item 3)
Blood platelets are anucleate discoid cell fragments derived from bone-marrow megakaryocytes. Their hemostatic function depends on secretory compartments: $\alpha$-granules (von Willebrand factor, fibrinogen, P-selectin), $\delta$-dense granules (an electron-dense core of calcium, polyphosphate, serotonin and ADP), mitochondria, and the open canalicular system (OCS), a surface-connected membrane network [1, 2].

Electron microscopy of platelet granules is used in the evaluation of inherited platelet disorders such as $\delta$-storage pool deficiency, Hermansky-Pudlak and Chediak-Higashi syndromes, and gray platelet syndrome [2, 3]. Conventional transmission electron microscopy samples thin planar sections; volume methods such as SBF-SEM image whole platelets in 3D [1, 4].

An SBF-SEM acquisition of $250 \times 2000 \times 2000$ voxels contains $10^9$ voxels. Manual 3D segmentation of 30 platelets took two annotators nine months [4]. Task-specific 3D convolutional networks such as `nnU-Net` [5] can be trained on small labeled subvolumes, but small structures such as dense granules are hard to segment from little training data.

Isensee et al. [6] introduced **`nnInteractive` (v1.0)**, a promptable 3D foundation model trained on more than 120 public volumetric datasets (CT, MRI, PET, 3D microscopy and others), which takes points, boxes, scribbles or lassos on one 2D slice and returns a 3D segmentation.

### 1.2 Study Aims, Objectives, and Hypotheses (CLAIM Item 4)
We compared the 3D segmentation accuracy and latency of `nnInteractive` v1.0 (no fine-tuning) with a domain-trained `nnU-Net` v2.8.1 across six platelet classes. Hypotheses:
1. **H1 (accuracy):** a 2D box plus two corrective clicks in `nnInteractive` achieves DSC $\ge 85\%$ on compact organelles (mitochondria, $\alpha$-granules, whole dense granules, dense cores) in the test volume, higher than `nnU-Net` on the same objects.
2. **H2 (anisotropy and seeding):** resampling $Z$ $5\times$ to isotropic voxels, and prompts derived automatically from `nnU-Net`, improve or preserve accuracy.
3. **H3 (volume):** segmentation errors of `nnU-Net` on small dense granules bias their measured volume.

---

## 2. Materials and Methods

### 2.1 Study Design and Reporting Guideline Compliance (CLAIM Items 5, 6)
Retrospective methodological benchmark reported following the **2024 update of the Checklist for Artificial Intelligence in Medical Imaging (CLAIM 2024)** [7]. We use «reference standard» for the expert labels and distinguish the training partition (`platelet-50`), the internal test partition (`platelet-24`) and the unlabeled remainder of the acquisition (`platelet-full`).

### 2.2 Data Sources, Inclusion Criteria, De-identification, and Image Acquisition Protocol (CLAIM Items 7, 8, 10, 11, 12, 13)
- **Data source (CLAIM Item 7):** public human platelet SBF-SEM dataset of Guay et al. (Laboratory of Cellular Imaging and Macromolecular Biophysics, NIBIB, NIH, with the University of Arkansas for Medical Sciences) [4].
- **Donors (CLAIM Item 8):** blood draws approved by the University of Arkansas for Medical Sciences Institutional Review Board; donors signed informed consent [4]. All three volumes used here come from one donor (Subject 1). No slices were excluded (CLAIM Item 12).
- **De-identification (CLAIM Item 11):** the dataset was reviewed by NIBIB, contains no personally identifiable or protected health information, and is cleared for public release. Images are 16-bit grayscale TIFF stacks.
- **Acquisition (CLAIM Item 13):** Zeiss Sigma 3View SBF-SEM; lateral pixel $10\text{ nm}$, axial step $50\text{ nm}$, voxel volume $5000\text{ nm}^3$ ($5 \times 10^{-6}\text{ }\mu\text{m}^3$) [4]. Sample preparation is described in Guay et al. [4].

### 2.3 Reference Standard Definition and Annotation Protocol (CLAIM Items 14–18)
- **Definition (CLAIM Item 14):** voxel-level labels (`platelet-50-labels.tif`, `platelet-24-labels.tif`) in seven mutually exclusive classes: 0 background; 1 cell (cytoplasm); 2 mitochondria; 3 $\alpha$-granules; 4 OCS; 5 dense granule (vesicle); 6 dense granule core. The whole dense granule is the union of classes 5 and 6.
- **Annotation (CLAIM Items 15–18):** tool-assisted manual segmentation in Amira by laboratory members, repeatedly reviewed by subject experts and corrected until accuracy standards were met [4].

### 2.4 Data Partitions and Disjointness (CLAIM Items 19, 20, 21)
All coordinates are 0-indexed in the Subject 1 volume [4].
1. **Training (`platelet-50.tif`):** $50 \times 800 \times 800$ voxels ($2.5 \times 8.0 \times 8.0\text{ }\mu\text{m}$), $z$ 81–130, $y$ 1073–1872, $x$ 620–1419. Used to train `nnU-Net`.
2. **Internal test (`platelet-24.tif`):** $24 \times 800 \times 800$ voxels ($1.2 \times 8.0 \times 8.0\text{ }\mu\text{m}$), $z$ 100–123, $y$ 200–999, $x$ 620–1419 (the evaluation volume of Guay et al.). It overlaps the training volume in $z$ and $x$ but not in $y$, so the two are spatially disjoint (CLAIM Item 20), although they come from the same donor and acquisition.
3. **Unlabeled acquisition (`platelet-full.tif`):** $250 \times 2000 \times 2000$ voxels ($12.5 \times 20 \times 20\text{ }\mu\text{m}$, $2.52\text{ GB}$), explored qualitatively in three $50 \times 450 \times 450$-voxel regions read page by page with `tifffile.TiffFile`.

### 2.5 Data Preprocessing and Algorithmic Enhancements (CLAIM Items 9, 22)
- **Intensity:** `nnInteractive` applies its own intensity normalization to `float32` input tensors `(1, Z, Y, X)`.
- **Prompt simulation:** for each object, the 1-click prompt is the interior point farthest from the boundary; the box is drawn on the slice of largest cross-section; the two corrective clicks are placed at the centers of the largest error regions. All prompts are derived from the reference standard, as a stand-in for a human annotator.
- **Enhancements (evaluated on the largest object of each class):**
  1. **$5\times$ isotropic $Z$ resampling:** a crop around the object is resampled $5\times$ in $Z$ by linear interpolation (`scipy.ndimage.zoom`, order 1) from $50\text{ nm}$ to $10\text{ nm}$, segmented, and projected back to the native grid.
  2. **nnU-Net-seeded prompt (no clicks):** the whole 3D connected component of the `nnU-Net` prediction that overlaps the target object most provides a 2D box and an interior point. The reference standard only selects which object is scored; the prompt itself comes from `nnU-Net`.
  3. **Orthogonal dual box + scribble:** an axial ($XY$) box, a coronal ($XZ$) box and a 3D centerline scribble.
  4. **Topology rules:** hole filling for compact classes; dense core inside the dense-granule vesicle; organelles inside the cell, using the whole cell predicted by `nnU-Net` as the envelope. Applied to a prediction fixed in advance (the isotropic one when available, otherwise box + 2 clicks).

### 2.6 Model Architectures, Initialization, and Software Environment (CLAIM Items 22–27)
- **`nnInteractive` v1.0:** residual encoder 3D U-Net with image, previous-prediction and interaction channels, with `do_autozoom=True` [6]. Official pretrained checkpoint (`MIC-DKFZ/nnInteractive` v1.0, Hugging Face), no fine-tuning (CLAIM Item 24).
- **`nnU-Net` v2.8.1:** `3d_fullres` configuration, fold 0 only, trained on `platelet-50` for 51 epochs on Apple Silicon (`mps`); the checkpoint with the best exponential-moving-average pseudo-Dice (epoch 45) was kept. Inference with mirroring test-time augmentation (TTA). Size thresholds for removing small components (150 voxels for the cell, 25 for mitochondria, 15 for $\alpha$-granules and the OCS, 8 for dense granules, 4 for cores) changed test DSC by at most $0.5$ percentage points.
- **Environment (CLAIM Item 23):** Python 3.11, PyTorch with the Apple Silicon Metal Performance Shaders backend (`PYTORCH_ENABLE_MPS_FALLBACK=1`), `nninteractive`, `tifffile`, `scikit-image`, `scipy`, `plotly`, `streamlit`.

### 2.7 Evaluation Metrics and Statistical Analysis (CLAIM Items 28–31)
1. **Overlap:** 3D DSC $= \frac{2|P \cap G|}{|P| + |G|}$ and IoU $= \frac{|P \cap G|}{|P \cup G|}$. For `nnU-Net`: per class over the whole test volume. For `nnInteractive`: per object, on the three largest objects of each class in `platelet-24` and the two largest in `platelet-50` (mean, SD and maximum). Per-object and whole-volume DSC are not directly comparable; the direct comparison is on the same object.
2. **Morphometry:** volume $V = N_{\text{vox}} \times 5 \times 10^{-6}\text{ }\mu\text{m}^3$, Marching Cubes surface area, and sphericity $\Psi = \frac{\pi^{1/3}(6V)^{2/3}}{A}$.
3. **Ultrastructure of the reference standard:** organelle volume fraction (% of the labeled cell volume) and number of 3D objects in each subvolume. No per-platelet normalization was done, because most platelets are truncated by the subvolume edges.

No inferential statistics were computed: the number of objects per class (2–3, and 1 for the enhancements) is too small.

---

## 3. Results

### 3.1 Study Population and Volumetric Data Summary (CLAIM Items 35, 36)

**Table 1: Evaluated SBF-SEM partitions (one donor)**

| Partition | Voxels ($Z \times Y \times X$) | Physical size ($\mu\text{m}$) | Labeled cell volume | Reference standard |
| :--- | :---: | :---: | :---: | :--- |
| **`platelet-24.tif` (test)** | $24 \times 800 \times 800$ | $1.2 \times 8.0 \times 8.0$ | $42.1\text{ }\mu\text{m}^3$ ($8{,}414{,}680$ voxels) | 6 classes |
| **`platelet-50.tif` (training)** | $50 \times 800 \times 800$ | $2.5 \times 8.0 \times 8.0$ | $102.3\text{ }\mu\text{m}^3$ ($20{,}458{,}200$ voxels) | 6 classes |
| **`platelet-full.tif`** | $250 \times 2000 \times 2000$ | $12.5 \times 20 \times 20$ | — | Only inside the two subvolumes |

### 3.2 Segmentation Performance on the Internal Test Volume (`platelet-24.tif`) (CLAIM Items 37, 38)

`nnU-Net` reported an EMA pseudo-Dice of $87.39\%$ during training; this is an internal validation metric on the training volume. On the test volume it reached the values in Table 2.

**Table 2: `nnU-Net` v2.8.1 on the whole test volume (TTA)**

| Class | DSC |
| :--- | :---: |
| 1 Cell / cytoplasm | 92.0 % |
| 2 Mitochondria | 58.1 % |
| 3 $\alpha$-granules | 61.4 % |
| 4 OCS | 78.2 % |
| 5 ∪ 6 Whole dense granules | 42.6 % |
| 6 Dense granule core | 52.3 % |

**Table 3: `nnInteractive` v1.0 per object on the test volume (3 largest objects per class; maximum / mean ± SD)**

| Class | 1 click | 2D box | Box + 2 clicks | Mean latency, 2D box (s) |
| :--- | :---: | :---: | :---: | :---: |
| 1 Cell | 21.0 / $8.1 \pm 9.2$ | 82.2 / $76.5 \pm 4.1$ | 88.0 / $80.9 \pm 5.0$ | 15.90 |
| 2 Mitochondria | 50.4 / $41.5 \pm 6.3$ | 83.7 / $67.5 \pm 12.1$ | 86.7 / $79.9 \pm 5.4$ | 1.38 |
| 3 $\alpha$-granule | 82.0 / $66.9 \pm 10.8$ | 82.3 / $72.6 \pm 13.3$ | 86.5 / $85.1 \pm 2.0$ | 1.39 |
| 4 OCS | 28.3 / $21.6 \pm 5.0$ | 38.8 / $30.6 \pm 6.5$ | 49.6 / $42.7 \pm 5.9$ | 2.08 |
| 5 ∪ 6 Whole dense granule | 68.8 / $47.7 \pm 16.0$ | 87.1 / $84.0 \pm 2.2$ | 90.7 / $88.8 \pm 1.5$ | 1.58 |
| 6 Dense granule core | 81.6 / $73.9 \pm 8.0$ | 77.5 / $72.5 \pm 3.9$ | 87.6 / $84.5 \pm 3.5$ | 2.25 |

SD is the population SD over the 3 objects.

### 3.3 Same Object: `nnU-Net` vs. `nnInteractive`, and the Four Enhancements

**Table 4: DSC on the largest object of each class in the test volume (n = 1 per class)**

| Class | `nnU-Net` | Box + 2 clicks | nnU-Net-seeded | Dual box + scribble | $5\times$ isotropic $Z$ (box / box + 2 clicks) | + topology |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 Cell | 24.1 % | 78.3 % | 29.0 % | 74.6 % | — | 77.9 % |
| 2 Mitochondrion | 71.0 % | 86.7 % | 49.6 % | 85.2 % | 90.7 % / 91.9 % | 91.9 % |
| 3 $\alpha$-granule | 81.5 % | 86.5 % | 84.1 % | 86.0 % | 85.9 % / 87.2 % | 87.2 % |
| 4 OCS | 83.4 % | 43.4 % | 45.2 % | 42.6 % | 36.3 % / 38.2 % | 38.2 % |
| 5 ∪ 6 Whole dense granule | 50.5 % | 90.7 % | 88.1 % | 91.0 % | 92.0 % / 91.9 % | 91.9 % |
| 6 Dense granule core | 60.8 % | 87.6 % | 84.6 % | 79.4 % | 54.2 % / 84.3 % | 84.3 % |

`nnU-Net` here is its whole 3D object that overlaps the reference object most; for the cell it merges touching platelets, hence $24.1\%$. Isotropic resampling helped the mitochondrion and the dense granule; the topology rules did not change these predictions further. The nnU-Net-seeded prompt raised the dense granule from $50.5\%$ to $88.1\%$ and the core from $60.8\%$ to $84.6\%$ without clicks or reference labels, but failed on the mitochondrion ($49.6\%$) and the cell ($29.0\%$).

### 3.4 Generalization Across `platelet-50.tif` (CLAIM Item 32)
`nnInteractive` was also prompted on the two largest objects of each class in `platelet-50` (the `nnU-Net` training volume; `nnInteractive` was not trained on it).

**Table 5: `nnInteractive` v1.0 per object on `platelet-50.tif` (2 largest objects per class; maximum / mean ± SD)**

| Class | 1 click | 2D box | Box + 2 clicks | Mean latency, 2D box (s) |
| :--- | :---: | :---: | :---: | :---: |
| 1 Cell | 2.6 / $1.3 \pm 1.2$ | 74.6 / $60.5 \pm 14.0$ | 82.2 / $66.4 \pm 15.8$ | 21.37 |
| 2 Mitochondria | 89.1 / $70.7 \pm 18.5$ | 89.7 / $88.4 \pm 1.3$ | 91.8 / $90.9 \pm 0.9$ | 2.22 |
| 3 $\alpha$-granule | 89.8 / $88.2 \pm 1.6$ | 88.9 / $87.0 \pm 1.8$ | 92.0 / $90.9 \pm 1.1$ | 1.46 |
| 4 OCS | 85.7 / $55.6 \pm 30.1$ | 86.8 / $68.2 \pm 18.6$ | 88.9 / $87.4 \pm 1.5$ | 1.40 |
| 5 ∪ 6 Whole dense granule | 64.5 / $52.8 \pm 11.8$ | 75.9 / $74.5 \pm 1.5$ | 80.4 / $74.0 \pm 6.4$ | 1.40 |
| 6 Dense granule core | 82.1 / $68.1 \pm 14.0$ | 84.7 / $76.5 \pm 8.2$ | 87.7 / $83.9 \pm 3.8$ | 1.42 |

### 3.5 Ultrastructure of the Reference Standard and the Effect of Segmentation Errors on Volume (CLAIM Item 38)

**Table 6: Volume fraction of the labeled cell volume, and 3D objects in each subvolume (reference standard)**

| Compartment | `platelet-24` volume fraction | `platelet-24` objects | `platelet-50` volume fraction | `platelet-50` objects |
| :--- | :---: | :---: | :---: | :---: |
| $\alpha$-granules (class 3) | 5.37 % | 47 | 7.27 % | 132 |
| Whole dense granules (5 ∪ 6) | 0.30 % | 4 | 0.44 % | 23 |
| Dense cores (class 6) | 0.06 % | 4 | 0.07 % | 16 |
| Mitochondria (class 2) | 2.53 % | 15 | 0.96 % | 21 |
| OCS (class 4) | 4.40 % | — | 4.87 % | — |
| Cytoplasm (class 1) | 87.41 % | — | 86.46 % | — |

Object counts use 3D connectivity with minimum sizes of 350 voxels (mitochondria, after closing), 45 ($\alpha$-granules), 15 (whole dense granules, after closing) and 4 (cores). Counts include platelets truncated at the edges and are not per platelet.

On the whole test volume `nnU-Net` found 6 dense granules where the reference has 5 (minimum 8 voxels for dense granules, 15 for $\alpha$-granules and 25 for mitochondria, without closing), but its dense-granule voxels were $7{,}406$ against $25{,}009$ in the reference: about $30\%$ of the volume. It found 70 $\alpha$-granule objects against 47, consistent with granules split or merged differently, and 20 mitochondria against 18.

### 3.6 Failure Analysis (CLAIM Item 39)
1. **`nnU-Net` on dense granules:** the low DSC ($42.6\%$ for whole granules) is mainly under-segmentation of each granule's volume, not missed granules. Removing small components had a negligible effect (≤ $0.5$ pp).
2. **`nnInteractive` on the OCS:** mean DSC $42.7\%$ per object vs. $78.2\%$ for `nnU-Net` over the volume. The OCS is a branching network that spreads through the cell; a box around one region captures that branch but not the disconnected canaliculi elsewhere. In `platelet-50`, where the two largest OCS objects were more compact, the mean was $87.4\%$.

---

## 4. Discussion

### 4.1 Summary of Key Findings
With a 2D box and two clicks, `nnInteractive` segmented compact platelet organelles with per-object DSC of about $80\text{–}89\%$, without fine-tuning and in about $1.4\text{–}2.3\text{ s}$ per box on Apple Silicon. On the same objects it outperformed `nnU-Net` for the mitochondrion ($86.7\%$ vs. $71.0\%$), the dense granule ($90.7\%$ vs. $50.5\%$) and the dense core ($87.6\%$ vs. $60.8\%$), while `nnU-Net` was better for the OCS. H1 is supported for compact organelles, with the caveat of simulated prompts and few objects. H2 is partly supported: isotropic resampling helped two of five organelles, and the click-free seeded prompt worked for the dense granule, its core and the α-granule but not for the mitochondrion or the cell. H3 is supported for dense granules: `nnU-Net` captured about $30\%$ of their volume.

### 4.2 Implications (CLAIM Item 41)
Granule counts and volumes from automatic segmentation can be biased in ways that matter for the quantitative evaluation of inherited platelet disorders: here the dense-granule volume would be underestimated by about $70\%$ while the count looked right. A promptable model, checked by a person, may be a practical way to measure small organelles. This study did not examine patients and does not support diagnostic use.

### 4.3 Study Limitations (CLAIM Item 40)
1. **One donor, one acquisition:** all volumes come from Subject 1 of Guay et al.; the test volume shares donor, sample and imaging session with the training volume.
2. **Simulated prompts:** all prompts are derived from the reference standard; real users will place them differently.
3. **Few objects:** 2–3 objects per class for `nnInteractive`, and one per class for the enhancements; no confidence intervals or tests.
4. **Different units of analysis:** `nnU-Net` is evaluated per volume and `nnInteractive` per object; only Table 4 compares them directly.
5. **`nnU-Net` training:** a single fold on one small volume; a 5-fold ensemble or more labeled data could improve it.
6. **Anisotropy:** voxels are $5\times$ longer in $Z$; isotropic acquisition (e.g., FIB-SEM) would reduce axial uncertainty.

---

## 5. References
1. Pokrovskaya ID, Yadav S, Rao A, McBride E, Kamykowski JA, Zhang G, et al. 3D ultrastructural analysis of α-granule, dense granule, mitochondria, and canalicular system arrangement in resting human platelets. *Res Pract Thromb Haemost*. 2020;4(1):72–85. doi:10.1002/rth2.12260.
2. Nurden AT, Nurden P. Congenital platelet disorders and understanding of platelet function. *Br J Haematol*. 2014;165(2):165–178. doi:10.1111/bjh.12662.
3. White JG. Electron microscopy methods for studying the ultrastructure of platelets. *Methods Mol Biol*. 2004;272:47–63. [Citation not verified; check against PubMed.]
4. Guay MD, Emam ZAS, Anderson AB, Aronova MA, Pokrovskaya ID, Storrie B, Leapman RD. Dense cellular segmentation for EM using 2D–3D neural network ensembles. *Sci Rep*. 2021;11:2561. doi:10.1038/s41598-021-81590-0.
5. Isensee F, Jaeger PF, Kohl SAA, Petersen J, Maier-Hein KH. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. *Nat Methods*. 2021;18(2):203–211.
6. Isensee F, Rokuss M, Krämer L, Dinkelacker S, Ravindran A, Stritzke F, et al. nnInteractive: Redefining 3D Promptable Segmentation. *arXiv*. 2025;2503.08373.
7. Tejani AS, Klontzas ME, Gatti AA, Mongan JT, Moy L, Park SH, Kahn CE Jr, for the CLAIM 2024 Update Panel. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update. *Radiol Artif Intell*. 2024;6(4):e240300.
