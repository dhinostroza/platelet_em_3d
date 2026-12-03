# Corrections, 29-oct-2026

Review of `hemato_segmentacion_3d` against the primary source (Guay et al., *Sci Rep* 2021;11:2561), the dataset page, and the saved results (`results/*.json`, `eval_results/pred_platelet24_tta.npy`, expert labels). The previous versions of every edited file are in `versiones/2026-10-29_085256_*` (read-only copies).

## 1. Errors found and what was done

### 1.1 Voxel size (all files)
- **Was:** 25 × 5 × 5 nm (625 nm³); `platelet-full` 6.25 × 10 × 10 µm.
- **Is:** 50 × 10 × 10 nm (5000 nm³): 10 nm in XY and 50 nm in Z (Guay et al. 2021, *Data collection*). `platelet-full` (Subject 1, 250 × 2000 × 2000) is 12.5 × 20 × 20 µm; `platelet-50` is 2.5 × 8 × 8 µm and `platelet-24` is 1.2 × 8 × 8 µm.
- The dataset page gives «approximately 40 × 10 × 10 nm»; the internal metadata of `platelet-full.tif` suggests about 30 × 5.5 × 5.5 nm. The paper is the primary source, so 50 × 10 × 10 nm was used.
- **Effect:** each voxel is 8 times larger than assumed. Volumes in µm³ and the Z axis of the 3D meshes were wrong by that factor (Z by 2×, XY by 2×). Volume fractions and Dice do not depend on voxel size and are unaffected.
- The 5× isotropic step is still valid: 50 nm / 5 = 10 nm, the XY size. Only the label changes (10 × 10 × 10 nm, not 5 × 5 × 5).
- Files: `app.py` (`VOXEL_SPACING_NM`, `VOXEL_VOLUME_UM3`, sphericity, OBJ header, axis title, metrics, sidebar, depth texts, method names), `test_nninteractive_platelets.py`, `run_advanced_improvements.py` (docstrings and messages), README, CLAIM.

### 1.2 nnU-Net test Dice for the whole dense granule
- **Was:** 36.73 %, presented as the whole dense granule (5 ∪ 6).
- **Is:** 36.73 % is class 5 alone (the vesicle without its core). For 5 ∪ 6 the test Dice is **42.59 %** (recomputed from `pred_platelet24_tta.npy`).
- Files: `app.py` (`NNUNET_TEST_PLATELET24_DICE[5]`), README, CLAIM.

### 1.3 Comparison tables (README, CLAIM, app benchmark tab)
- **Was:** each row compared nnU-Net's Dice over the whole volume with the *best single object* of nnInteractive (maximum across objects and methods), and reported the difference as a «gain» (+33.9, +25.8, +55.3 pp...). Several values in the README table could not be traced to any results file (e.g., 1-click 89.3 % for the cell, where the saved mean is 8.1 % and the best object 21.0 %; zero-click 84.8 % for mitochondria, saved 49.5 %).
- **Is:** three separate tables, each with one kind of measurement: nnU-Net over the whole volume; nnInteractive per object (mean of the 3 largest objects); and both models on the same object (the only direct comparison). All values come from the JSON files.
- In the app: the «Best 3D» and «Gain vs. nnU-Net» columns were removed; means replace maxima; «Same object» columns were added; the bar chart now plots only the same-object pair; a caption explains the units.
- **Real same-object figures (nnU-Net → nnInteractive box + 2 clicks):** mitochondrion 71.0 → 86.7 %, α granule 81.5 → 86.5 %, dense granule 50.5 → 90.7 %, dense core 60.8 → 87.6 %, OCS 83.4 → 43.4 %. For the cell, nnU-Net merges touching platelets into one object (24.1 %). These are the values after the re-run of section 1.13.

### 1.4 «nnU-Net missed half of the dense granules → false δ-SPD»
- **Was:** the low Dice was attributed to dense granules deleted by post-processing filters, which «halved» the count and produced a false diagnosis of δ storage pool deficiency.
- **Is:** nnU-Net finds 6 dense granules where the expert labeled 5; it captures only about 30 % of their volume (7,406 vs. 25,009 voxels). The size filters changed test Dice by at most 0.5 pp (`eval_results/evaluacion_platelet24.md`). The error is in volume, not in the count.
- Files: README, CLAIM (sections 1.1, 3.5, 3.6, 4.2), `app.py` (removed).

### 1.5 Per-platelet counts, reference ranges and diagnosis
- **Was:** counts were divided by «equivalent platelets» (total cell volume / 8.2 fL) and labeled NORMAL against ranges (α 40–80, δ 3–8, mitochondria 5–14 per platelet), with conclusions such as «rules out gray platelet syndrome, δ-SPD, Hermansky-Pudlak, Chediak-Higashi, MYH9, Wiskott-Aldrich» and «resting platelets».
- **Problems:**
  1. The conversion depends on the voxel volume. With the correct voxel, the same expert labels give about 9 α granules, 0.8 dense granules and 3 mitochondria «per platelet», far below the stated ranges.
  2. Most platelets are cut at the edges of these subvolumes, so a volume-based conversion does not give a count per platelet.
  3. The volume fractions in the old tables (α 11–12 %, dense 0.9–1.1 %, OCS 7–9 %) do not match the expert labels (α 5.4 % / 7.3 %, dense 0.30 % / 0.44 %, OCS 4.4 % / 4.9 %) and could not be traced.
  4. A few platelets from donors described as healthy cannot rule out any disease.
- **Is:** volume fractions and 3D object counts *in the subvolume*, from the expert labels, with no reference ranges and no diagnosis. The tab was renamed «Ultrastructural Summary».
- Files: `app.py` (`compute_clinical_ultrastructural_report`, `render_clinical_diagnostic_section`, tab and expander titles), README section 3, CLAIM sections 2.7, 3.5, 4.2.

### 1.6 Topology step (enhancement #4) gave Dice 0
- **Was:** the «cell envelope» was the expert label of a single platelet (`c1_gt | c1_ref`). Organelles in any other platelet fell outside it and were erased: final Dice 0.0 for classes 3–6 and 38.1 % for mitochondria. The candidate was also chosen by its Dice against the expert labels, which uses the test answer to choose.
- **Is:** the envelope is the whole cell predicted by nnU-Net (`pred > 0`), and the candidate is fixed in advance (the isotropic prediction when it exists, otherwise box + 2 clicks). New option `--only-topology` recomputes this step from the saved masks without running nnInteractive.
- **New results (one object per class):** cell 77.9 %, mitochondrion 91.9 %, α granule 87.2 %, OCS 38.2 %, dense granule 91.9 %, dense core 84.3 %. Only `final_enhanced_dice/iou` in `results/advanced_improvements.json` and `c*_final_enhanced` in `results/advanced_volumes.npz` changed; the old values are listed here (0.779, 0.381, 0, 0, 0, 0).
- File: `run_advanced_improvements.py`.

### 1.7 Data path
- **Was:** `.../2026-10-12 Clase 4 TM/Plaquetas_microsc_electr`, which no longer exists; the app and the scripts could not find the data.
- **Is:** `.../2026-10-30 Clase 8 Segment/platelets/Plaquetas_microsc_electr`.
- Files: `app.py`, `test_nninteractive_platelets.py`, `run_advanced_improvements.py`.

### 1.8 Data description (CLAIM)
- **Was:** the test volume was «spatially disjoint along Z» from training; the data were 8-bit; donors under an NIH IRB; staining, voltage and resin details; nnU-Net trained for 250 epochs with 5-fold cross-validation and filters of 5000/64/30 voxels; isotropic resampling with cubic B-splines (order 3); nnInteractive trained on «more than 160,000 volumes».
- **Is (from Guay et al., the code and the training logs):**
  - The training volume is z 81–130, y 1073–1872, x 620–1419 and the test volume z 100–123, y 200–999, x 620–1419. They overlap in Z and X, not in Y. Same donor (Subject 1).
  - Images are 16-bit.
  - The IRB was the University of Arkansas for Medical Sciences; donors signed consent.
  - The preparation details were removed; the paper refers to Guay et al.
  - nnU-Net was trained on fold 0 only, for 51 epochs (best checkpoint at epoch 45), with filters of 150/25/15/15/8/4 voxels.
  - The interpolation is linear (`order=1`).
  - nnInteractive was trained on «more than 120 datasets».
- Also documented as limitations:
  - All prompts are simulated from the expert labels.
  - The «zero-click» seeded prompt used the expert object dilated by 8 voxels; fixed in section 1.13.
  - The enhancements were tested on one object per class.

### 1.9 References (CLAIM)
- **Removed:** «van den Brink H, et al. Quantitative 3D electron microscopy of human platelets in storage pool disorders. *J Thromb Haemost* 2022» could not be found.
- **Removed:** «Pokrovskaya 2021, *Platelets* 32(5):641–650, resting human platelets» does not exist as cited. The 2021 *Platelets* paper (32(5):608–617) is about mouse platelets and is no longer cited.
- **Corrected:** Guay et al. 2021 was missing two authors (Pokrovskaya ID, Storrie B). The DOIs of Pokrovskaya 2020, Nurden 2014 and Guay 2021 were added.
- **Not verified:** White JG, *Methods Mol Biol* 2004;272:47–63, marked «not verified» in the list.
- References were renumbered.

### 1.10 Training pseudo-Dice of nnU-Net (`app.py`)
- **Was:** `NNUNET_TRAIN_PLATELET50_DICE` = 91.59 / 90.79 / 87.79 / — / 82.65 / 88.95, labeled «validation scores». Classes 1–4 were shifted by one: 90.79 is class 3, not 2, and 87.79 is class 4, not 3. Also, nnU-Net's «validation» case was the training volume itself (`create_splits.py` puts `platelet_001` in both train and val), so these are training-set values.
- **Is:** the values of the best epoch (45) in the training log: 96.83 / 90.48 / 90.79 / 87.79 / 82.65 / 88.95. The comment says they are training-set values.

### 1.11 Slide 38 claim checked
On the largest dense granule of the test volume, the expert labeled 11,059 voxels. nnU-Net captured 3,851 (35 %), and nnInteractive with a box + 2 clicks gave 11,025 (Dice 90.7 %). The statement holds for that one granule, not for all of them.

### 1.12 Expert labels shown as model output (3D tab of `app.py`)
- **The «3D reconstruction refined with nnInteractive» panel pasted the expert's dense granules into the model's volume.** The code was `hybrid_vol[lbl_vol == 6] = 6` and `hybrid_vol[(lbl_vol == 5) ...] = 5`. Both panels were also «enriched» with dense-granule cores invented by an intensity threshold (`enrich_dense_cores_in_volume`). Screenshots of that panel (e.g., those from 27-oct) show expert labels as if the model had found them.
- **Fixed:** the left panel shows the expert labels as they are. The right panel, now titled «Modelo: nnU-Net + los objetos de nnInteractive (caja + 2 clics)», shows only model output.
- **Also fixed:**
  - In the single-organelle comparison, the nnU-Net panel was cut to the expert object dilated by 6 voxels. It now shows nnU-Net's own 3D object that overlaps the target most, scored against the whole expert object.
  - The topology envelope used the expert cell (`lbl_vol > 0`). It now uses the nnU-Net cell.
- **Not changed:** in the «live» tab, the dual-box + scribble preset still derives its XZ box and scribble from the expert object. This is a simulated prompt, the same as in the benchmark.

## 2. September project (`Plaquetas_microsc_electr`, class 8 folder)
Corrected the same day. The details are in `CORRECCIONES_2026-10-29.md` in that folder.

### 1.13 Zero-click prompt without expert labels, and re-run of the improvements
- **Was:** the «zero-click» prompt took nnU-Net's prediction inside the expert object dilated by 8 voxels, so the expert labels shaped the prompt.
- **Is:** the prompt comes from nnU-Net's whole 3D connected component that overlaps the target object most. The expert labels only choose which object is scored.
- **Re-run:** the dashboard packages were reinstalled in `.venv` (nninteractive, nnunetv2 2.8.1, torch 2.15, streamlit, plotly, tifffile...). `run_advanced_improvements.py` was run again on MPS; the previous `results/` are in `versiones/results_2026-10-29_*`.
- **Results:** every nnInteractive value is identical to before (box + 2 clicks, dual box, isotropic, topology). The zero-click prompt gives 88.1 % on the dense granule, 84.6 % on the core and 84.1 % on the α granule, as before, but 49.6 % on the mitochondrion and 29.0 % on the cell (before: 49.5 % and 75.6 %). On the same object, nnU-Net is now 71.0 % on the mitochondrion (was 70.4 %), 83.4 % on the OCS (was 83.7 %) and 24.1 % on the cell (was 88.7 %), because nnU-Net merges touching platelets into one object.

## 3. Not changed

- **`results/nninteractive_platelet_evaluation.png` needs no change.** It has no physical scale, and its Dice values match `metrics_summary.json` for the largest object of each class.
