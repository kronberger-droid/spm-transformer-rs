# Research: why the reproduction fell short, and what to build instead

Written 2026-11-11. Every source cited here is in the Zotero collection
"Line-wise tip-state classification" (key `6ZX5TQQG`, 58 items). No
literature outside that collection is used; the other inputs are this repo,
the scratch repo `transformer-line-classification`, the dataset file and the
cluster logs.

How far each claim was checked:

- **[read]** I read the full text (Gordon 2020, all 18 pages).
- **[measured]** Measured on `processed_data.npz` (SHA-256 `9c56e4c9…adbf`,
  identical on the cluster and in the old LFS history of the scratch repo) or
  taken from the cluster training logs. The scripts are in
  `py/dataset_checks/`; they need numpy and matplotlib, the cross-check
  (05) also scikit-learn.
- **[agent]** Measured by a research agent on the authors' published `.mat`
  file or quoted by it from a paper's source. Not rechecked by me.
- **[abstract]** Known from the abstract only. Treat as a pointer, not as a
  checked result.

## 1. Short version

This section and 3.1 to 3.7 describe the first pipeline, before the rebuild
in `3cd0247`. The results on the rebuilt one start at 3.8.

The 66 % was never a measurement of the paper's task, so there is no
reproduction gap to explain yet. Five things differ at once, and the
regularisation sweep could not have moved any of them:

1. The runs trained on six classes, the paper on four.
2. The repo reports plain accuracy, the paper balanced accuracy and class-mean
   AUROC.
3. The normalisation does not normalise: its epsilon is larger than the signal.
4. The data is raw and tilted; the paper flattens before normalising.
5. The labels are an argmax over soft multi-label scores, on images the paper
   threw out.

On top of that the split puts near-identical copies of 62 % of the validation
images into training, so 66 % is most likely an overestimate.

For the actual goal (online, history-aware, surface-independent) the
literature search found a gap: no follow-up to line-wise classification since
2020, and no tip-state paper that tests on a surface it was not trained on.
Section 4.1 says how that search was done and where it could have missed
something. The useful ideas are in section 4.

## 2. What the paper reports

All from Gordon 2020 [read] unless marked.

| Model (H:Si(100), 648 holdout images)     | Classes | Mean AUROC | Balanced acc. |
| ----------------------------------------- | ------- | ---------- | ------------- |
| Full-image CNN                            | 4       | 0.963      | 0.856         |
| CNN + LSTM, window W = 20, at full scan   | 4       | 0.960      | 0.847         |
| W = 20 with cumulative averaging, no LSTM | 4       | 0.880      | 0.620         |
| Single scan line, 1D CNN, no averaging    | 2       | 0.853      | 0.780         |
| Full-image CNN                            | 2       | 0.973      | not given     |

Points that matter for comparing against it:

- **The 0.960 / 0.847 target is one prediction per image at the end of the
  scan**, for the windowed model. The plain full-image CNN is at 0.963 / 0.856.
  That CNN is the baseline to match first.
- **Four classes:** individual atoms, asymmetries/dimers (merged), rows,
  generic defects. Tip changes were a separate hand label and are not one of
  the four.
- **Filtered labels.** Images "classified in multiple categories and/or the
  human classifiers did not perfectly agree upon" were removed: 6167 images
  became 3386 for train/test and 648 for the holdout.
- **The holdout is unaugmented and separate.** It was split off per original
  image before augmentation.
- **Preprocessing:** "flattening and scaling linescans to have mean of 0 and
  standard deviation of 1".
- **Single lines could not carry four classes.** A line through atoms and a
  line through rows look the same, and the varying scan sizes (3 nm to 80 nm)
  removed the spatial scale that could tell them apart. The authors fell back
  to two classes.
- **Zero-padding partial scans cost up to 12 % AUROC and 22 % balanced
  accuracy** at full size, and the padded network drifted late in the scan
  because it had learned to lean on early lines.
- **One surface only.** The conclusion says a new dataset and network are
  needed per surface and names unsupervised learning as the way out.
- The predecessor paper reports that the human labellers agreed on 78 % of the
  silicon set, which the authors offer as a tentative ceiling for unfiltered
  labels (Gordon 2019 [agent], from the arXiv source).

## 3. What the repo actually measured

### 3.1 Verified differences

| | Paper | This repo before `3cd0247` |
|---|---|---|
| Classes | 4 | **6** [measured: all 14 cluster logs print "Using 6 classes"] |
| Metric | balanced accuracy, mean AUROC | plain accuracy only (`src/bin/analyze.rs`, since removed) |
| Test set | 648 unaugmented, filtered, never released [agent] | random 15 % of the augmented file |
| Labels | single-state images only | argmax over soft scores |
| Flattening | yes | none |
| Line scaling | unit variance | epsilon-dominated, see 3.3 |
| Augmented copies across the split | impossible by construction | 62 % of validation images have a near-duplicate in train [measured, 3.2] |

`REFERENCE.md`, `PROGRESS.md` and `EXPERIMENTS.md` stated "4 classes
(auto-detected)" with weights `[2.845, 0.569, 1.478, 0.823]`. The logs
contradict that. Those four weights are what a merge of labels 1+2 and 4+5
would give, but no run used it; the runs used
`[1.896, 2.129, 0.462, 0.985, 2.369, 0.714]`.

### 3.2 The dataset

`processed_data.npz` [measured]: 18,932 images of 128 × 128, float32, labels
0 to 5 with shares 8.79 / 7.83 / 36.08 / 16.91 / 7.04 / 23.36 %.

- **Pre-augmented.** Related copies sit next to each other in file order,
  mostly in runs of four. This matches the published record, "Augmented
  Training Data of H:Si(100)", whose description names crops, pans, zooms,
  rotations and noise [agent].
- **Rows are scan lines in this file.** Adjacent rows differ twice as much as
  adjacent pixels inside a row (median ratio 2.06, above 1 in 96.5 % of
  images), and the strongest coherent full-width jump lies between rows, not
  columns, in 95 % of images. Rendered samples show the same: shears and line
  glitches are horizontal.
- **`py/mat_to_npz.py` does not reproduce this file.** Converting the
  published `.mat` with `py/build_dataset.py` gives images identical to
  `processed_data.npz` only after transposing each block, and labels equal to
  the argmax of the scores in every case [measured]. The old script skips
  that transpose, so the file on the cluster came from an earlier version of
  it. Use `py/build_dataset.py`, which measures the fast axis instead of
  assuming it.
- **No sign of arbitrary-angle rotation, but not settled.** The published
  record lists rotations among its augmentations [agent]. In this file the
  line-noise axis is the row axis in 95 % of images, and lattice orientations
  cluster at a few angles instead of spreading evenly. Class 3 is the
  exception at 85 %. Rotations by 180° or flips would be invisible to these
  tests; some 90° rotations in the remaining 5 % cannot be excluded.
- **The random split leaks.** With a 70/15/15 shuffle, 62 % of validation
  images have a training image within twelve file positions that correlates
  above 0.9 with them at full resolution (47 % above 0.95, 16 % above 0.99).
  A further 17 % of a 1500-image sample match a flipped neighbour. The shuffle
  here is numpy's with seed 42, not Burn's, so the Rust figure will differ
  slightly.
- **Near-duplicates disagree on the label.** Of the pairs above 0.9, 17 %
  carry different labels. That is a floor on label noise that no model can
  get under with these labels.
- **Labels are soft in the source.** The published `y` holds fractional scores
  per category, apparently means over human labellers. 56.1 % of images are
  strictly one-hot, 28.6 % are argmax ties (numpy picks the lowest index), 46
  have no score at all, and 17.6 % carry a tip-change score [measured].
- **Class order: asymmetries, atoms, dimers, rows, tip change, bad/blurry.**
  That is the order in an older toolbox by the same author (SPM-Toolbox, in
  the collection) [agent], and rendered unanimous examples agree with it:
  index 1 shows paired dots, index 2 one blob per dimer, index 3 stripes,
  index 5 blurred and broken images. Index 0 against index 1 is the least
  certain call; the sheet is `data/class_sheet.png`. The paper's merge is
  therefore 0+2, and the 1+2 merge behind the old "four class" weights would
  have joined atoms with dimers.

### 3.3 The normalisation bug

`normalize_per_scanline` in `src/data.rs`, since replaced by `flatten_line` in
`src/preprocess.rs`, computed `(x - mean) / (std + 1e-8)`. The data is in raw units of about 1e-9
[measured]:

| Per-row std, quantile | 1 % | 10 % | 50 % | 90 % | 99 % |
|---|---|---|---|---|---|
| Raw | 5.4e-10 | 9.5e-10 | 2.6e-9 | 1.5e-8 | 5.0e-7 |
| After the "normalisation" | 0.05 | 0.09 | 0.21 | 0.60 | 0.98 |

The median line reaches the model with a standard deviation of 0.21 instead
of 1, and 15 % of lines arrive below 0.1. My expectation, not tested, is that
this hurts most on flat terraces with small corrugation, where the lattice is
the only signal. `flatten_line` avoids the problem by not adding an epsilon.

### 3.4 Missing flattening

A straight ramp explains 26 % of a row's variance at the median, and more
than 56 % for a quarter of rows [measured]. After z-scoring such a line the
lattice signal is a small ripple on a ramp. Subtract a fitted line (or a
low-order polynomial) per scan line before scaling.

### 3.5 The sweep

Best validation accuracy per run, from the cluster checkpoints [measured]:

| Weight decay | Dropout | Best valid acc. | Train acc. at that epoch |
|---|---|---|---|
| 0.0 | 0.10 | 66.7 | 83.6 |
| 0.01 | 0.10 | 66.1 | 80.8 |
| 0.01 | 0.15 | 64.9 | 76.5 |
| 0.01 | 0.20 | 63.3 | 73.2 |
| 0.05 | 0.10 | 65.6 | 82.5 |
| 0.05 | 0.15 | 64.5 | 79.0 |
| 0.05 | 0.20 | 60.5 | 71.4 |
| 0.10 | 0.15 | 65.1 | 74.8 |

More regularisation lowered training and validation accuracy together, so the
limit is not regularisation strength. One possible reason, untested: with
near-duplicates on both sides of the split, part of the validation score is
memorisation, which regularisation removes.

### 3.6 The Python scratch repo

`transformer-line-classification` produced the "39 % / AUROC 0.66" baseline.
It trains on six classes, cuts every sample to a random prefix of 10 to 128
lines and zero-pads, which is the strategy the paper found worst. It is not
comparable to the Rust runs or to the paper. It does compute balanced accuracy
and macro AUROC, which is worth porting.

### 3.7 Order of repair

Each step is one change, so its effect is readable.

1. **Metrics.** Balanced accuracy, class-mean one-vs-rest AUROC and a
   confusion matrix on validation and test.
2. **Split by group.** Keep contiguous chunks of file order together so
   siblings never straddle the split. Expect the number to drop.
3. **Labels.** Rebuild from the published `.mat`: keep strictly one-hot
   images without a tip-change score, resolve the row order, merge to the
   paper's four classes. Roughly 10.6k images survive [agent].
4. **Preprocessing.** Per-line detrend, then unit variance (without an
   additive epsilon in the end, see 3.3).
5. **A small 2D CNN on full images.** This is the control that separates data
   from architecture. The paper's version reaches 0.963 / 0.856 on its clean
   holdout; on this file the ceiling is unknown because that holdout was not
   released, so the CNN defines the reference for everything after it.
6. **Only then the sequence model**, compared against that CNN.

### 3.8 Control result (2026-11-11)

Steps 1 to 5 are implemented (`src/labels.rs`, `src/split.rs`,
`src/preprocess.rs`, `src/metrics.rs`, `src/cnn.rs`) and the CNN control has
run once: slurm job 980709 on an L40S, seed 42, learning rate 1e-3, results in
`/share/rusty-tip/data/checkpoints/control_cnn/20261111_160852_j980709`.

Data after the label filter: 10,606 of 18,932 images; 7,316 train, 1,632
validation, 1,658 test. The validation split holds only 60 atom images.

| | Balanced acc. | Mean AUROC |
|---|---|---|
| Validation, best epoch (7 of 15) | 0.804 | 0.953 |
| **Test, scored once** | **0.785** | **0.934** |
| Gordon 2020 full-image CNN, own holdout | 0.856 | 0.963 |

Test confusion matrix (rows true, columns predicted):

| | atoms | asym./dimers | rows | defects | recall |
|---|---|---|---|---|---|
| atoms | 111 | 5 | 1 | 11 | 0.87 |
| asymmetries/dimers | 62 | 489 | 29 | 50 | 0.78 |
| rows | 10 | 42 | 190 | 32 | 0.69 |
| defects | 27 | 66 | 31 | 502 | 0.80 |

Per-class AUROC: atoms 0.973, asymmetries/dimers 0.914, rows 0.911, defects
0.936.

Reading it:

- The pipeline is sound. The same data that gave 66 % plain accuracy on six
  classes gives a result within 0.03 AUROC and 0.07 balanced accuracy of the
  paper's.
- The two test sets differ, so the remaining gap is not attributable. Theirs
  is unaugmented and was never released; ours is cut from the augmented file.
  They may also report a three-model ensemble. One seed was run here, so the
  spread between seeds is unknown.
- The model overfits from epoch 7 on: training loss falls to 0.15 while
  validation loss rises from 0.53 to 0.84. No augmentation is applied at
  training time. That is the obvious lever if the control should move closer
  (tried in 3.10: balanced accuracy up by 0.03, AUROC unchanged).
- 0.934 / 0.785 on this test split was the first reference for the sequence
  model. The comparison that followed, 3.10, uses a CNN over three seeds and
  the causal model (`MODEL=sequential`) instead.

Checks on this run:

- scikit-learn reproduces balanced accuracy, macro one-vs-rest AUROC and the
  confusion matrix from the run's prediction files to six decimals
  (`py/dataset_checks/05_crosscheck_predictions.py`).
- The `position` column of this run's prediction files is wrong: the loader
  ran with eight workers and does not keep dataset order. Fixed afterwards by
  carrying the position through the batch; use targets and logits from job
  980709, not positions.
- One seed. `--seed` also drove the split in this run and nothing seeded the
  weights. `--split-seed` now exists for a fixed split across seeds.
- The test split has been scored once. Further tuning of the CNN selects on
  validation only.

### 3.9 The `vit-cnn-tokenizer` branch

That branch (on GitHub and checked out on the cluster, not merged here) adds
a per-line `CnnTokenizer` and a `SequentialScanLineEncoder` with a causal
mask. It was abandoned for `CausalLineEncoder` (3.10), which avoids both of
its faults:

- **The mask is inverted.** `create_causal_mask` sets `true` on and below
  the diagonal. Burn's attention fills scores with the minimum float where
  the mask is `true` (`burn-nn` 0.19.1, `mha.rs`, `attn_weights`), so `true`
  means "may not attend". Each position therefore sees only later lines, and
  the last one sees nothing. `generate_autoregressive_mask` in `burn-nn`
  gives the intended mask.
- **The read-out is a CLS token at position 0.** With a correct causal mask
  that token sees only itself, and the classifier would get no input. It
  trained on the branch only because the inverted mask let position 0 see the
  whole scan. A causal model has to read out from the lines themselves: the
  last one, or better every one with a loss on each (4.3, direction 2).

It also still carries the old pipeline (six classes, `1e-8` epsilon, random
split, plain accuracy).

After the chunked split, 13 % of validation images still have a training
image correlated above 0.9 (0.1 % above 0.99), down from 62 % (16 %). Those
pairs sit about 100 file positions apart and share a class in only 80 % of
cases, on labels that were already filtered to unanimous ones
(`py/dataset_checks/04_split_leakage.py`).

### 3.10 CNN against the causal scan-line model (2026-11-11)

Slurm array 980881 on A40 GPUs, `slurm/compare.nu`: six variants, three
seeds each (1, 2, 3), one split (`--split-seed 42`). Results in
`/share/rusty-tip/data/checkpoints/compare_980881`; `slurm/summarize.nu`
prints the tables. Values are means over seeds on the test split, ± half the
range between seeds.

| Variant | Balanced acc. | Mean AUROC |
|---|---|---|
| CNN | 0.772 ± 0.004 | 0.932 ± 0.002 |
| CNN, flip and noise | 0.801 ± 0.006 | 0.935 ± 0.004 |
| Causal model, full | 0.753 ± 0.009 | 0.926 ± 0.002 |
| Causal, no flip or noise | 0.735 ± 0.016 | 0.922 ± 0.006 |
| Causal, no amplitude input | 0.741 ± 0.019 | 0.919 ± 0.010 |
| Causal, always from line 0 | 0.719 ± 0.015 | 0.917 ± 0.002 |

The full causal model by number of lines seen:

| Lines | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 96 | 128 |
|---|---|---|---|---|---|---|---|---|---|
| Balanced acc. | 0.57 | 0.60 | 0.63 | 0.67 | 0.68 | 0.71 | 0.74 | 0.75 | 0.75 |
| Mean AUROC | 0.80 | 0.81 | 0.83 | 0.85 | 0.86 | 0.89 | 0.92 | 0.93 | 0.93 |

Reading it:

- At the full scan the causal model is 0.006 AUROC and 0.02 balanced
  accuracy behind the CNN, and 0.05 balanced accuracy behind the augmented
  CNN. It is a causal model on line tokens against a 2D network that sees the
  whole image, with untuned hyperparameters.
- It is usable early: after 16 lines, an eighth of the scan, it has 0.86
  AUROC, and after 64 lines it is within 0.01 AUROC of its final value. Four
  classes from one line give 0.80 AUROC; Gordon 2020 reports 0.853 for two
  classes from one line.
- The random start line is the piece that matters most: without it the model
  loses 0.034 balanced accuracy at the full scan and between 0.03 and 0.07
  at every shorter length. That is above the spread between seeds.
- The amplitude input helps early (0.03 to 0.04 balanced accuracy between 4
  and 16 lines) and makes no measurable difference at the end. Flip and noise
  help by about 0.02. Both effects are of the size of the spread between
  seeds; treat them as likely, not shown.
- Augmentation lifts the CNN's balanced accuracy by 0.03 and leaves its
  AUROC unchanged.

Limits: one dataset and one surface, so nothing here says anything about
surface independence. The test split has now been scored by nineteen runs;
choose between variants on validation from here on. The model is still
trained on per-image labels, so it has never seen a tip change inside a scan.

### 3.11 Synthetic tip changes (2026-11-11)

`spm-transformer --splice-eval <run>` scores a trained causal model on
spliced test scans (`src/splice.rs`): lines above a cut from one scan, lines
below from another, cut at line 32, 48, 64, 80 or 96. One splice per test
scan with a partner of a different class ("change", 1658 scans) and one with
a partner of the same class ("control"). Partners come from a different chunk
of the file. Run on the twelve causal models of 3.10; means over three seeds.
`slurm/summarize_splice.nu` prints the tables.

Full causal model, class change:

| Lines after the cut | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| Predicts the new class (balanced) | 0.14 | 0.14 | 0.15 | 0.17 | 0.19 | 0.21 |
| Same lines with nothing in front | 0.59 | 0.61 | 0.63 | 0.65 | 0.67 | 0.67 |

Of the scans classified correctly on the last line before the cut (75 %),
76 % have not settled on the new class 32 lines later, and 59 % of all
spliced scans still predict the old class at that point. Where the model
does switch, it takes a median of 5 lines.

Reading it:

- The model does not follow a tip change. The lines after the cut carry the
  information: with nothing in front of them the same model gets 0.59 from
  one line and 0.67 from 32. With the old scan in front it gets 0.14 and
  0.21, below the 0.25 of guessing, since it keeps predicting the old class.
- It reacts to a class change about as often as to a change of scene alone:
  the prediction moves within 8 lines in 24 % of the change splices and in
  18 % of the controls.
- None of the switches of 3.10 matters here. Amplitude input, augmentation
  and the random start line leave these numbers within 0.02.
- On the control, accuracy 32 lines after the cut is 0.74, the level of an
  unspliced scan at that length. A new scene alone does not hurt.

This is the behaviour Gordon 2020 describes for cumulative averaging, and it
follows from the training data: every scan has one label, so trusting the
history is always right. Two ways out, not exclusive: train on splices with
per-line labels, or detect the change separately and reset the history, for
which the fresh-start row is the ceiling.

Caveats: a splice changes area, lattice angle and scale along with the class,
and real tip changes keep the area. Lines are flattened and scaled one by
one, so the height jump of a real tip change is absent on both sides. The
3,328 images of the file with a tip-change label are real examples and have
not been used.

### 3.12 Training on splices (2026-12-10)

`--splice-prob p` splices a training batch with probability p: below a cut
anywhere in lines 16 to 112, every scan continues with the next scan of the
shuffled batch, and the per-line labels switch at the cut. Partners of the
same class stay in, so a change of scene alone is not rewarded. Everything
else is the causal model of 3.10. Four values of p, three seeds each, slurm
jobs 1253040 and 1253115 (`slurm/splice_train.nu`; the second reran four
tasks that died on a Burn fusion bug, fixed by splicing on the host). All
numbers are on the validation split, means over seeds, from
`nu slurm/summarize_splice.nu --valid`.

| p | 0 | 0.25 | 0.5 | 0.75 |
|---|---|---|---|---|
| Whole scans, mean AUROC | 0.94 | 0.94 | 0.93 | 0.92 |
| Whole scans, balanced accuracy | 0.75 | 0.77 | 0.76 | 0.74 |
| Class change, new class 1 line after the cut | 0.16 | 0.28 | 0.35 | 0.42 |
| Class change, new class 8 lines after | 0.20 | 0.41 | 0.51 | 0.57 |
| Class change, new class 32 lines after | 0.26 | 0.50 | 0.60 | 0.66 |
| Same lines with nothing in front, 32 lines | 0.72 | 0.71 | 0.73 | 0.72 |
| Right before the cut, not switched within 32 | 0.72 | 0.46 | 0.33 | 0.28 |
| Median delay, lines (per seed) | 6, 4, 3 | 3, 3, 2 | 2, 3, 2 | 3, 2, 2 |
| Prediction moved within 8 lines, class change | 0.27 | 0.46 | 0.56 | 0.63 |
| Prediction moved within 8 lines, same class | 0.20 | 0.25 | 0.30 | 0.34 |
| Same class, accuracy 32 lines after | 0.71 | 0.76 | 0.76 | 0.77 |

Reading it:

- The failure of 3.11 was the training data. With p = 0.75 the model gets
  0.66 of the new class right 32 lines after the cut, against 0.72 for the
  same lines on their own and 0.26 without splices. Where it switches, it
  takes two to three lines.
- It reacts to the class, not only to the new scene. A class change moves
  the prediction within 8 lines about twice as often as a same-class splice
  (0.63 against 0.34); without splices the two were hard to tell apart (0.27
  against 0.20). The extra moves on same-class splices are mostly
  corrections: accuracy there rises from 0.71 to 0.77.
- The cost on whole scans is small and grows with p: 0.01 AUROC at 0.5,
  0.02 at 0.75. Balanced accuracy does not move beyond what three seeds
  resolve.
- The gain has not saturated at 0.75 (0.60 to 0.66 at 32 lines from 0.5).
  p = 1 was not run.

On this data the causal transformer is the architecture to carry forward:
on whole scans it is level with the CNN of 3.10, and with splice training
it follows a change inside a scan, which the CNN cannot by construction.
Recommended from now on: p = 0.75 when following a change matters, 0.5 when
whole-scan accuracy does (the flag itself defaults to 0).

Caveats: the caveats of 3.11 hold; splices are not real tip changes. The
file has 3,328 real tip-change images; those in the validation and test
chunks, one per scene, are the next test. Spread over seeds is not in
the summary; the differences between 0.5 and 0.75 are of the size that
three seeds can mislead about.

## 4. Toward online, surface-independent classification

### 4.1 Where the field is

How the search was done [agent]: forward citations of Gordon 2020, Gordon
2019, Rashidi 2018, Alldritt 2022 and Krull 2020 through OpenAlex (310 unique
citing works), screened by title and abstract, plus keyword queries. The
arXiv keyword search was rate-limited after three queries. A paper that does
line-wise or cross-surface work without saying so in its abstract, or a
preprint not yet indexed, would have been missed. Read "not found" below with
that in mind.

- **No successor to line-wise classification was found.** None of the 27
  indexed papers citing Gordon 2020 mentions partial scans, scan lines or a
  rolling window in its abstract. Later work uses full images inside
  automation stacks: Diao 2023, Zhu 2024, Okuyama 2025 [abstract].
- **No tip-state paper was found that holds out a surface.** Gordon 2019 retrains per surface
  [abstract]. The closest is Kolev 2026, which adapts a defect classifier to an
  unseen surface from as little as one labelled example [abstract].
- **Hand-built cues compete with trained models.** Barker 2024 matches a
  trained classifier on two silicon surfaces by template matching against one
  reference image, and works where supervised training was not possible
  [abstract].
- **Frequency and scan-direction inputs beat a plain transformer.** Li 2026
  feeds a spatial view, a Fourier-amplitude view and a scan-line high-pass
  view to a CNN with row-wise and column-wise sequence layers, and reports
  beating CNN, Transformer and Mamba baselines on full images [abstract].
- **Agents do not replace the criterion.** Cheng 2026 has LLM agents condition
  tips end to end, scores tip quality after the fact with a Bragg-peak
  contrast measure, and reports no calibrated confidence [abstract; the report
  already cites it].

### 4.2 The label space has to change first

Atoms, dimers and rows are appearances of one surface under different tips.
A model trained on those names cannot be surface-independent, whatever its
architecture; Gordon 2020 says as much [read]. Surface-independent targets
would be properties of the tip: sharp, blunt, multiple apex, unstable, plus a
per-line "tip changed here" event. The Nottingham set can still serve as a
pretraining and sanity-check set, but the target task needs labels of that
second kind, from your own logs or from simulation.

### 4.3 Directions, by payoff against effort

1. **Physically motivated inputs per line and per window.** Low effort.
   Detrended line, its Fourier amplitude (shift-invariant along the fast axis,
   and it exposes the lattice period), correlation with the previous line,
   and the forward/backward residual. Expressing lengths in lattice periods or
   feeding the pixel size as an input removes the scan-size ambiguity that
   limited Gordon's single-line model. Support: Barker 2024, Li 2026,
   Narasimha 2024 (image quality as Fourier peak intensity), Cheng 2026
   [abstract]. Forward/backward agreement as a tip cue in STM has no published
   validation; the nearest are AFM uses (Kubo 2023, Liu 2026, Pan 2026)
   [abstract]. The Nottingham file has one channel, so this needs your own
   data. The report's outlook also names step heights and contrast. Both need
   the physical height scale, which per-line unit-variance scaling throws
   away: keep each line's standard deviation (in nanometres, as a logarithm)
   as an extra input next to the scaled line (done as `--amplitude`, 3.10). A
   step of known height is then
   a calibration feature, and corrugation amplitude is the contrast. I found
   no paper using either as a tip-state input.
2. **A convolutional front end and a causal model with a loss on every
   line.** Done, see 3.10; the temporal convolution and ROCKET below are
   still open. One linear projection of a 128-pixel line is
   not shift-invariant, so a lattice shifted by a pixel is a new pattern to
   learn; a 1D convolutional stem fixes that. Gordon's working design was a
   2D CNN over 20 lines followed by an LSTM [read]. Transformers trained from
   scratch on small data need locality bias or heavy augmentation (Lee 2021,
   Steiner 2021), and simple models have beaten them on time series (Zeng
   2022) [abstract]. A causal temporal convolution (Bai 2018) is the cheap
   comparison; ROCKET (Dempster 2019) is a near-free baseline [abstract].
   Supervising every line, not only the last, avoids the early-line drift
   Gordon describes.
3. **Tip-change detection as its own module.** Low effort, and the search
   found nothing on it. Gordon notes that spikes in the single-line network's output mark
   tip changes but had no labels to quantify it [read]. A change statistic on
   line-to-line residuals can reset the classifier's history. The nearest
   published idea is a Kalman filter along the slow axis with per-line
   diagnostics, built for reconstruction (Reddy 2026) [abstract].
   Two things to build in from the start (added 2026-12-14, not tested):
   - A change is relative to a reference. That can be the earlier part of the
     same scan, or a frame taken before the tip was treated, fed in first.
   - Score it as a detector. Set the threshold at a fixed false-alarm rate on
     scans without a change, and let a miss or an early trigger cost all the
     lines left in the scan. The median delay of 3.11 and 3.12 counts only
     the scans where the model switched, so it says nothing about misses.
4. **Synthetic data with a tip model.** Medium effort, largest upside for
   surface independence. Generate lattices (Choudhary 2021 offers simulated
   images of 716 materials), convolve with a chosen apex (single, double,
   blunt), switch apex mid-scan, add scan artefacts. Labels and tip-change
   positions come free and exact. Precedents: Kolev 2025 trains from 36 real
   images through a physics-informed pipeline, Zhao 2026 provides explicit
   artefact functions, Millan-Solsona 2026 and Kocur 2023 train on synthetic
   AFM data only, Tobin 2017 for the randomisation idea [abstract]. Risk:
   electronic contrast in STM is not a geometric convolution (Villarrubia 1997
   is geometric), so the simulated-to-real gap is open.
5. **Self-supervised pretraining on your own unlabelled scans.** Medium
   effort. Mask lines or patches and reconstruct them (He 2021, Nie 2022), or
   predict the backward trace from the forward one, which Pan 2026 uses as its
   training signal for AFM [abstract]. In-domain pretraining beat generic
   pretraining in microscopy (Stuckner 2022), and generic vision foundation
   models did not transfer across microscopy datasets (Fuster-Barceló 2026)
   [abstract]. No such model exists for SPM.
6. **Confidence.** Low effort once a model exists. A small ensemble plus
   temperature scaling (Lakshminarayanan 2016, Guo 2017), judged on held-out
   surfaces because that is where confidence fails (Ovadia 2019). For "decide
   as early as is safe", a stopping head (Rußwurm 2019) or a second-stage
   check (Schäfer 2019); Renault 2024 benchmarks these [abstract]. Nobody has
   reported calibration for SPM tip classification.
7. **Evaluation by surface and session.** Low effort, required for the claim.
   Hold out whole surfaces for model selection and for testing (Gulrajani
   2020, Koh 2020) [abstract].
8. **Termination (CO, CuOx).** Highest effort. The apex can be read from a
   known feature such as an adsorbed CO (Welker 2012, Hofmann 2014), and
   Auto-CO-AFM is the one ML implementation (Alldritt 2022) [abstract]. That
   needs a reference feature in view, so it fits a dedicated check better than
   arbitrary scan lines.

### 4.4 On keeping the transformer

Written before 3.8 to 3.12, which have since settled it on this data: the
causal transformer is the one to carry forward (3.12). The temporal
convolution has not been run.

Nothing above rules a transformer out. It rules out this input pipeline and
this benchmark as evidence either way. With a convolutional stem, causal
masking and per-line loss it is one candidate next to a temporal convolution,
and the comparison only means something after the steps in 3.7.

## 5. Not verified

- The class behind each label index.
- The leakage figure for Burn's own shuffle; 62 % is from a numpy shuffle
  over the same file.
- Whether the file contains 90° rotations.
- The absence claims in 4.1, which rest on abstract screening.
- Everything marked [abstract]. Read the paper before building on it. Barker
  2024 carries the top-ranked direction and has a PDF in the collection, so
  it is the first to read.
- `README.md`, `REFERENCE.md`, `PROGRESS.md` and `EXPERIMENTS.md` said four
  classes and carried estimated scores with no source. On 2026-12-10 the
  first and third were rewritten from this file and the other two removed.

## 6. Sources

All in Zotero collection `6ZX5TQQG`.

SPM tip state and automation: Gordon 2020 (10.1088/2632-2153/ab42ec);
Gordon 2019 (10.1063/1.5099590); dataset "Augmented Training Data of
H:Si(100)" (10.25412/iop.9767282.v1); SPM-Toolbox
(github.com/OGordon100/SPM-Toolbox); Rashidi 2018 (10.1021/acsnano.8b02208);
Krull 2020 (10.1038/s42005-020-0317-3); Alldritt 2022
(10.1016/j.cpc.2021.108258); Barker 2024 (10.1021/acsnano.3c10597); Barker
2025 (10.3762/bjnano.16.99); Li 2026 (10.1088/1361-6501/aeb965); Diao 2023
(10.35848/1882-0786/acecd6); Wang 2021 (10.1021/acs.jpca.0c10731); Zhu 2024
(10.1021/jacs.4c11674); Okuyama 2025 (10.1021/acs.nanolett.5c04982); Cheng
2026 (arXiv:2609.27302); Diao 2026 (arXiv:2602.20669); Narasimha 2024
(10.1063/5.0185362); Liu 2025 (10.1021/acsnano.4c18760).

Tip shape, artefacts, trace/retrace: Villarrubia 1997 (10.6028/jres.102.030);
Matsunaga 2023 (10.1038/s41598-022-27057-2); Welker 2012
(10.1126/science.1219850); Hofmann 2014 (10.1103/physrevlett.112.066101);
Kubo 2023 (10.2142/biophysico.bppb-v20.0006); Liu 2026
(10.1109/3m-nano69510.2026.11760001); Pan 2026 (10.1038/s41467-026-76973-8);
Reddy 2026 (arXiv:2609.10638).

Data strategies: Kolev 2025 (arXiv:2510.25921); Kolev 2026
(10.1088/2632-2153/ae520e); Zhao 2026 (arXiv:2609.36639); Millan-Solsona 2026
(10.1038/s41467-026-70421-3); Kocur 2023 (10.1016/j.ultramic.2022.113666);
Joucken 2022 (10.1103/physrevmaterials.6.123802); Choudhary 2021
(10.1038/s41597-021-00824-y); Stuckner 2022 (10.1038/s41524-022-00878-5);
Shen 2024 (arXiv:2410.12562); Fuster-Barceló 2026 (arXiv:2602.08505); He 2021
(arXiv:2111.06377); Tobin 2017 (arXiv:1703.06907).

Sequence models and early classification: Nie 2022 (arXiv:2211.14730); Zeng
2022 (arXiv:2205.13504); Bai 2018 (arXiv:1803.01271); Dempster 2019
(arXiv:1910.13051); Ismail Fawaz 2019 (arXiv:1909.04939); Lee 2021
(arXiv:2112.13492); Steiner 2021 (arXiv:2106.10270); Rußwurm 2019
(arXiv:1901.10681); Schäfer 2019 (arXiv:1908.03405); Renault 2024
(arXiv:2406.18332); Goswami 2024 (arXiv:2402.03885); Yan 2025
(10.1109/ijcnn64981.2025.11229307).

Confidence and generalisation: Guo 2017 (arXiv:1706.04599); Lakshminarayanan
2016 (arXiv:1612.01474); Ovadia 2019 (arXiv:1906.02530); Sensoy 2018
(arXiv:1806.01768); Angelopoulos 2021 (arXiv:2107.07511); Ghosh 2021
(10.1038/s41524-021-00569-7); Gulrajani 2020 (arXiv:2007.01434); Koh 2020
(arXiv:2012.07421).
