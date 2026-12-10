# Reference: benchmarks, classes and data

The numbers to compare against, in one place. The reasoning and caveats behind
each are in [RESEARCH.md](RESEARCH.md); the code layout is in
[ARCHITECTURE.md](ARCHITECTURE.md).

## Gordon 2020

"Embedding Human Heuristics in Machine Learning for Probe Microscopy",
H:Si(100), scored on the authors' 648-image holdout (RESEARCH section 2):

| Model | Classes | Mean AUROC | Balanced acc. |
|---|---|---|---|
| Full-image CNN | 4 | 0.963 | 0.856 |
| CNN + LSTM, window W = 20, at full scan | 4 | 0.960 | 0.847 |
| W = 20 with cumulative averaging, no LSTM | 4 | 0.880 | 0.620 |
| Single scan line, 1D CNN, no averaging | 2 | 0.853 | 0.780 |
| Full-image CNN | 2 | 0.973 | not given |

- The windowed model's 0.960 / 0.847 is one prediction per image at the end
  of the scan. The full-image CNN is the baseline to match; `src/cnn.rs`
  rebuilds it as the control (`--model cnn`, the default).
- Their holdout is unaugmented and was never released. Our test split is cut
  from the augmented file, so the two sets of numbers are not directly
  comparable.

## Classes

The dataset stores six soft scores per image. `src/labels.rs` keeps only
images where every labeller agreed on a single state and maps them to the
paper's four classes:

| File category | Class |
|---|---|
| 0 asymmetries | 1 asymmetries/dimers |
| 1 individual atoms | 0 atoms |
| 2 dimers | 1 asymmetries/dimers |
| 3 rows | 2 rows |
| 4 tip change | dropped |
| 5 bad/blurry | 3 defects |

The category order follows the author's SPM-Toolbox and was checked by eye;
categories 0 and 1 are the least certain (RESEARCH 3.2). Class weights are
inverse frequency over the training split, computed at load time.

## Data

- File: `data/hsi100.npz` by default (`--data-path`, env `DATA_PATH`); the
  slurm scripts use `/data/hsi100.npz` inside the container. Raw heights and
  soft scores, built from the published `.mat` with `py/build_dataset.py`.
- 18,932 images of 128 x 128; 10,606 survive the label filter. With
  `--split-seed 42` that gives 7,316 train, 1,632 validation and 1,658 test
  images (RESEARCH 3.8).
- Split: file positions in chunks of 64 (`--split-chunk`) so augmented
  siblings stay on one side, 70/15/15 (`--train-ratio`, `--val-ratio`),
  shuffled by `--split-seed`.
- Preprocessing (`src/preprocess.rs`): per scan line, subtract a least-squares
  line and scale to unit variance. The divided-out standard deviation is kept
  as a log amplitude, fed to the causal model (`--model sequential`) with
  `--amplitude true`.
- 3,328 images carry a tip-change score. `--export-tip-changes` writes those
  in the validation and test splits, one image per scene, for hand labelling.

## This repo's results

Control CNN, one seed, test split scored once (RESEARCH 3.8):

| | Balanced acc. | Mean AUROC |
|---|---|---|
| Validation, best epoch | 0.804 | 0.953 |
| Test | 0.785 | 0.934 |

CNN against the causal model, three seeds, test split (RESEARCH 3.10, means
over seeds):

| Variant | Balanced acc. | Mean AUROC |
|---|---|---|
| CNN | 0.772 | 0.932 |
| CNN, flip and noise | 0.801 | 0.935 |
| Causal model (`sequential`), full | 0.753 | 0.926 |

The test split has been scored by nineteen runs since. Variants are chosen on
validation from here on.

Splice training, three seeds, validation split (RESEARCH 3.12):

| `--splice-prob` | 0 | 0.25 | 0.5 | 0.75 |
|---|---|---|---|---|
| Whole scans, mean AUROC | 0.94 | 0.94 | 0.93 | 0.92 |
| Whole scans, balanced accuracy | 0.75 | 0.77 | 0.76 | 0.74 |
| Class change, new class 32 lines after the cut | 0.26 | 0.50 | 0.60 | 0.66 |

The flag defaults to 0. Use 0.75 when following a change matters, 0.5 when
whole-scan accuracy does. Scores on hand-labelled real tip changes (`--tip-change-eval`) are not
in yet.
