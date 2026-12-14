# Progress

What has been done, oldest first. Each step names the section of
[RESEARCH.md](RESEARCH.md) that holds its numbers and the commit that
landed it. Open work is in [TODOS.md](TODOS.md).

## The first pipeline (to 2025-12)

A bidirectional transformer with one token per scan line, six classes and
plain accuracy, later with class weights, warmup, AdamW and early stopping.
It reached 66 % validation accuracy, and a weight decay and dropout sweep did
not move it (RESEARCH 3.5).

That number did not measure the paper's task: six classes against four, plain
accuracy against balanced accuracy and AUROC, a normalisation whose epsilon
exceeded the signal, no flattening, and a split that put augmented copies on
both sides (RESEARCH 1, 3.1 to 3.4).

## Rebuild to match Gordon 2020 (2026-11)

The repair order of RESEARCH 3.7, one change per step, in `3cd0247`: metrics,
a chunked split (`src/split.rs`), labels rebuilt from the published soft
scores (`src/labels.rs`, `py/build_dataset.py`), per-line flattening and
scaling (`src/preprocess.rs`), and the full-image CNN of the paper as control
(`src/cnn.rs`).

The CNN control on its first run: 0.934 mean AUROC and 0.785 balanced
accuracy on test, against the paper's 0.963 and 0.856 on its own holdout
(RESEARCH 3.8). Prediction files now carry each image's position (`b679be5`).

## Causal scan-line model (2026-11)

`CausalLineEncoder` (`src/sequential.rs`, `f4c2e2c`): a 1D convolutional
tokenizer per line, an optional log amplitude per line, a causal mask and a
loss on every line. It replaces the `vit-cnn-tokenizer` branch, whose mask
was inverted and whose CLS read-out cannot work causally (RESEARCH 3.9).

Against the CNN, three seeds each (`slurm/compare.nu`): 0.926 against 0.932
mean AUROC on whole test scans, 0.86 after 16 lines. The random start line
matters most among its parts (RESEARCH 3.10). The test split had been scored
by nineteen runs by then, and every training run since scores it too, so
variants are chosen on validation.

## Synthetic tip changes (2026-11)

`--splice-eval` scores a causal run on scans spliced from two images
(`src/splice.rs`, `5f295fb`). Trained on whole scans, the model keeps the old
class after a change: 0.21 balanced accuracy on the new class 32 lines after
the cut (RESEARCH 3.11).

## Training on splices (2026-12)

`--splice-prob` splices training batches and labels every line
(`76aaba4`, moved to the host in `337ed5d` after a Burn fusion panic on
CUDA). On validation, p = 0.75 gives 0.66 of the new class 32 lines after the
cut against 0.26 without splices, at a cost of 0.02 whole-scan AUROC
(RESEARCH 3.12). Recommended setting: 0.75 when following a change matters,
0.5 when whole-scan accuracy does. The flag itself defaults to 0.

## Real tip changes (in progress)

`--export-tip-changes` writes the tip-change images of the valid and test
chunks, one per scene (`src/tipchange.rs`, `20303a8`).
`tools/label-tip-changes.html` records where each change happens and the
state of each segment, several changes per image (`ac8eda8`).
`--tip-change-eval` scores a causal run on those labels with the splice
report, plus how often the prediction moves near a change and away from one
(`src/realchange.rs`, `6e04782`). No results yet; they go to RESEARCH 3.13.
