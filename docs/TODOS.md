# Open work

What is done is in [PROGRESS.md](PROGRESS.md); the reasoning behind each
item is in [RESEARCH.md](RESEARCH.md).

## Real tip changes (to become RESEARCH 3.13)

- [ ] Finish labelling the export in `tools/label-tip-changes.html` and put
      the CSV at `/share/rusty-tip/data/tip_change_labels.csv`.
- [ ] Score the splice runs on it: `slurm/tipchange_eval.nu` with
      `JOB_DIRS="splice_1253040 splice_1253115"`. The job ends with the
      `summarize_tipchange.nu` tables.
- [ ] Write the result up as RESEARCH 3.13, with how many changes had both
      states and enough clean lines to enter the splice report.

## Splice training

- [ ] Run p = 1; the gain had not saturated at 0.75 (RESEARCH 3.12).
- [ ] Add the spread over seeds to `slurm/summarize_splice.nu`. The
      difference between p = 0.5 and 0.75 is of the size three seeds can
      mislead about.

## Directions after that

From RESEARCH 4.3, most of them needing data other than this file:

- [ ] Tip-change detection as its own signal, to reset the history
      (direction 3), compared against what splice training already gives.
      Score it as a detector, with misses in the delay (RESEARCH 4.3, item 3).
- [ ] Per-line physical inputs beyond the log amplitude: Fourier amplitude,
      correlation with the previous line, forward/backward residual
      (direction 1).
- [ ] A causal temporal convolution as the cheap comparison for the
      transformer (direction 2).
- [ ] Synthetic lattices with a tip model and a switch of apex mid-scan
      (direction 4).
- [ ] Evaluation by held-out surface, which any claim of surface
      independence needs (direction 7). One surface so far.
- [ ] Labels that describe the tip rather than the surface's appearance
      (RESEARCH 4.2).
