# spm-transformer

Tip-state classification from STM scan lines, in Rust with
[Burn](https://burn.dev). The goal is a model that reads a scan line by line
and says, after every line, which of four tip states the image shows:
individual atoms, asymmetries/dimers, rows, or defects. When the tip changes
inside a scan, the prediction should follow.

The data and the baseline come from Gordon et al. 2020, "Embedding human
heuristics in machine-learning-enabled probe microscopy"
(doi:10.1088/2632-2153/ab42ec), on their H:Si(100) dataset.

## Where it stands

- The pipeline follows Gordon 2020: four classes, single-state images only,
  a split that keeps runs of augmented copies together, per-line flattening, and
  balanced accuracy and class-mean AUROC as metrics. Their full-image CNN is
  the control.
- The causal scan-line transformer (`--model sequential`) is level with that
  CNN on whole scans, about 0.93 mean AUROC on the test split, and usable
  early: 0.86 AUROC after 16 of 128 lines.
- Trained on spliced scans (`--splice-prob`), it follows a change of class
  inside a scan; where it switches, it takes two to three lines.
- In progress: scoring it on real tip changes, labelled by hand.

[`docs/RESEARCH.md`](docs/RESEARCH.md) has every result with its job, seeds
and caveats.

## Build and run

```sh
nix develop            # toolchain from flake.nix
cargo build --release  # NdArray backend, CPU
cargo build --release --features cuda
```

The binary `spm-transformer` reads `data/hsi100.npz` by default
(`--data-path`). That file is built from the published dataset with
`py/build_dataset.py` and lives on the cluster, not in the repo. The training
and data options can also be set through an environment variable of the same
name in capitals (`MODEL`, `SPLICE_PROB`, ...); `--subsample` and the
evaluation and export options are flags only. `spm-transformer --help` lists
them.

```sh
# Train. --model is cnn (default), transformer or sequential.
spm-transformer --model sequential --splice-prob 0.75 --amplitude true \
  --flip true --noise-std 0.1 --learning-rate 3e-4 --warmup-epochs 3

# Score a trained causal run on spliced scans. Choose variants on valid.
spm-transformer --splice-eval <run dir> --splice-split valid

# Export the real tip changes of valid and test for hand labelling.
spm-transformer --export-tip-changes tip_changes_export.json

# Score a trained causal run on the hand labels.
spm-transformer --tip-change-eval <run dir> --tip-labels tip_change_labels.csv
```

A run writes its directory under `--checkpoint-base-dir`: `config.json`, the
model, `metrics.csv`, `results.json` and the predictions per split. The two
evaluation modes accept only `sequential` runs.

Labelling happens in `tools/label-tip-changes.html`, a single page that opens
the export in a browser and downloads the labels as CSV.

## Cluster

The jobs in `slurm/` are Nushell scripts for sbatch. They build inside the
apptainer image and take the checkout from `CODE_DIR`, except `build.nu`,
which always uses `~/rust/spm-transformer-rs`.

| Script | Does |
| --- | --- |
| `build.nu` | build the CUDA binary |
| `control.nu` | build and train one run |
| `compare.nu` | CNN against causal model, six variants, three seeds |
| `splice_train.nu` | causal model at four splice probabilities, scored on spliced valid scans |
| `export_tip_changes.nu` | write the tip-change export |
| `tipchange_eval.nu` | score every run of the given jobs on the hand labels |
| `summarize.nu`, `summarize_splice.nu`, `summarize_tipchange.nu` | tables over seeds, run locally with `nu` |

## Layout

```
src/main.rs        CLI, training loop, the evaluation modes
src/data.rs        load, label filter, split, preprocessing, batching
src/labels.rs      soft scores to four classes, class weights
src/split.rs       chunked train/valid/test split
src/preprocess.rs  line flattening, unit variance, log amplitudes
src/cnn.rs         ImageCnn, the Gordon 2020 control
src/model.rs       Scans, Classifier, ScanLineEncoder (bidirectional)
src/sequential.rs  CausalLineEncoder
src/metrics.rs     balanced accuracy, AUROC, confusion
src/splice.rs      synthetic tip changes and their report
src/tipchange.rs   export of real tip changes
src/realchange.rs  scoring on hand-labelled tip changes
py/                dataset build and the checks behind RESEARCH.md
tools/             tip-change labelling page
slurm/             cluster jobs
docs/              notes, see docs/README.md
figures/           overview and model internals (Typst, model.pdf)
AGENTS.md          rules for coding assistants (CLAUDE.md imports it)
```

[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) draws the pipeline and the
causal model; [`docs/README.md`](docs/README.md) lists the other notes.
