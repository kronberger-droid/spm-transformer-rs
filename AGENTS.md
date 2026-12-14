# Instructions for coding assistants

Read [docs/RESEARCH.md](docs/RESEARCH.md) first, then
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the code and
[docs/TODOS.md](docs/TODOS.md) for what is open.
[docs/README.md](docs/README.md) lists the rest.

## The project in brief

Line-wise tip-state classification from STM scan lines, four classes, on the
H:Si(100) data of Gordon 2020. The causal scan-line transformer
(`--model sequential`, `src/sequential.rs`) is the model carried forward:
level with the paper's CNN on whole scans, and with `--splice-prob` it
follows a tip change inside a scan (RESEARCH 3.12). The current work scores it
on hand-labelled real tip changes (`--tip-change-eval`).

## Rules

- Numbers come from RESEARCH.md, from a run's output, or from the code. Do
  not estimate a result and do not carry one over from an older doc.
- Choose between variants on the validation split. The test split has been
  scored by many runs already; `--splice-split valid` exists for this reason.
- Compare a model against the CNN control on the same split
  (`--split-seed 42`, `--split-chunk 64`), over several seeds.
- Cite only literature already in RESEARCH.md section 6 or, for the methods
  the model is built from, in `figures/style.typ`.
- The dataset `hsi100.npz` lives on the cluster under `/share/rusty-tip/data`,
  not in the repo. Locally, check what compiles and what the tests cover;
  training runs go through `slurm/`.
- New cluster jobs follow `slurm/control.nu`, `compare.nu` and
  `splice_train.nu`; tables over runs follow the `summarize*.nu` scripts.
- On CUDA, Burn 0.19's fusion panicked at random on `select` and `cat` inside
  the training step; the splice is done on the host for that reason (see
  `Augment::apply` in `src/main.rs`).

## Checks

```sh
cargo build --release
cargo test
cargo clippy
```

Build with `--features cuda` for the GPU backend; without it the binary
runs on NdArray.
