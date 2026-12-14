# Architecture

The code as it stands. One binary, `spm-transformer`, runs in four modes chosen by its arguments: training (the
default), splice evaluation, tip-change evaluation and the tip-change export.
The Nushell scripts in `slurm/` start these modes on the cluster.

![Overview: a scan is cut into lines, each line becomes a token, a causal
transformer gives a class after every line](../figures/architecture.svg)

The overview is drawn in `figures/architecture.typ`, the layers with their
shapes and parameter counts in `figures/internals.typ`; both share
`figures/style.typ`. `figures/model.pdf` holds the two pages. Rebuild with
`typst compile figures/architecture.typ figures/architecture.svg` and
`typst compile figures/model.typ`.

## Pipeline

```mermaid
flowchart TD
    NPZ[("hsi100.npz<br/>raw heights + soft scores")]

    subgraph LOAD["data::load"]
        LBL["labels::class_of<br/>6 categories to 4 classes,<br/>single-state images only"]
        SPL["split::assign_chunks<br/>runs of neighbours stay together"]
        PRE["preprocess::flatten_lines<br/>LSQ line removal, unit variance<br/>+ log amplitude per line"]
        SPL --> LBL --> PRE
    end
    NPZ --> SPL
    PRE --> SPLITS["Splits: train / valid / test<br/>+ class weights"]

    ARGS{{"main: Args (clap + env)"}}
    ARGS -->|default| TRAIN
    ARGS -->|"--splice-eval run_dir"| SEVAL
    ARGS -->|"--tip-change-eval + --tip-labels"| TEVAL
    ARGS -->|"--export-tip-changes"| EXPORT

    subgraph TRAIN["train()"]
        DL["STMDataset / STMBatcher<br/>Scans: lines [B,L,128], amplitudes [B,L]"]
        AUG["Augment::apply<br/>splice (p = --splice-prob, cut 16..112, on host)<br/>random start line, flip fast axis, noise<br/>gives per-line targets [B,L]"]
        MODEL{{"ModelKind"}}
        CNN["ImageCnn<br/>Gordon 2020 control"]
        ENC["ScanLineEncoder<br/>CLS token, bidirectional"]
        SEQ["CausalLineEncoder<br/>see model diagram"]
        LOSS["weighted CrossEntropy<br/>forward_lines: loss on every line<br/>forward: loss on last line"]
        OPT["AdamW + linear warmup<br/>early stop on valid AUROC"]
        DL --> AUG --> MODEL
        MODEL --> CNN & ENC & SEQ
        CNN & ENC & SEQ --> LOSS --> OPT
    end
    SPLITS --> DL
    OPT --> CKPT[("checkpoint dir<br/>config.json, model, metrics.csv,<br/>predictions")]

    MET["metrics<br/>balanced acc, mean AUROC,<br/>confusion, by lines seen"]
    OPT -.-> MET

    subgraph SEVAL["splice_eval (sequential only)"]
        PAIRS["splice::pairs + assemble<br/>top of A on bottom of B<br/>cuts 32..96, same-class control"]
        SREP["splice::report<br/>new class after 1..32 lines,<br/>hold before cut"]
        PAIRS --> PL1["predict_lines"] --> SREP
    end

    subgraph EXPORT["tipchange::export"]
        EXP["valid/test images with tip-change score,<br/>one per scene, as JSON"]
    end
    EXPORT --> HTML["tools/label-tip-changes.html<br/>hand labels: change lines,<br/>state per segment"]
    HTML --> CSV[("tip_change_labels.csv")]

    subgraph TEVAL["tip_change_eval (sequential only)"]
        RP["realchange::parse + select<br/>every change; those with 16 clean lines before<br/>and 32 after enter the report"]
        LP["data::load_positions"]
        RREP["realchange::report (same as splice)<br/>+ movement within 8 lines vs baseline"]
        RP --> LP --> PL2["predict_lines"] --> RREP
    end
    CSV --> RP
    CKPT --> SEVAL
    CKPT --> TEVAL
    NPZ --> SEVAL & TEVAL & EXPORT

    SLURM["slurm/*.nu<br/>control, compare, splice_train,<br/>tipchange_eval, export_tip_changes"]
    SLURM -.drives.-> ARGS
```

All three models implement `model::Classifier`. `forward` gives logits after
the whole scan; `forward_lines` gives logits after every line and returns
`None` for models that need the whole scan. That `Option` decides the
training loss: every line, or the last line only. Only `CausalLineEncoder`
returns `Some`, and the two evaluation modes accept only `sequential` runs.

Splicing lives in `Augment` because it is where an image label `[B]` becomes
a label per line `[B, L]`, switching class at the cut. It runs on the host:
the same splice with `select` and `cat` on the device panicked at random
under Burn 0.19's fusion on CUDA.

## Causal model

`src/sequential.rs`, defaults from `sequential_config` in `src/main.rs`.

```mermaid
flowchart TB
    IN["Scans.lines<br/>[B, L, 128]"] --> R1["reshape<br/>[B*L, 1, 128]"]
    subgraph TOK["tokenize: each line on its own"]
        R1 --> C1["Conv1d 1 to 32, k7 s2<br/>ReLU, 64 px"]
        C1 --> C2["Conv1d 32 to 64, k3 s2<br/>ReLU, 32 px"]
        C2 --> C3["Conv1d 64 to 128, k3 s2<br/>ReLU, 16 px"]
        C3 --> P["AdaptiveAvgPool1d to 8 positions"]
        P --> PR["Linear 128*8 to d_model<br/>[B, L, d]"]
    end
    AMP["Scans.amplitudes<br/>[B, L]"] -->|"--amplitude"| AL["Linear 1 to d"]
    C3 ~~~ AMP
    PR --> ADD["add"]
    AL --> ADD
    ADD --> PE["sinusoidal position<br/>= lines seen so far"]
    PE --> DO["Dropout"]
    DO --> TF["TransformerEncoder, pre-norm<br/>d=128, 4 heads, 3 layers<br/>causal mask"]
    TF --> LN["LayerNorm"] --> H["Linear d to 4 classes"]
    H --> FL["forward_lines<br/>[B, L, 4]"]
    FL -->|"last line"| FW["forward<br/>[B, 4]"]
```

The tokenizer keeps 8 positions along a line instead of pooling to one vector,
so attention between lines can see whether the features of the next line sit
above those of this one or are shifted. That is what separates atoms from rows.

## The other two models

- `ImageCnn` (`src/cnn.rs`): the full-image CNN of Gordon 2020 and the
  control for every other model. Three pairs of convolutions (32, 64, 128
  channels), each followed by a 2x2 max pool. The first convolution is 7x7
  with stride 2, the other five are 3x3. Then dropout 0.5 and a dense layer
  from 6272 to 4.
- `ScanLineEncoder` (`src/model.rs`): one linear token per line, a CLS token,
  learned positions and a bidirectional pre-norm encoder (256/8/6). It needs
  the whole scan, so it has no `forward_lines`.

## Module map

| Module | Role |
| --- | --- |
| `data` | load the npz, label filter, split, per-line preprocessing, dataset and batcher |
| `labels` | soft scores to the four classes, class weights |
| `split` | chunked train/valid/test assignment |
| `preprocess` | line flattening, unit variance, log amplitudes |
| `model` | `Scans`, `Classifier`, `ScanLineEncoder` |
| `cnn` | `ImageCnn` |
| `sequential` | `CausalLineEncoder` |
| `metrics` | confusion, balanced accuracy, AUROC over a whole split |
| `splice` | synthetic tip changes and their report |
| `tipchange` | export of real tip changes for hand labelling |
| `realchange` | scoring on the hand-labelled real tip changes |
