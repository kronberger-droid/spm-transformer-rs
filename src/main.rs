mod cnn;
mod data;
mod labels;
mod metrics;
mod model;
mod preprocess;
mod realchange;
mod sequential;
mod splice;
mod split;
mod tipchange;

use std::{
    fs::File,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::{Context, Result};
use burn::{
    backend::Autodiff,
    data::dataloader::{DataLoader, DataLoaderBuilder},
    module::{AutodiffModule, Module},
    nn::loss::CrossEntropyLossConfig,
    optim::{AdamWConfig, GradientsParams, Optimizer},
    prelude::ToElement,
    record::CompactRecorder,
    tensor::{
        backend::{AutodiffBackend, Backend},
        Distribution, Int, Tensor, TensorData,
    },
};
use chrono::Local;
use clap::{Parser, ValueEnum};
use rand::{rngs::StdRng, Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::{
    cnn::ImageCnnConfig,
    data::{STMBatch, STMBatcher, STMDataset, Samples, SplitConfig, SIDE},
    labels::CLASS_NAMES,
    metrics::SplitMetrics,
    model::{Classifier, ScanLineEncoderConfig, Scans},
    sequential::CausalLineEncoderConfig,
};

// Backend selection: CUDA for cluster, NdArray for local testing
#[cfg(feature = "cuda")]
type MyBackend = burn::backend::Cuda;

#[cfg(not(feature = "cuda"))]
type MyBackend = burn::backend::NdArray;

// Training backend (with autodiff)
type MyAutodiffBackend = Autodiff<MyBackend>;

/// Numbers of lines seen at which a causal model is scored.
const LINE_STEPS: [usize; 11] = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128];

#[derive(ValueEnum, Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum ModelKind {
    /// Full-image CNN of Gordon 2020: the control.
    Cnn,
    /// One token per scan line, global attention, needs the whole scan.
    Transformer,
    /// Causal scan-line transformer with a prediction after every line.
    Sequential,
}

#[derive(Parser, Debug, Serialize, Deserialize)]
#[command(version, about, long_about = None)]
struct Args {
    #[arg(long, env = "MODEL", value_enum, default_value_t = ModelKind::Cnn)]
    model: ModelKind,

    // Training Hyperparameters
    #[arg(short, long, env = "LEARNING_RATE", default_value_t = 1e-4)]
    learning_rate: f64,

    #[arg(long, env = "WARMUP_EPOCHS", default_value_t = 5)]
    warmup_epochs: usize,

    #[arg(short, long, env = "BATCH_SIZE", default_value_t = 32)]
    batch_size: usize,

    #[arg(short, long, env = "NUM_EPOCHS", default_value_t = 10)]
    num_epochs: usize,

    /// Seeds weight initialisation, dropout, augmentation and batch order.
    #[arg(short, long, env = "SEED", default_value_t = 42)]
    seed: u64,

    /// Seeds the train/validation/test split. Kept apart from `seed` so runs
    /// can differ in initialisation while sharing one split.
    #[arg(long, env = "SPLIT_SEED", default_value_t = 42)]
    split_seed: u64,

    #[arg(long, env = "NUM_WORKERS", default_value_t = 4)]
    num_workers: usize,

    #[arg(long, env = "WEIGHT_DECAY", default_value_t = 0.01)]
    weight_decay: f32,

    /// Stop after this many epochs without a better validation AUROC.
    #[arg(long, env = "EARLY_STOPPING_PATIENCE", default_value_t = 10)]
    early_stopping_patience: usize,

    /// Dropout rate. Defaults to 0.5 for the CNN and 0.1 otherwise.
    #[arg(long, env = "DROPOUT")]
    dropout: Option<f64>,

    // Augmentation, applied to training batches only
    /// Mirror a training batch along the fast axis with probability 0.5.
    #[arg(long, env = "FLIP", default_value_t = false, action = clap::ArgAction::Set)]
    flip: bool,

    /// Standard deviation of Gaussian noise added to training lines, in
    /// units of a line's own standard deviation. 0 disables it.
    #[arg(long, env = "NOISE_STD", default_value_t = 0.0)]
    noise_std: f64,

    /// Sequential model only: start each training batch at a random line in
    /// `0..=max_start_line`, so position means "lines seen so far".
    #[arg(long, env = "MAX_START_LINE", default_value_t = 32)]
    max_start_line: usize,

    /// Sequential model only: probability that a training batch is spliced.
    /// Below a random cut every scan continues with the next scan of the
    /// batch, and the per-line labels switch to that scan's class at the cut.
    #[arg(long, env = "SPLICE_PROB", default_value_t = 0.0)]
    #[serde(default)]
    splice_prob: f64,

    /// Sequential model only: feed each line's log height scale.
    #[arg(long, env = "AMPLITUDE", default_value_t = false, action = clap::ArgAction::Set)]
    amplitude: bool,

    // Transformer architecture. Defaults: 256/8/6 for `transformer`,
    // 128/4/3 for `sequential`.
    #[arg(long, env = "D_MODEL")]
    d_model: Option<usize>,

    #[arg(long, env = "NUM_HEADS")]
    num_heads: Option<usize>,

    #[arg(long, env = "NUM_LAYERS")]
    num_layers: Option<usize>,

    // Data
    #[arg(long, env = "DATA_PATH", default_value_t = String::from("data/hsi100.npz"))]
    data_path: String,

    #[arg(long, env = "TRAIN_RATIO", default_value_t = 0.7)]
    train_ratio: f32,

    #[arg(long, env = "VAL_RATIO", default_value_t = 0.15)]
    val_ratio: f32,

    /// Consecutive images of the file that are kept in one split.
    #[arg(long, env = "SPLIT_CHUNK", default_value_t = 64)]
    split_chunk: usize,

    /// Use only every n-th training image. For smoke tests.
    #[arg(long, default_value_t = 1)]
    subsample: usize,

    // Checkpoints and Logging
    #[arg(long, env = "CHECKPOINT_BASE_DIR", default_value_t = String::from("./checkpoints"))]
    checkpoint_base_dir: String,

    /// Do not train. Load the run in this directory (its `config.json` and
    /// `model.mpk`) and score it on spliced scans; see `src/splice.rs`.
    /// Only `--data-path` and `--splice-split` are taken from the command line.
    #[arg(long)]
    #[serde(default, skip_serializing)]
    splice_eval: Option<PathBuf>,

    /// The split `--splice-eval` scores on. Variants are chosen on `valid`;
    /// `test` reproduces the numbers of `docs/RESEARCH.md` 3.11.
    #[arg(long, value_enum, default_value_t = SpliceSplit::Test)]
    #[serde(default, skip_serializing)]
    splice_split: SpliceSplit,

    /// Do not train. Write the tip-change images of the validation and test
    /// chunks to this JSON file, one per scene, for
    /// `tools/label-tip-changes.html`. Uses `--data-path` and the split
    /// options.
    #[arg(long)]
    #[serde(default, skip_serializing)]
    export_tip_changes: Option<PathBuf>,

    /// Do not train. Load the run in this directory and score it on the
    /// hand-labelled real tip changes of `--tip-labels`; see
    /// `src/realchange.rs`. Writes `tipchange.json` into the run.
    #[arg(long, requires = "tip_labels")]
    #[serde(default, skip_serializing)]
    tip_change_eval: Option<PathBuf>,

    /// The CSV written by `tools/label-tip-changes.html`.
    #[arg(long)]
    #[serde(default, skip_serializing)]
    tip_labels: Option<PathBuf>,
}

#[derive(ValueEnum, Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum SpliceSplit {
    Valid,
    #[default]
    Test,
}

fn create_checkpoint_dir(base_dir: &str) -> Result<PathBuf> {
    let timestamp = Local::now().format("%Y%m%d_%H%M%S").to_string();
    let job_suffix = std::env::var("SLURM_JOB_ID")
        .map(|id| format!("_j{}", id))
        .unwrap_or_default();
    let task_suffix = std::env::var("SLURM_ARRAY_TASK_ID")
        .map(|id| format!("_{}", id))
        .unwrap_or_default();
    let dir = PathBuf::from(base_dir).join(format!("{timestamp}{job_suffix}{task_suffix}"));
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// What is done to a training batch before the model sees it.
struct Augment {
    flip: bool,
    noise_std: f64,
    max_start_line: usize,
    splice_prob: f64,
}

/// Lines a training splice may cut at. The evaluation cuts at 32 to 96
/// (`splice::CUTS`); training covers a wider range so that it does not
/// learn those positions.
const SPLICE_CUT_RANGE: std::ops::RangeInclusive<usize> = 16..=112;

impl Augment {
    /// The augmented scans and the label of every line, `[batch, lines]`.
    fn apply<B: Backend>(
        &self,
        scans: Scans<B>,
        targets: Tensor<B, 1, Int>,
        rng: &mut StdRng,
    ) -> (Scans<B>, Tensor<B, 2, Int>) {
        let Scans { mut lines, mut amplitudes } = scans;
        let [batch, num_lines, pixels] = lines.dims();
        let mut targets = targets.reshape([batch, 1]).repeat_dim(1, num_lines);

        // A spliced scan continues below the cut with the scan after it in
        // the batch, which the loader has shuffled. Partners of the same
        // class are kept: they change the scene but not the label, and
        // without them the model could learn to switch on any new scene.
        //
        // The splice is done on the host. Done with `select` and `cat` on the
        // device, it panicked at random under Burn 0.19's fusion on CUDA
        // ("Should have handle for tensor"); a batch is about 2 MB, so the
        // round trip costs nothing that matters.
        if self.splice_prob > 0.0 && batch > 1 && rng.random_bool(self.splice_prob) {
            let cut = rng.random_range(SPLICE_CUT_RANGE.clone()).min(num_lines - 1);
            let device = lines.device();
            let source = |i: usize, line: usize| if line < cut { i } else { (i + 1) % batch };

            let old_lines = to_vec(lines);
            let old_amplitudes = to_vec(amplitudes);
            let old_targets: Vec<i32> = targets.into_data().convert::<i32>().to_vec().unwrap();
            let (mut new_lines, mut new_amplitudes, mut new_targets) = (
                Vec::with_capacity(old_lines.len()),
                Vec::with_capacity(old_amplitudes.len()),
                Vec::with_capacity(old_targets.len()),
            );
            for i in 0..batch {
                for line in 0..num_lines {
                    let at = source(i, line) * num_lines + line;
                    new_lines.extend_from_slice(&old_lines[at * pixels..(at + 1) * pixels]);
                    new_amplitudes.push(old_amplitudes[at]);
                    new_targets.push(old_targets[at]);
                }
            }
            lines = Tensor::from_data(TensorData::new(new_lines, [batch, num_lines, pixels]), &device);
            amplitudes = Tensor::from_data(TensorData::new(new_amplitudes, [batch, num_lines]), &device);
            targets = Tensor::from_data(TensorData::new(new_targets, [batch, num_lines]), &device);
        }

        // Half of the batches keep the whole scan. A later start shortens the
        // sequence, so without this the last positions would almost never be
        // trained, and those are the ones a full scan is scored on.
        if self.max_start_line > 0 && rng.random_bool(0.5) {
            let start = rng.random_range(1..=self.max_start_line.min(num_lines - 1));
            lines = lines.slice([0..batch, start..num_lines]);
            amplitudes = amplitudes.slice([0..batch, start..num_lines]);
            targets = targets.slice([0..batch, start..num_lines]);
        }
        // Mirroring the fast axis keeps the order of the lines, and with it
        // the direction of time. The slow axis is never flipped.
        if self.flip && rng.random_bool(0.5) {
            lines = lines.flip([2]);
        }
        if self.noise_std > 0.0 {
            let noise = lines.random_like(Distribution::Normal(0.0, self.noise_std));
            lines = lines + noise;
        }
        (Scans { lines, amplitudes }, targets)
    }
}

/// Logits and targets of a whole split.
struct Predictions {
    /// After the whole scan: `[n, classes]`, row-major.
    logits: Vec<f32>,
    /// For causal models: logits after `LINE_STEPS[i]` lines, same layout.
    by_lines: Vec<Vec<f32>>,
    targets: Vec<usize>,
    positions: Vec<usize>,
    loss: f64,
}

fn to_vec<B: Backend, const D: usize>(t: burn::tensor::Tensor<B, D>) -> Vec<f32> {
    t.into_data().convert::<f32>().to_vec::<f32>().unwrap()
}

fn predict<B, M>(
    model: &M,
    loader: &Arc<dyn DataLoader<B, STMBatch<B>>>,
    class_weights: &[f32],
    device: &B::Device,
) -> Predictions
where
    B: Backend,
    M: Classifier<B>,
{
    let criterion = CrossEntropyLossConfig::new()
        .with_weights(Some(class_weights.to_vec()))
        .init(device);
    let (mut logits, mut targets, mut positions) = (Vec::new(), Vec::new(), Vec::new());
    let mut by_lines: Vec<Vec<f32>> = Vec::new();
    let (mut loss_sum, mut seen) = (0.0, 0usize);

    for batch in loader.iter() {
        let n = batch.targets.dims()[0];
        positions.extend_from_slice(&batch.positions);
        let scans = Scans { lines: batch.images, amplitudes: batch.amplitudes };

        let out = match model.forward_lines(scans.clone()) {
            Some(per_line) => {
                let [b, num_lines, classes] = per_line.dims();
                if by_lines.is_empty() {
                    by_lines = vec![Vec::new(); LINE_STEPS.len()];
                }
                for (store, &step) in by_lines.iter_mut().zip(&LINE_STEPS) {
                    let line = step.min(num_lines) - 1;
                    store.extend(to_vec(per_line.clone().slice([0..b, line..line + 1]).reshape([b, classes])));
                }
                per_line.slice([0..b, num_lines - 1..num_lines]).reshape([b, classes])
            }
            None => model.forward(scans),
        };

        let loss = criterion.forward(out.clone(), batch.targets.clone());
        loss_sum += loss.into_scalar().to_f64() * n as f64;
        seen += n;
        logits.extend(to_vec(out));
        targets.extend(
            batch
                .targets
                .into_data()
                .convert::<i64>()
                .to_vec::<i64>()
                .unwrap()
                .into_iter()
                .map(|t| t as usize),
        );
    }
    Predictions { logits, by_lines, targets, positions, loss: loss_sum / seen.max(1) as f64 }
}

fn loader<B: Backend>(samples: &Arc<Samples>, args: &Args, shuffle: bool) -> Arc<dyn DataLoader<B, STMBatch<B>>> {
    let builder = DataLoaderBuilder::new(STMBatcher)
        .batch_size(args.batch_size)
        .num_workers(args.num_workers);
    let builder = if shuffle { builder.shuffle(args.seed) } else { builder };
    builder.build(STMDataset::new(samples.clone()))
}

fn print_metrics(name: &str, m: &SplitMetrics) {
    println!(
        "{name}: loss {:.4}  accuracy {:.4}  balanced accuracy {:.4}  mean AUROC {:.4}",
        m.loss, m.accuracy, m.balanced_accuracy, m.mean_auroc
    );
}

fn print_confusion(m: &SplitMetrics) {
    println!("confusion matrix (rows: true class, columns: predicted)");
    for (name, row) in CLASS_NAMES.iter().zip(&m.confusion) {
        let cells: Vec<String> = row.iter().map(|c| format!("{c:6}")).collect();
        println!("  {name:>20} {}", cells.join(""));
    }
    for (name, auc) in CLASS_NAMES.iter().zip(&m.auroc_per_class) {
        match auc {
            Some(a) => println!("  AUROC {name:>20} {a:.4}"),
            None => println!("  AUROC {name:>20} undefined"),
        }
    }
}

fn write_predictions(path: &Path, p: &Predictions) -> Result<()> {
    let mut out = BufWriter::new(File::create(path)?);
    let header: Vec<String> = (0..CLASS_NAMES.len()).map(|c| format!("logit_{c}")).collect();
    writeln!(out, "position,target,{}", header.join(","))?;
    for ((position, target), row) in p.positions.iter().zip(&p.targets).zip(p.logits.chunks(CLASS_NAMES.len())) {
        let cells: Vec<String> = row.iter().map(|v| v.to_string()).collect();
        writeln!(out, "{position},{target},{}", cells.join(","))?;
    }
    Ok(())
}

/// Metrics after each of `LINE_STEPS` lines. Empty for non-causal models.
fn metrics_by_lines(p: &Predictions) -> Vec<(usize, SplitMetrics)> {
    LINE_STEPS
        .iter()
        .zip(&p.by_lines)
        .map(|(&step, logits)| (step, SplitMetrics::from_logits(logits, &p.targets, CLASS_NAMES.len(), f64::NAN)))
        .collect()
}

/// Train `model`, keep the weights of the epoch with the best validation
/// AUROC, and score the test split once with those.
fn train<B, M>(
    mut model: M,
    splits: &data::Splits,
    train_samples: &Arc<Samples>,
    augment: &Augment,
    args: &Args,
    dir: &Path,
    device: &B::Device,
) -> Result<()>
where
    B: AutodiffBackend,
    M: AutodiffModule<B> + Classifier<B>,
    M::InnerModule: Classifier<B::InnerBackend>,
{
    let num_classes = CLASS_NAMES.len();
    let train_loader = loader::<B>(train_samples, args, true);
    let valid_loader = loader::<B::InnerBackend>(&splits.valid, args, false);
    let test_loader = loader::<B::InnerBackend>(&splits.test, args, false);

    let criterion = CrossEntropyLossConfig::new()
        .with_weights(Some(splits.class_weights.clone()))
        .init(device);
    let mut optimizer = AdamWConfig::new().with_weight_decay(args.weight_decay).init();
    let mut rng = StdRng::seed_from_u64(args.seed);

    let steps_per_epoch = train_samples.len().div_ceil(args.batch_size);
    let warmup_steps = (args.warmup_epochs * steps_per_epoch).max(1);

    let mut log = BufWriter::new(File::create(dir.join("metrics.csv"))?);
    writeln!(log, "epoch,train_loss,valid_loss,valid_accuracy,valid_balanced_accuracy,valid_mean_auroc")?;

    let mut best: Option<(usize, f64, M)> = None;
    let mut step = 0usize;

    for epoch in 1..=args.num_epochs {
        let (mut loss_sum, mut seen) = (0.0, 0usize);
        for batch in train_loader.iter() {
            step += 1;
            let lr = args.learning_rate * (step as f64 / warmup_steps as f64).min(1.0);
            let n = batch.targets.dims()[0];
            let (scans, line_targets) =
                augment.apply(Scans { lines: batch.images, amplitudes: batch.amplitudes }, batch.targets, &mut rng);

            // A causal model is trained on its prediction after every line,
            // each against the label of that line; the others on the label
            // of the last line, which is the image's own.
            let loss = match model.forward_lines(scans.clone()) {
                Some(per_line) => {
                    let [b, num_lines, classes] = per_line.dims();
                    criterion.forward(per_line.reshape([b * num_lines, classes]), line_targets.reshape([b * num_lines]))
                }
                None => {
                    let [b, num_lines] = line_targets.dims();
                    let targets = line_targets.slice([0..b, num_lines - 1..num_lines]).reshape([b]);
                    criterion.forward(model.forward(scans), targets)
                }
            };
            loss_sum += loss.clone().into_scalar().to_f64() * n as f64;
            seen += n;

            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = optimizer.step(lr, model, grads);
        }
        let train_loss = loss_sum / seen.max(1) as f64;

        let p = predict(&model.valid(), &valid_loader, &splits.class_weights, device);
        let m = SplitMetrics::from_logits(&p.logits, &p.targets, num_classes, p.loss);
        println!(
            "epoch {epoch:3}  train loss {train_loss:.4}  valid loss {:.4}  acc {:.4}  balanced acc {:.4}  AUROC {:.4}",
            m.loss, m.accuracy, m.balanced_accuracy, m.mean_auroc
        );
        writeln!(
            log,
            "{epoch},{train_loss},{},{},{},{}",
            m.loss, m.accuracy, m.balanced_accuracy, m.mean_auroc
        )?;
        log.flush()?;

        if best.as_ref().is_none_or(|(_, auroc, _)| m.mean_auroc > *auroc) {
            best = Some((epoch, m.mean_auroc, model.clone()));
        } else if let Some((best_epoch, _, _)) = &best {
            if epoch - best_epoch >= args.early_stopping_patience {
                println!("no better validation AUROC for {} epochs, stopping", args.early_stopping_patience);
                break;
            }
        }
    }

    let (best_epoch, _, best_model) = best.context("no epoch was run")?;
    println!("\nbest validation AUROC at epoch {best_epoch}");
    best_model
        .clone()
        .save_file(dir.join("model"), &CompactRecorder::new())
        .context("saving the model")?;

    let best_model = best_model.valid();
    let valid = predict(&best_model, &valid_loader, &splits.class_weights, device);
    let valid_metrics = SplitMetrics::from_logits(&valid.logits, &valid.targets, num_classes, valid.loss);
    let test = predict(&best_model, &test_loader, &splits.class_weights, device);
    let test_metrics = SplitMetrics::from_logits(&test.logits, &test.targets, num_classes, test.loss);

    print_metrics("valid", &valid_metrics);
    print_metrics("test ", &test_metrics);
    print_confusion(&test_metrics);

    let by_lines = metrics_by_lines(&test);
    if !by_lines.is_empty() {
        println!("\ntest, by number of lines seen");
        let mut out = BufWriter::new(File::create(dir.join("test_by_lines.csv"))?);
        writeln!(out, "lines,accuracy,balanced_accuracy,mean_auroc")?;
        for (lines, m) in &by_lines {
            println!(
                "  {lines:4} lines  balanced accuracy {:.4}  mean AUROC {:.4}",
                m.balanced_accuracy, m.mean_auroc
            );
            writeln!(out, "{lines},{},{},{}", m.accuracy, m.balanced_accuracy, m.mean_auroc)?;
        }
    }

    write_predictions(&dir.join("valid_predictions.csv"), &valid)?;
    write_predictions(&dir.join("test_predictions.csv"), &test)?;
    serde_json::to_writer_pretty(
        File::create(dir.join("results.json"))?,
        &serde_json::json!({
            "best_epoch": best_epoch,
            "class_names": CLASS_NAMES,
            "valid": valid_metrics,
            "test": test_metrics,
            "test_by_lines": by_lines
                .iter()
                .map(|(lines, m)| serde_json::json!({
                    "lines": lines,
                    "balanced_accuracy": m.balanced_accuracy,
                    "mean_auroc": m.mean_auroc,
                }))
                .collect::<Vec<_>>(),
        }),
    )?;
    Ok(())
}

fn sequential_config(args: &Args) -> CausalLineEncoderConfig {
    CausalLineEncoderConfig::new(
        args.d_model.unwrap_or(128),
        args.num_heads.unwrap_or(4),
        args.num_layers.unwrap_or(3),
        SIDE,
        CLASS_NAMES.len(),
    )
    .with_dropout(args.dropout.unwrap_or(0.1))
    .with_use_amplitude(args.amplitude)
}

/// The class a causal model predicts after every line, for scans built by
/// `build` from each pair: one `Vec` of `lines` entries per pair.
fn predict_lines<B, M>(
    model: &M,
    pairs: &[splice::Pair],
    build: impl Fn(&splice::Pair) -> (Vec<f32>, Vec<f32>),
    lines: usize,
    device: &B::Device,
) -> Result<Vec<Vec<usize>>>
where
    B: Backend,
    M: Classifier<B>,
{
    use burn::tensor::{Tensor, TensorData};

    let mut out = Vec::with_capacity(pairs.len());
    for batch in pairs.chunks(64) {
        let (mut pixels, mut amplitudes) = (Vec::new(), Vec::new());
        for pair in batch {
            let (p, a) = build(pair);
            pixels.extend(p);
            amplitudes.extend(a);
        }
        let scans = Scans {
            lines: Tensor::from_data(TensorData::new(pixels, [batch.len(), lines, SIDE]), device),
            amplitudes: Tensor::from_data(TensorData::new(amplitudes, [batch.len(), lines]), device),
        };
        let per_line = model
            .forward_lines(scans)
            .context("the splice evaluation needs a model with a prediction per line")?;
        let classes = per_line.argmax(2).into_data().convert::<i64>().to_vec::<i64>().unwrap();
        out.extend(classes.chunks(lines).map(|c| c.iter().map(|&v| v as usize).collect()));
    }
    Ok(out)
}

/// Score the run in `run_dir` on spliced scans of `split` and write
/// `splice.json` (test) or `splice_valid.json` next to its other results.
fn splice_eval(run_dir: &Path, data_path: &str, split: SpliceSplit) -> Result<()> {
    let config = File::open(run_dir.join("config.json")).with_context(|| format!("no config.json in {}", run_dir.display()))?;
    let mut args: Args = serde_json::from_reader(config).context("reading the run's config.json")?;
    args.data_path = data_path.to_string();
    anyhow::ensure!(
        args.model == ModelKind::Sequential,
        "the run is a {:?} model; only the sequential model predicts per line",
        args.model
    );

    let device = Default::default();
    let splits = data::load(
        &args.data_path,
        &SplitConfig {
            chunk: args.split_chunk,
            train_ratio: args.train_ratio,
            val_ratio: args.val_ratio,
            seed: args.split_seed,
        },
    )?;
    let model = sequential_config(&args)
        .init::<MyBackend>(&device)
        .load_file(run_dir.join("model"), &CompactRecorder::new(), &device)
        .context("loading the model")?;

    let (test, out_name) = match split {
        SpliceSplit::Test => (&splits.test, "splice.json"),
        SpliceSplit::Valid => (&splits.valid, "splice_valid.json"),
    };
    println!("splicing scans of the {split:?} split");
    let fresh_lines = *splice::AFTER.last().unwrap();
    // The pairs depend on the split only, so every run on one split is
    // scored on the same splices.
    let mut rng = StdRng::seed_from_u64(args.split_seed);
    let mut results = serde_json::Map::new();

    for (name, same_class, what) in [
        ("change", false, "bottom scan of a different class"),
        ("control", true, "bottom scan of the same class"),
    ] {
        let pairs = splice::pairs(test, args.split_chunk, same_class, &mut rng);
        let predictions = predict_lines(&model, &pairs, |p| splice::assemble(test, p), SIDE, &device)?;
        let fresh = predict_lines(&model, &pairs, |p| splice::fresh_start(test, p, fresh_lines), fresh_lines, &device)?;
        let report = splice::report(&pairs, &test.targets, &predictions, &fresh, CLASS_NAMES.len());

        println!("\n{name}: {} spliced scans, {what}", report.pairs);
        for b in &report.before {
            println!("  {:3} lines before the cut   predicts the top class {:.3}", b.lines, b.accuracy);
        }
        for a in &report.after {
            println!(
                "  {:3} lines after the cut    predicts the bottom class {:.3}   still the top class {:.3}   fresh start {:.3}",
                a.lines, a.new_class, a.old_class, a.fresh_start
            );
        }
        if !same_class {
            println!("  right on the last line before the cut: {:.3}; of those:", report.right_before);
            match report.median_delay {
                Some(d) => println!("    median lines until the bottom class holds, where it does: {d}"),
                None => println!("    the bottom class never holds within {fresh_lines} lines"),
            }
            println!("    not switched within {fresh_lines} lines: {:.3}", report.not_switched);
        }
        println!("  prediction 8 lines after differs from the last line before: {:.3}", report.prediction_changed);
        results.insert(name.to_string(), serde_json::to_value(&report)?);
    }

    serde_json::to_writer_pretty(File::create(run_dir.join(out_name))?, &results)?;
    Ok(())
}

/// Score the run in `run_dir` on the hand-labelled real tip changes of
/// `labels_path` and write `tipchange.json` next to its other results.
fn tip_change_eval(run_dir: &Path, data_path: &str, labels_path: &Path) -> Result<()> {
    let config = File::open(run_dir.join("config.json")).with_context(|| format!("no config.json in {}", run_dir.display()))?;
    let mut args: Args = serde_json::from_reader(config).context("reading the run's config.json")?;
    args.data_path = data_path.to_string();
    anyhow::ensure!(
        args.model == ModelKind::Sequential,
        "the run is a {:?} model; only the sequential model predicts per line",
        args.model
    );

    let labels = realchange::parse(&std::fs::read_to_string(labels_path).with_context(|| format!("reading {}", labels_path.display()))?)?;
    let (events, baseline, counts) = realchange::select(&labels);
    println!("{counts:?}");

    let device = Default::default();
    // The amplitudes are standardised with the training split of the run.
    let splits = data::load(
        &args.data_path,
        &SplitConfig {
            chunk: args.split_chunk,
            train_ratio: args.train_ratio,
            val_ratio: args.val_ratio,
            seed: args.split_seed,
        },
    )?;
    let positions: Vec<usize> = labels.iter().map(|l| l.position).collect();
    let samples = data::load_positions(&args.data_path, &positions, splits.amplitude_stats)?;
    let model = sequential_config(&args)
        .init::<MyBackend>(&device)
        .load_file(run_dir.join("model"), &CompactRecorder::new(), &device)
        .context("loading the model")?;

    // Image `i` on its own: a "splice" of the image with itself.
    let whole: Vec<splice::Pair> = (0..labels.len()).map(|i| splice::Pair { top: i, bottom: i, cut: 0 }).collect();
    let predictions = predict_lines(&model, &whole, |p| splice::assemble(&samples, p), SIDE, &device)?;

    // The lines from each change on, on their own, where 32 of them fit.
    let fresh_lines = *splice::AFTER.last().unwrap();
    let with_room: Vec<usize> = (0..events.len()).filter(|&k| events[k].line + fresh_lines <= SIDE).collect();
    let starts: Vec<splice::Pair> = with_room
        .iter()
        .map(|&k| splice::Pair { top: events[k].image, bottom: events[k].image, cut: events[k].line })
        .collect();
    let fresh_predictions = predict_lines(&model, &starts, |p| splice::fresh_start(&samples, p, fresh_lines), fresh_lines, &device)?;
    let mut fresh: Vec<Option<Vec<usize>>> = vec![None; events.len()];
    for (&k, prediction) in with_room.iter().zip(fresh_predictions) {
        fresh[k] = Some(prediction);
    }

    let movement = realchange::movement(&labels, &events, &baseline, &predictions);
    let (class_change, same_class) = realchange::report(&events, &predictions, &fresh, CLASS_NAMES.len());

    let show = |v: Option<f64>| v.map_or("-".to_string(), |v| format!("{v:.3}"));
    println!(
        "prediction moves within 8 lines: at the change {}, away from it {}, without a change {}",
        show(movement.at_change),
        show(movement.away_from_change),
        show(movement.no_change)
    );
    for (name, report) in [("class change", &class_change), ("same class", &same_class)] {
        let Some(r) = report else {
            println!("{name}: no labelled change with both states and 16 clean lines before, 32 after");
            continue;
        };
        println!("\n{name}: {} real changes", r.pairs);
        for a in &r.after {
            println!(
                "  {:3} lines after the change   predicts the new state {:.3}   still the old {:.3}   fresh start {:.3}",
                a.lines, a.new_class, a.old_class, a.fresh_start
            );
        }
        println!(
            "  right before {:.3}, not switched within 32 {:.3}, median delay {}",
            r.right_before,
            r.not_switched,
            r.median_delay.map_or("-".to_string(), |d| d.to_string())
        );
    }

    let report = realchange::RealReport { counts, movement, class_change, same_class };
    serde_json::to_writer_pretty(File::create(run_dir.join("tipchange.json"))?, &report)?;
    Ok(())
}

/// Every n-th image of `samples`, for quick runs.
fn subsample(samples: &Arc<Samples>, every: usize) -> Arc<Samples> {
    if every <= 1 {
        return samples.clone();
    }
    Arc::new(samples.every(every))
}

fn main() -> Result<()> {
    let args = Args::parse();
    if let Some(run_dir) = &args.splice_eval {
        return splice_eval(run_dir, &args.data_path, args.splice_split);
    }
    if let (Some(run_dir), Some(labels)) = (&args.tip_change_eval, &args.tip_labels) {
        return tip_change_eval(run_dir, &args.data_path, labels);
    }
    if let Some(out) = &args.export_tip_changes {
        return tipchange::export(
            &tipchange::ExportConfig {
                data_path: &args.data_path,
                chunk: args.split_chunk,
                train_ratio: args.train_ratio,
                val_ratio: args.val_ratio,
                seed: args.split_seed,
            },
            out,
        );
    }

    let dir = create_checkpoint_dir(&args.checkpoint_base_dir).context("creating the checkpoint directory")?;
    serde_json::to_writer_pretty(File::create(dir.join("config.json"))?, &args)?;

    let device = Default::default();
    MyAutodiffBackend::seed(&device, args.seed);

    println!("Loading {} ...", args.data_path);
    let splits = data::load(
        &args.data_path,
        &SplitConfig {
            chunk: args.split_chunk,
            train_ratio: args.train_ratio,
            val_ratio: args.val_ratio,
            seed: args.split_seed,
        },
    )?;
    println!(
        "{} of {} images pass the label filter (single state, all labellers agree)",
        splits.kept, splits.total
    );
    println!("classes: {CLASS_NAMES:?}");
    for (name, samples) in [("train", &splits.train), ("valid", &splits.valid), ("test", &splits.test)] {
        println!("  {name}: {:5} images, per class {:?}", samples.len(), samples.class_counts());
    }
    println!("class weights (from train): {:?}", splits.class_weights);

    let train_samples = subsample(&splits.train, args.subsample);
    if args.subsample > 1 {
        println!("training on every {}th image: {}", args.subsample, train_samples.len());
    }

    // Only the causal model can take a scan that starts at a later line.
    let augment = Augment {
        flip: args.flip,
        noise_std: args.noise_std,
        max_start_line: if args.model == ModelKind::Sequential { args.max_start_line } else { 0 },
        // A splice needs a label per line, which only the causal model uses.
        splice_prob: if args.model == ModelKind::Sequential { args.splice_prob } else { 0.0 },
    };
    println!(
        "augmentation: flip {}, noise std {}, start line 0..={}, splice probability {}",
        augment.flip, augment.noise_std, augment.max_start_line, augment.splice_prob
    );

    println!("\nmodel: {:?}, checkpoints: {}", args.model, dir.display());
    let classes = CLASS_NAMES.len();
    match args.model {
        ModelKind::Cnn => {
            let model = ImageCnnConfig::new(classes)
                .with_dropout(args.dropout.unwrap_or(0.5))
                .init::<MyAutodiffBackend>(&device);
            train(model, &splits, &train_samples, &augment, &args, &dir, &device)
        }
        ModelKind::Transformer => {
            let model = ScanLineEncoderConfig::new(
                SIDE,
                args.d_model.unwrap_or(256),
                args.num_heads.unwrap_or(8),
                args.num_layers.unwrap_or(6),
                SIDE,
                classes,
            )
            .with_dropout(args.dropout.unwrap_or(0.1))
            .init::<MyAutodiffBackend>(&device);
            train(model, &splits, &train_samples, &augment, &args, &dir, &device)
        }
        ModelKind::Sequential => {
            let model = sequential_config(&args).init::<MyAutodiffBackend>(&device);
            train(model, &splits, &train_samples, &augment, &args, &dir, &device)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type B = burn::backend::NdArray;

    /// Scan `i` of the batch has every pixel and amplitude equal to `i`,
    /// and class `i`.
    fn batch(n: usize, lines: usize) -> (Scans<B>, Tensor<B, 1, Int>) {
        let device = Default::default();
        let pixels: Vec<f32> = (0..n).flat_map(|i| std::iter::repeat_n(i as f32, lines * 4)).collect();
        let amplitudes: Vec<f32> = (0..n).flat_map(|i| std::iter::repeat_n(i as f32, lines)).collect();
        let scans = Scans {
            lines: Tensor::from_data(TensorData::new(pixels, [n, lines, 4]), &device),
            amplitudes: Tensor::from_data(TensorData::new(amplitudes, [n, lines]), &device),
        };
        let targets = Tensor::from_data(TensorData::new((0..n as i64).collect::<Vec<_>>(), [n]), &device);
        (scans, targets)
    }

    #[test]
    fn a_splice_switches_scan_and_label_at_one_cut() {
        let augment = Augment { flip: false, noise_std: 0.0, max_start_line: 0, splice_prob: 1.0 };
        let (n, lines) = (3, SIDE);
        for seed in 0..20 {
            let (scans, targets) = batch(n, lines);
            let (out, labels) = augment.apply(scans, targets, &mut StdRng::seed_from_u64(seed));
            let pixels = to_vec(out.lines);
            let amplitudes = to_vec(out.amplitudes);
            let labels: Vec<i64> = labels.into_data().convert::<i64>().to_vec().unwrap();

            let cut = (0..lines).find(|&l| labels[l] != 0).expect("scan 0 never switches");
            assert!(SPLICE_CUT_RANGE.contains(&cut), "cut {cut}");
            for i in 0..n {
                for l in 0..lines {
                    let source = if l < cut { i } else { (i + 1) % n };
                    assert_eq!(labels[i * lines + l], source as i64);
                    assert_eq!(amplitudes[i * lines + l], source as f32);
                    assert_eq!(pixels[(i * lines + l) * 4], source as f32);
                }
            }
        }
    }

    #[test]
    fn without_splicing_every_line_has_the_image_label() {
        let augment = Augment { flip: false, noise_std: 0.0, max_start_line: 32, splice_prob: 0.0 };
        let (scans, targets) = batch(2, SIDE);
        let (out, labels) = augment.apply(scans, targets, &mut StdRng::seed_from_u64(1));
        let [_, lines] = labels.dims();
        assert_eq!(out.lines.dims()[1], lines);
        let labels: Vec<i64> = labels.into_data().convert::<i64>().to_vec().unwrap();
        assert!(labels[..lines].iter().all(|&c| c == 0));
        assert!(labels[lines..].iter().all(|&c| c == 1));
    }
}
