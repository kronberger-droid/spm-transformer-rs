mod cnn;
mod data;
mod labels;
mod metrics;
mod model;
mod preprocess;
mod split;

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
    module::AutodiffModule,
    nn::loss::CrossEntropyLossConfig,
    optim::{AdamWConfig, GradientsParams, Optimizer},
    prelude::ToElement,
    record::CompactRecorder,
    tensor::backend::{AutodiffBackend, Backend},
};
use chrono::Local;
use clap::{Parser, ValueEnum};
use serde::Serialize;

use crate::{
    cnn::ImageCnnConfig,
    data::{STMBatch, STMBatcher, STMDataset, Samples, SplitConfig, SIDE},
    labels::CLASS_NAMES,
    metrics::SplitMetrics,
    model::{Classifier, ScanLineEncoderConfig},
};

// Backend selection: CUDA for cluster, NdArray for local testing
#[cfg(feature = "cuda")]
type MyBackend = burn::backend::Cuda;

#[cfg(not(feature = "cuda"))]
type MyBackend = burn::backend::NdArray;

// Training backend (with autodiff)
type MyAutodiffBackend = Autodiff<MyBackend>;

#[derive(ValueEnum, Clone, Copy, Debug, Serialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum ModelKind {
    /// Full-image CNN of Gordon 2020: the control.
    Cnn,
    /// One token per scan line, global attention.
    Transformer,
}

#[derive(Parser, Debug, Serialize)]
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

    /// Seeds weight initialisation, dropout and batch order.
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

    /// Dropout rate. Defaults to 0.5 for the CNN and 0.1 for the transformer.
    #[arg(long, env = "DROPOUT")]
    dropout: Option<f64>,

    // Transformer architecture
    #[arg(long, env = "D_MODEL", default_value_t = 256)]
    d_model: usize,

    #[arg(long, env = "NUM_HEADS", default_value_t = 8)]
    num_heads: usize,

    #[arg(long, env = "NUM_LAYERS", default_value_t = 6)]
    num_layers: usize,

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
}

fn create_checkpoint_dir(base_dir: &str) -> Result<PathBuf> {
    let timestamp = Local::now().format("%Y%m%d_%H%M%S").to_string();
    let job_suffix = std::env::var("SLURM_JOB_ID")
        .map(|id| format!("_j{}", id))
        .unwrap_or_default();
    let dir = PathBuf::from(base_dir).join(format!("{timestamp}{job_suffix}"));
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// Logits and targets of a whole split, in loader order.
struct Predictions {
    logits: Vec<f32>,
    targets: Vec<usize>,
    positions: Vec<usize>,
    loss: f64,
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
    let (mut loss_sum, mut seen) = (0.0, 0usize);

    for batch in loader.iter() {
        let n = batch.targets.dims()[0];
        positions.extend_from_slice(&batch.positions);
        let out = model.forward(batch.images);
        let loss = criterion.forward(out.clone(), batch.targets.clone());
        loss_sum += loss.into_scalar().to_f64() * n as f64;
        seen += n;
        logits.extend(out.into_data().convert::<f32>().to_vec::<f32>().unwrap());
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
    Predictions { logits, targets, positions, loss: loss_sum / seen.max(1) as f64 }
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
    let positions = &p.positions;
    let mut out = BufWriter::new(File::create(path)?);
    let header: Vec<String> = (0..CLASS_NAMES.len()).map(|c| format!("logit_{c}")).collect();
    writeln!(out, "position,target,{}", header.join(","))?;
    for ((position, target), row) in positions.iter().zip(&p.targets).zip(p.logits.chunks(CLASS_NAMES.len())) {
        let cells: Vec<String> = row.iter().map(|v| v.to_string()).collect();
        writeln!(out, "{position},{target},{}", cells.join(","))?;
    }
    Ok(())
}

/// Train `model`, keep the weights of the epoch with the best validation
/// AUROC, and score the test split once with those.
fn train<B, M>(
    mut model: M,
    splits: &data::Splits,
    train_samples: &Arc<Samples>,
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

            let logits = model.forward(batch.images);
            let loss = criterion.forward(logits, batch.targets);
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

    write_predictions(&dir.join("valid_predictions.csv"), &valid)?;
    write_predictions(&dir.join("test_predictions.csv"), &test)?;
    serde_json::to_writer_pretty(
        File::create(dir.join("results.json"))?,
        &serde_json::json!({
            "best_epoch": best_epoch,
            "class_names": CLASS_NAMES,
            "valid": valid_metrics,
            "test": test_metrics,
        }),
    )?;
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

    println!("\nmodel: {:?}, checkpoints: {}", args.model, dir.display());
    match args.model {
        ModelKind::Cnn => {
            let model = ImageCnnConfig::new(CLASS_NAMES.len())
                .with_dropout(args.dropout.unwrap_or(0.5))
                .init::<MyAutodiffBackend>(&device);
            train(model, &splits, &train_samples, &args, &dir, &device)
        }
        ModelKind::Transformer => {
            let model = ScanLineEncoderConfig::new(
                SIDE,
                args.d_model,
                args.num_heads,
                args.num_layers,
                SIDE,
                CLASS_NAMES.len(),
            )
            .with_dropout(args.dropout.unwrap_or(0.1))
            .init::<MyAutodiffBackend>(&device);
            train(model, &splits, &train_samples, &args, &dir, &device)
        }
    }
}
