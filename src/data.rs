//! Loading the dataset: label filter, group split, per-line preprocessing.
//!
//! Expects the npz written by `py/build_dataset.py`: `images` as raw heights
//! with one scan line per row, and `scores` with the published per-category
//! label scores.

use std::{fs::File, sync::Arc};

use anyhow::{bail, Context, Result};
use burn::{
    data::{dataloader::batcher::Batcher, dataset::Dataset},
    tensor::{backend::Backend, Int, Tensor, TensorData},
};
use ndarray::{Array2, Array3};
use ndarray_npy::NpzReader;

use crate::{
    labels::{class_of, class_weights, CLASS_NAMES},
    preprocess::{flatten_lines, log_amplitudes, log_stats},
    split::{assign_chunks, Split},
};

pub const SIDE: usize = 128;
const PIXELS: usize = SIDE * SIDE;

/// The images of one split, preprocessed, row-major and back to back.
pub struct Samples {
    pixels: Vec<f32>,
    /// Per scan line: standardised log of the height scale that the
    /// preprocessing divided out. `SIDE` values per image.
    amplitudes: Vec<f32>,
    pub targets: Vec<usize>,
    /// Index of each image in the unfiltered file.
    pub positions: Vec<usize>,
}

impl Samples {
    fn new() -> Self {
        Self {
            pixels: Vec::new(),
            amplitudes: Vec::new(),
            targets: Vec::new(),
            positions: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.targets.len()
    }

    pub fn image(&self, index: usize) -> &[f32] {
        &self.pixels[index * PIXELS..(index + 1) * PIXELS]
    }

    pub fn amplitude(&self, index: usize) -> &[f32] {
        &self.amplitudes[index * SIDE..(index + 1) * SIDE]
    }

    /// Every `step`-th image, for quick runs.
    pub fn every(&self, step: usize) -> Self {
        let mut out = Self::new();
        for index in (0..self.len()).step_by(step) {
            out.pixels.extend_from_slice(self.image(index));
            out.amplitudes.extend_from_slice(self.amplitude(index));
            out.targets.push(self.targets[index]);
            out.positions.push(self.positions[index]);
        }
        out
    }

    pub fn class_counts(&self) -> Vec<usize> {
        let mut counts = vec![0; CLASS_NAMES.len()];
        for &t in &self.targets {
            counts[t] += 1;
        }
        counts
    }
}

pub struct Splits {
    pub train: Arc<Samples>,
    pub valid: Arc<Samples>,
    pub test: Arc<Samples>,
    /// Inverse-frequency weights from the training split only.
    pub class_weights: Vec<f32>,
    /// Images in the file, and how many the label filter kept.
    pub total: usize,
    pub kept: usize,
    /// Mean and standard deviation of the log line scales of the training
    /// split, which standardise the amplitudes of every split.
    pub amplitude_stats: (f64, f64),
}

pub struct SplitConfig {
    pub chunk: usize,
    pub train_ratio: f32,
    pub val_ratio: f32,
    pub seed: u64,
}

pub fn load(path: &str, config: &SplitConfig) -> Result<Splits> {
    let file = File::open(path).with_context(|| format!("failed to open {path}"))?;
    let mut npz = NpzReader::new(file)?;

    let images: Array3<f32> = npz.by_name("images").context("reading `images`")?;
    let scores: Array2<f32> = npz
        .by_name("scores")
        .context("reading `scores`; the file must come from py/build_dataset.py")?;

    let (total, h, w) = images.dim();
    if h != SIDE || w != SIDE {
        bail!("expected {SIDE}x{SIDE} images, got {h}x{w}");
    }
    if scores.nrows() != total {
        bail!("{} score rows for {total} images", scores.nrows());
    }

    let assignment = assign_chunks(total, config.chunk, config.train_ratio, config.val_ratio, config.seed);
    let images = images.as_standard_layout();
    let raw = images.as_slice().context("images are not contiguous")?;

    let (mut train, mut valid, mut test) = (Samples::new(), Samples::new(), Samples::new());
    for position in 0..total {
        let row = scores.row(position);
        let Some(class) = class_of(row.as_slice().context("scores are not contiguous")?) else {
            continue;
        };
        let samples = match assignment[position] {
            Split::Train => &mut train,
            Split::Valid => &mut valid,
            Split::Test => &mut test,
        };
        samples.pixels.extend_from_slice(&raw[position * PIXELS..(position + 1) * PIXELS]);
        samples.targets.push(class);
        samples.positions.push(position);
    }

    // Amplitudes are standardised with statistics of the training split, so
    // nothing about validation or test leaks into the inputs.
    let train_stds = flatten_lines(&mut train.pixels, SIDE);
    let (mean, std) = log_stats(&train_stds);
    train.amplitudes = log_amplitudes(&train_stds, mean, std);
    for samples in [&mut valid, &mut test] {
        let stds = flatten_lines(&mut samples.pixels, SIDE);
        samples.amplitudes = log_amplitudes(&stds, mean, std);
    }

    let kept = train.len() + valid.len() + test.len();
    let class_weights = class_weights(&train.targets, CLASS_NAMES.len());
    Ok(Splits {
        train: Arc::new(train),
        valid: Arc::new(valid),
        test: Arc::new(test),
        class_weights,
        total,
        kept,
        amplitude_stats: (mean, std),
    })
}

/// The images at `positions`, preprocessed like a split, whatever their
/// label. `targets` are all 0: the caller has labels of its own.
pub fn load_positions(path: &str, positions: &[usize], amplitude_stats: (f64, f64)) -> Result<Samples> {
    let file = File::open(path).with_context(|| format!("failed to open {path}"))?;
    let mut npz = NpzReader::new(file)?;
    let images: Array3<f32> = npz.by_name("images").context("reading `images`")?;
    let (total, h, w) = images.dim();
    if h != SIDE || w != SIDE {
        bail!("expected {SIDE}x{SIDE} images, got {h}x{w}");
    }
    let images = images.as_standard_layout();
    let raw = images.as_slice().context("images are not contiguous")?;

    let mut samples = Samples::new();
    for &position in positions {
        if position >= total {
            bail!("position {position} is past the end of the file ({total} images)");
        }
        samples.pixels.extend_from_slice(&raw[position * PIXELS..(position + 1) * PIXELS]);
        samples.targets.push(0);
        samples.positions.push(position);
    }
    let stds = flatten_lines(&mut samples.pixels, SIDE);
    samples.amplitudes = log_amplitudes(&stds, amplitude_stats.0, amplitude_stats.1);
    Ok(samples)
}

#[derive(Clone)]
pub struct STMDataset {
    samples: Arc<Samples>,
}

impl STMDataset {
    pub fn new(samples: Arc<Samples>) -> Self {
        Self { samples }
    }
}

impl Dataset<STMItem> for STMDataset {
    fn get(&self, index: usize) -> Option<STMItem> {
        (index < self.samples.len()).then(|| STMItem {
            image: self.samples.image(index).to_vec(),
            amplitude: self.samples.amplitude(index).to_vec(),
            label: self.samples.targets[index] as i32,
            position: self.samples.positions[index],
        })
    }

    fn len(&self) -> usize {
        self.samples.len()
    }
}

#[derive(Clone, Debug)]
pub struct STMBatch<B: Backend> {
    pub images: Tensor<B, 3>,       // [batch_size, lines, pixels]
    pub amplitudes: Tensor<B, 2>,   // [batch_size, lines]
    pub targets: Tensor<B, 1, Int>, // [batch_size]
    /// Index of each image in the unfiltered file. A loader with several
    /// workers does not keep dataset order, so this travels with the batch.
    pub positions: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct STMItem {
    pub image: Vec<f32>,
    pub amplitude: Vec<f32>,
    pub label: i32,
    pub position: usize,
}

#[derive(Clone, Default)]
pub struct STMBatcher;

impl<B: Backend> Batcher<B, STMItem, STMBatch<B>> for STMBatcher {
    fn batch(&self, items: Vec<STMItem>, device: &B::Device) -> STMBatch<B> {
        let batch_size = items.len();
        let images: Vec<f32> = items.iter().flat_map(|item| item.image.iter().copied()).collect();
        let amplitudes: Vec<f32> = items.iter().flat_map(|item| item.amplitude.iter().copied()).collect();
        let labels: Vec<i32> = items.iter().map(|item| item.label).collect();

        STMBatch {
            images: Tensor::from_data(TensorData::new(images, [batch_size, SIDE, SIDE]), device),
            amplitudes: Tensor::from_data(TensorData::new(amplitudes, [batch_size, SIDE]), device),
            targets: Tensor::from_data(TensorData::new(labels, [batch_size]), device),
            positions: items.iter().map(|item| item.position).collect(),
        }
    }
}
