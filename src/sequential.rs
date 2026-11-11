//! Causal scan-line transformer: a prediction after every line, from the
//! lines seen so far.
//!
//! Differences from `ScanLineEncoder`, and why:
//!
//! - The tokenizer is a strided 1D CNN that keeps `POSITIONS` positions along
//!   the line. A token that is pooled to a single vector says what spacing
//!   the features of a line have but not where they sit, so the model cannot
//!   tell whether the features of the next line are above them or shifted.
//!   Gordon 2020 needed that to separate atoms from rows.
//! - Attention is causal and there is no CLS token. Every line's output is
//!   classified, and training puts a loss on each.
//! - Position is the number of lines seen so far, as fixed sinusoids. Training
//!   starts at a random line, so the model cannot tie a class to an absolute
//!   line of the image.
//! - The height scale of each line, which unit-variance scaling removes, can
//!   be given back as an extra input.

use burn::{
    config::Config,
    module::Module,
    nn::{
        attention::generate_autoregressive_mask,
        conv::{Conv1d, Conv1dConfig},
        pool::{AdaptiveAvgPool1d, AdaptiveAvgPool1dConfig},
        transformer::{TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput},
        Dropout, DropoutConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig, PaddingConfig1d,
        PositionalEncoding, PositionalEncodingConfig, Relu,
    },
    tensor::{backend::Backend, Tensor},
};

use crate::model::{Classifier, Scans};

/// Positions kept along a line after the tokenizer.
const POSITIONS: usize = 8;
/// Channels of the last tokenizer convolution.
const CHANNELS: usize = 128;

#[derive(Config, Debug)]
pub struct CausalLineEncoderConfig {
    pub d_model: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub max_lines: usize,
    pub num_classes: usize,
    #[config(default = 0.1)]
    pub dropout: f64,
    /// Feed each line's log height scale to the model.
    #[config(default = false)]
    pub use_amplitude: bool,
}

#[derive(Module, Debug)]
pub struct CausalLineEncoder<B: Backend> {
    conv1: Conv1d<B>,
    conv2: Conv1d<B>,
    conv3: Conv1d<B>,
    pool: AdaptiveAvgPool1d,
    relu: Relu,
    project: Linear<B>,
    amplitude: Option<Linear<B>>,
    positions: PositionalEncoding<B>,
    dropout: Dropout,
    transformer: TransformerEncoder<B>,
    norm: LayerNorm<B>,
    head: Linear<B>,
}

impl CausalLineEncoderConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> CausalLineEncoder<B> {
        // Each convolution halves the width: 128 -> 64 -> 32 -> 16 pixels.
        let conv = |channels: [usize; 2], kernel: usize| {
            Conv1dConfig::new(channels[0], channels[1], kernel)
                .with_stride(2)
                .with_padding(PaddingConfig1d::Explicit(kernel / 2))
                .init(device)
        };
        CausalLineEncoder {
            conv1: conv([1, 32], 7),
            conv2: conv([32, 64], 3),
            conv3: conv([64, CHANNELS], 3),
            pool: AdaptiveAvgPool1dConfig::new(POSITIONS).init(),
            relu: Relu::new(),
            project: LinearConfig::new(CHANNELS * POSITIONS, self.d_model).init(device),
            amplitude: self
                .use_amplitude
                .then(|| LinearConfig::new(1, self.d_model).init(device)),
            positions: PositionalEncodingConfig::new(self.d_model)
                .with_max_sequence_size(self.max_lines)
                .init(device),
            dropout: DropoutConfig::new(self.dropout).init(),
            transformer: TransformerEncoderConfig::new(
                self.d_model,
                self.d_model * 4,
                self.num_heads,
                self.num_layers,
            )
            .with_dropout(self.dropout)
            .with_norm_first(true)
            .init(device),
            norm: LayerNormConfig::new(self.d_model).init(device),
            head: LinearConfig::new(self.d_model, self.num_classes).init(device),
        }
    }
}

impl<B: Backend> CausalLineEncoder<B> {
    /// One token per scan line: `[batch, lines, pixels]` to
    /// `[batch, lines, d_model]`. Lines do not see each other here.
    fn tokenize(&self, lines: Tensor<B, 3>) -> Tensor<B, 3> {
        let [batch, num_lines, pixels] = lines.dims();
        let x = lines.reshape([batch * num_lines, 1, pixels]);
        let x = self.relu.forward(self.conv1.forward(x));
        let x = self.relu.forward(self.conv2.forward(x));
        let x = self.relu.forward(self.conv3.forward(x));
        let x = self.pool.forward(x).reshape([batch * num_lines, CHANNELS * POSITIONS]);
        let d_model = self.project.weight.dims()[1];
        self.project.forward(x).reshape([batch, num_lines, d_model])
    }

    /// Logits after every line: `[batch, lines, classes]`.
    fn logits_per_line(&self, scans: Scans<B>) -> Tensor<B, 3> {
        let [batch, num_lines, _] = scans.lines.dims();
        let device = scans.lines.device();

        let mut x = self.tokenize(scans.lines);
        if let Some(amplitude) = &self.amplitude {
            x = x + amplitude.forward(scans.amplitudes.reshape([batch, num_lines, 1]));
        }
        let x = self.dropout.forward(self.positions.forward(x));

        // `true` in a Burn attention mask means "may not attend";
        // this one is `true` above the diagonal, i.e. on later lines.
        let mask = generate_autoregressive_mask::<B>(batch, num_lines, &device);
        let x = self
            .transformer
            .forward(TransformerEncoderInput::new(x).mask_attn(mask));

        self.head.forward(self.norm.forward(x))
    }
}

impl<B: Backend> Classifier<B> for CausalLineEncoder<B> {
    fn forward(&self, scans: Scans<B>) -> Tensor<B, 2> {
        let per_line = self.logits_per_line(scans);
        let [batch, num_lines, classes] = per_line.dims();
        per_line
            .slice([0..batch, num_lines - 1..num_lines])
            .reshape([batch, classes])
    }

    fn forward_lines(&self, scans: Scans<B>) -> Option<Tensor<B, 3>> {
        Some(self.logits_per_line(scans))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::{backend::NdArray, tensor::Distribution};

    type B = NdArray;

    fn model(use_amplitude: bool) -> CausalLineEncoder<B> {
        CausalLineEncoderConfig::new(32, 4, 2, 128, 4)
            .with_dropout(0.0)
            .with_use_amplitude(use_amplitude)
            .init(&Default::default())
    }

    fn scans(lines: usize) -> Scans<B> {
        let device = Default::default();
        Scans {
            lines: Tensor::random([2, lines, 128], Distribution::Normal(0.0, 1.0), &device),
            amplitudes: Tensor::random([2, lines], Distribution::Normal(0.0, 1.0), &device),
        }
    }

    fn max_abs_diff(a: Tensor<B, 3>, b: Tensor<B, 3>) -> f32 {
        (a - b).abs().max().into_scalar()
    }

    #[test]
    fn shapes() {
        let m = model(true);
        assert_eq!(m.forward_lines(scans(128)).unwrap().dims(), [2, 128, 4]);
        assert_eq!(m.forward(scans(128)).dims(), [2, 4]);
        // Fewer lines than the maximum are fine.
        assert_eq!(m.forward_lines(scans(40)).unwrap().dims(), [2, 40, 4]);
    }

    #[test]
    fn a_later_line_does_not_change_earlier_predictions() {
        for use_amplitude in [false, true] {
            let m = model(use_amplitude);
            let a = scans(24);
            let cut = 10;

            // Replace lines `cut..` and their amplitudes with something else.
            let other = scans(24);
            let lines = Tensor::cat(
                vec![a.lines.clone().slice([0..2, 0..cut]), other.lines.slice([0..2, cut..24])],
                1,
            );
            let amplitudes = Tensor::cat(
                vec![a.amplitudes.clone().slice([0..2, 0..cut]), other.amplitudes.slice([0..2, cut..24])],
                1,
            );

            let out_a = m.forward_lines(a).unwrap();
            let out_b = m.forward_lines(Scans { lines, amplitudes }).unwrap();

            let before = max_abs_diff(
                out_a.clone().slice([0..2, 0..cut]),
                out_b.clone().slice([0..2, 0..cut]),
            );
            let after = max_abs_diff(out_a.slice([0..2, cut..24]), out_b.slice([0..2, cut..24]));
            assert!(before < 1e-5, "earlier predictions moved by {before}");
            assert!(after > 1e-3, "later predictions should differ, moved by {after}");
        }
    }

    #[test]
    fn a_prefix_gives_the_same_predictions_as_the_full_scan() {
        // What the model says after 16 lines must not depend on whether the
        // remaining lines exist yet. This is what makes it usable while scanning.
        let m = model(true);
        let full = scans(48);
        let prefix = Scans {
            lines: full.lines.clone().slice([0..2, 0..16]),
            amplitudes: full.amplitudes.clone().slice([0..2, 0..16]),
        };
        let out_full = m.forward_lines(full).unwrap().slice([0..2, 0..16]);
        let out_prefix = m.forward_lines(prefix).unwrap();
        assert!(max_abs_diff(out_full, out_prefix) < 1e-5);
    }

    #[test]
    fn amplitude_is_ignored_unless_enabled() {
        let m = model(false);
        let a = scans(16);
        let b = Scans { lines: a.lines.clone(), amplitudes: a.amplitudes.clone() * 3.0 + 1.0 };
        assert!(max_abs_diff(m.forward_lines(a).unwrap(), m.forward_lines(b).unwrap()) == 0.0);
    }
}
