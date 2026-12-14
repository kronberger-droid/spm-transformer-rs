//! The full-image CNN of Gordon 2020, as the control for every other model.
//!
//! Layer sizes follow the paper's text and the network schematic in its
//! supplementary material: convolutions with 32, 32 | 64, 64 | 128, 128
//! filters, the first 7x7 with stride 2 and the others 3x3, a 2x2 max pool
//! after each pair, flatten, dropout, and a dense layer from 6272 features to
//! the classes.
//!
//! Padding is not stated. 6272 = 128 * 7 * 7 is reached from a 128x128 input
//! only if the first convolution is unpadded and the others keep their size,
//! so that is what this does. Activation (ReLU) and dropout rate are not
//! stated either and are our choice.

use burn::{
    config::Config,
    module::Module,
    nn::{
        conv::{Conv2d, Conv2dConfig},
        pool::{MaxPool2d, MaxPool2dConfig},
        Dropout, DropoutConfig, Linear, LinearConfig, PaddingConfig2d, Relu,
    },
    tensor::{backend::Backend, Tensor},
};

use crate::model::{Classifier, Scans};

/// Features after the last pool for a 128x128 input.
const FLAT: usize = 128 * 7 * 7;

#[derive(Config, Debug)]
pub struct ImageCnnConfig {
    pub num_classes: usize,
    #[config(default = 0.5)]
    pub dropout: f64,
}

#[derive(Module, Debug)]
pub struct ImageCnn<B: Backend> {
    conv1a: Conv2d<B>,
    conv1b: Conv2d<B>,
    conv2a: Conv2d<B>,
    conv2b: Conv2d<B>,
    conv3a: Conv2d<B>,
    conv3b: Conv2d<B>,
    pool: MaxPool2d,
    relu: Relu,
    dropout: Dropout,
    head: Linear<B>,
}

impl ImageCnnConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> ImageCnn<B> {
        let same = |channels: [usize; 2]| {
            Conv2dConfig::new(channels, [3, 3])
                .with_padding(PaddingConfig2d::Same)
                .init(device)
        };
        ImageCnn {
            conv1a: Conv2dConfig::new([1, 32], [7, 7])
                .with_stride([2, 2])
                .with_padding(PaddingConfig2d::Valid)
                .init(device),
            conv1b: same([32, 32]),
            conv2a: same([32, 64]),
            conv2b: same([64, 64]),
            conv3a: same([64, 128]),
            conv3b: same([128, 128]),
            pool: MaxPool2dConfig::new([2, 2]).with_strides([2, 2]).init(),
            relu: Relu::new(),
            dropout: DropoutConfig::new(self.dropout).init(),
            head: LinearConfig::new(FLAT, self.num_classes).init(device),
        }
    }
}

impl<B: Backend> Classifier<B> for ImageCnn<B> {
    fn forward(&self, scans: Scans<B>) -> Tensor<B, 2> {
        let [batch, lines, pixels] = scans.lines.dims();
        let x = scans.lines.reshape([batch, 1, lines, pixels]);

        let x = self.relu.forward(self.conv1a.forward(x));
        let x = self.pool.forward(self.relu.forward(self.conv1b.forward(x)));
        let x = self.relu.forward(self.conv2a.forward(x));
        let x = self.pool.forward(self.relu.forward(self.conv2b.forward(x)));
        let x = self.relu.forward(self.conv3a.forward(x));
        let x = self.pool.forward(self.relu.forward(self.conv3b.forward(x)));

        let x = x.reshape([batch, FLAT]);
        self.head.forward(self.dropout.forward(x))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;

    #[test]
    fn flatten_size_matches_the_paper() {
        let device = Default::default();
        let model = ImageCnnConfig::new(4).init::<NdArray>(&device);
        // The reshape to FLAT inside forward panics if the padding is wrong.
        let logits = model.forward(Scans {
            lines: Tensor::zeros([2, 128, 128], &device),
            amplitudes: Tensor::zeros([2, 128], &device),
        });
        assert_eq!(logits.dims(), [2, 4]);
    }
}
