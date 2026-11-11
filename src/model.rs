use burn::{
    config::Config,
    module::{Module, Param},
    nn::{
        transformer::{
            TransformerEncoder, TransformerEncoderConfig,
            TransformerEncoderInput,
        },
        Dropout, DropoutConfig, Embedding, EmbeddingConfig, LayerNorm,
        LayerNormConfig, Linear, LinearConfig,
    },
    tensor::{backend::Backend, Distribution, Tensor},
};

/// What a model gets to see of a batch of scans.
#[derive(Clone, Debug)]
pub struct Scans<B: Backend> {
    /// Flattened, unit-variance scan lines: `[batch, lines, pixels]`.
    pub lines: Tensor<B, 3>,
    /// Standardised log height scale of each line: `[batch, lines]`.
    pub amplitudes: Tensor<B, 2>,
}

/// A model that maps a batch of scans to class logits. The training loop
/// only knows this.
pub trait Classifier<B: Backend> {
    /// Logits after the whole scan: `[batch, classes]`.
    fn forward(&self, scans: Scans<B>) -> Tensor<B, 2>;

    /// Logits after every line, `[batch, lines, classes]`, where entry `i`
    /// depends on lines `0..=i` only. `None` for models that need the whole
    /// scan. When present, training puts a loss on every line.
    fn forward_lines(&self, _scans: Scans<B>) -> Option<Tensor<B, 3>> {
        None
    }
}

#[derive(Config, Debug)]
pub struct ScanLineEncoderConfig {
    pub pixels_per_line: usize,
    pub d_model: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub max_lines: usize,
    pub num_classes: usize,
    #[config(default = 0.1)]
    pub dropout: f64,
}

#[derive(Module, Debug)]
pub struct ScanLineEncoder<B: Backend> {
    line_embedding: Linear<B>,
    pos_embedding: Embedding<B>,
    cls_token: Param<Tensor<B, 1>>,
    transformer: TransformerEncoder<B>,
    norm: LayerNorm<B>,
    classifier: Linear<B>,
    dropout: Dropout,
}

impl ScanLineEncoderConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> ScanLineEncoder<B> {
        ScanLineEncoder {
            line_embedding: LinearConfig::new(
                self.pixels_per_line,
                self.d_model,
            )
            .init(device),
            pos_embedding: EmbeddingConfig::new(
                self.max_lines + 1,
                self.d_model,
            )
            .init(device),
            cls_token: Param::from_tensor(Tensor::random(
                [self.d_model],
                Distribution::Uniform(-0.02, 0.02),
                device,
            )),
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
            classifier: LinearConfig::new(self.d_model, self.num_classes)
                .init(device),
            dropout: DropoutConfig::new(self.dropout).init(),
        }
    }
}

impl<B: Backend> Classifier<B> for ScanLineEncoder<B> {
    fn forward(&self, scans: Scans<B>) -> Tensor<B, 2> {
        // Input: [batch_size, num_lines, pixels_per_line], e.g., [32, 128, 128]
        let scans = scans.lines;
        let [batch_size, num_lines, _] = scans.dims();

        // Embed each scan line: [batch, num_lines, pixels_per_line] -> [batch, num_lines, d_model]
        let embedded = self.line_embedding.forward(scans);
        let device = embedded.device();

        // Prepare CLS token for each batch item: [d_model] -> [batch, 1, d_model]
        let cls_tokens = self
            .cls_token
            .val()
            .reshape([1, 1, -1])
            .repeat_dim(0, batch_size);

        // Prepend CLS token to sequence: [batch, num_lines+1, d_model]
        let x = Tensor::cat(vec![cls_tokens, embedded], 1);

        // Add positional embeddings to preserve scan line order
        let positions = Tensor::arange(0..(num_lines + 1) as i64, &device)
            .reshape([1, num_lines + 1])
            .repeat_dim(0, batch_size);
        let pos_embedded = self.pos_embedding.forward(positions);
        let x = x + pos_embedded;

        // Apply dropout for regularization
        let x = self.dropout.forward(x);

        let input = TransformerEncoderInput::new(x);
        let x = self.transformer.forward(input);

        // Extract CLS token for classification: [batch, num_lines+1, d_model] -> [batch, d_model]
        let d_model = x.dims()[2];
        let cls = x.slice([0..batch_size, 0..1]).reshape([batch_size, d_model]);

        // Final classification: [batch, d_model] -> [batch, num_classes]
        let cls = self.norm.forward(cls);
        self.classifier.forward(cls)
    }
}
