// Palette and building blocks shared by the figures.

// One colour per role.
#let data-c = rgb("#3b6fb6")
#let model-c = rgb("#7a4fb0")
#let train-c = rgb("#d07a1f")
#let eval-c = rgb("#2f8f5b")
#let base-c = rgb("#777777")

#let card(c, body, width: 58mm) = block(
  width: width,
  inset: 7pt,
  radius: 4pt,
  fill: c.lighten(88%),
  stroke: 0.8pt + c,
  align(left, body),
)
#let title(c, t) = text(weight: "bold", fill: c.darken(20%), t)
#let small(t) = text(size: 7.5pt, fill: luma(80), t)

// An author-year citation, resolved in `references` below.
#let ref-tag(t) = text(size: 6.5pt, fill: luma(110))[\[#t\]]

// Every source cited in the figures, all in the Zotero collection
// "Line-wise tip-state classification" (tag model-foundations, plus Gordon).
#let references = (
  [*Ba 2016*: J. L. Ba, J. R. Kiros, G. E. Hinton, Layer Normalization, arXiv:1607.06450.],
  [*Baevski 2020*: A. Baevski et al., wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations, NeurIPS 2020, arXiv:2006.11477.],
  [*Brodersen 2010*: K. H. Brodersen et al., The Balanced Accuracy and Its Posterior Distribution, ICPR 2010, doi:10.1109/ICPR.2010.764.],
  [*Dosovitskiy 2021*: A. Dosovitskiy et al., An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale, ICLR 2021, arXiv:2010.11929.],
  [*Fawcett 2006*: T. Fawcett, An introduction to ROC analysis, Pattern Recognit. Lett. 27, 861 (2006), doi:10.1016/j.patrec.2005.10.010.],
  [*Gordon 2020*: O. Gordon, F. Junqueira, P. Moriarty, Embedding Human Heuristics in Machine-Learning-Enabled Probe Microscopy, Mach. Learn.: Sci. Technol. (2020).],
  [*Hanley 1982*: J. A. Hanley, B. J. McNeil, The meaning and use of the area under a receiver operating characteristic (ROC) curve, Radiology 143, 29 (1982), doi:10.1148/radiology.143.1.7063747.],
  [*He 2015*: K. He et al., Spatial Pyramid Pooling in Deep Convolutional Networks for Visual Recognition, IEEE TPAMI 37 (2015), doi:10.1109/TPAMI.2015.2389824.],
  [*He 2016*: K. He et al., Deep Residual Learning for Image Recognition, CVPR 2016, doi:10.1109/CVPR.2016.90.],
  [*Hendrycks 2016*: D. Hendrycks, K. Gimpel, Gaussian Error Linear Units (GELUs), arXiv:1606.08415.],
  [*LeCun 1998*: Y. LeCun et al., Gradient-based learning applied to document recognition, Proc. IEEE 86, 2278 (1998), doi:10.1109/5.726791.],
  [*Liu 2018*: P. J. Liu et al., Generating Wikipedia by Summarizing Long Sequences, ICLR 2018, arXiv:1801.10198.],
  [*Nair 2010*: V. Nair, G. E. Hinton, Rectified Linear Units Improve Restricted Boltzmann Machines, ICML 2010.],
  [*Srivastava 2014*: N. Srivastava et al., Dropout: A Simple Way to Prevent Neural Networks from Overfitting, JMLR 15, 1929 (2014).],
  [*Vaswani 2017*: A. Vaswani et al., Attention Is All You Need, NeurIPS 2017, arXiv:1706.03762.],
  [*Xiao 2021*: T. Xiao et al., Early Convolutions Help Transformers See Better, NeurIPS 2021, arXiv:2106.14881.],
  [*Xiong 2020*: R. Xiong et al., On Layer Normalization in the Transformer Architecture, ICML 2020, arXiv:2002.04745.],
  [*Yun 2019*: S. Yun et al., CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features, ICCV 2019, arXiv:1905.04899.],
)

// A tensor shape, e.g. `shape[32 × 64]`.
#let shape(t) = box(
  inset: (x: 4pt, y: 2.5pt),
  radius: 2pt,
  fill: white,
  stroke: 0.5pt + luma(170),
  text(font: "DejaVu Sans Mono", size: 7.5pt, t),
)

// A scan as stacked lines; `split` colours the lines below it differently.
#let scan(n: 10, split: none, w: 16mm) = stack(
  spacing: 1pt,
  ..range(n).map(i => rect(
    width: w,
    height: 2pt,
    stroke: none,
    fill: if split != none and i >= split { train-c.lighten(30%) } else { data-c.lighten(30%) },
  )),
)

// Causal mask: line i (row) may look at lines 0..=i (columns).
#let mask(n: 6, s: 4.5pt) = grid(
  columns: n,
  gutter: 0.8pt,
  ..range(n * n).map(k => {
    let (r, c) = (calc.div-euclid(k, n), calc.rem(k, n))
    rect(width: s, height: s, stroke: none, fill: if c <= r { model-c.lighten(20%) } else { luma(230) })
  }),
)

// One token per line, 8 positions kept along it.
#let token = grid(
  columns: 8,
  gutter: 0.8pt,
  ..range(8).map(_ => rect(width: 4pt, height: 6pt, stroke: none, fill: model-c.lighten(35%))),
)
