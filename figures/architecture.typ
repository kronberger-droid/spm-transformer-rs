// Overview of the line-wise tip-state classifier, branch worktree-splice-training.
// Compile: typst compile figures/architecture.typ (also --format svg for the docs).

#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge

#set page(width: auto, height: auto, margin: 12pt)
#set text(font: "Inter", size: 9pt)

// Palette: one colour per role.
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

#diagram(
  spacing: (10mm, 7mm),
  edge-stroke: 0.8pt,
  mark-scale: 80%,

  // Spine
  node((0, 0), card(data-c)[
    #grid(columns: (auto, 1fr), gutter: 8pt, align: horizon, scan(), [
      #title(data-c)[STM scan] \
      128 × 128 px, recorded line by line \
      #small[hsi100.npz, single-state images, 4 classes]
    ])
  ]),
  edge("-|>"),
  node((0, 1), card(data-c)[
    #title(data-c)[Per line] \
    remove slope, scale to unit variance \
    #small[the height scale is kept as an optional extra input]
  ]),
  edge("-|>"),
  node((0, 2), card(model-c)[
    #grid(columns: (1fr, auto), gutter: 8pt, align: horizon, [
      #title(model-c)[Line tokenizer] \
      1D CNN on each line alone \
      #small[keeps 8 positions along the line, so the model sees where features sit]
    ], token)
  ]),
  edge("-|>"),
  node((0, 3), card(model-c)[
    #grid(columns: (1fr, auto), gutter: 8pt, align: horizon, [
      #title(model-c)[Causal transformer] \
      line _i_ sees lines 0 to _i_ only \
      #small[3 layers, d = 128, position = lines seen so far]
    ], mask())
  ]),
  edge("-|>"),
  node((0, 4), card(model-c)[
    #title(model-c)[A class after every line] \
    atoms · dimers · rows · defects \
    #small[usable while the scan is still running]
  ]),

  // Training: splices
  node((-1, 1), card(train-c, width: 50mm)[
    #grid(columns: (auto, 1fr), gutter: 8pt, align: horizon, scan(split: 6, w: 12mm), [
      #title(train-c)[Training: splices] \
      top of scan A, bottom of scan B \
      #small[label switches at the cut; loss on every line teaches the model to follow a tip change]
    ])
  ]),
  edge((-1, 1), (0, 2), "-|>", stroke: train-c),

  // Evaluation
  node((1, 4), card(eval-c, width: 50mm)[
    #title(eval-c)[Evaluation] \
    whole scans: mean AUROC \
    tip changes: lines until the class follows \
    #small[on synthetic splices and on real changes labelled by hand]
  ]),
  edge((0, 4), (1, 4), "-|>", stroke: eval-c),

  // Control
  node((1, 1), card(base-c, width: 50mm)[
    #title(base-c)[Control: image CNN] \
    Gordon 2020, whole image, one class at the end \
    #small[the causal model matches it on whole scans]
  ]),
  edge((0, 0), (1, 1), "-|>", stroke: (paint: base-c, dash: "dashed"), bend: 20deg),
)
