// Overview of the line-wise tip-state classifier, branch worktree-splice-training.
// Compile: typst compile figures/architecture.typ (also --format svg for the docs).
// figures/model.typ puts this page and the internals into one PDF.

#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge
#import "style.typ": *

#set page(width: auto, height: auto, margin: 12pt)
#set text(font: "Inter", size: 9pt)

#diagram(
  spacing: (18mm, 11mm),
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
  edge("-|>", label: shape[128 × 128 px], label-side: center),
  node((0, 1), card(data-c)[
    #title(data-c)[Per line] \
    remove slope, scale to unit variance \
    #small[the height scale is kept as an optional extra input]
  ]),
  edge("-|>", label: shape[_L_ lines × 128 px], label-side: center),
  node((0, 2), card(model-c)[
    #grid(columns: (1fr, auto), gutter: 8pt, align: horizon, [
      #title(model-c)[Line tokenizer] \
      1D CNN on each line alone #ref-tag[LeCun 1998; Baevski 2020] \
      #small[keeps 8 positions along the line, so the model sees where features sit]
    ], token)
  ]),
  edge("-|>", label: shape[_L_ tokens × 128], label-side: center),
  node((0, 3), card(model-c)[
    #grid(columns: (1fr, auto), gutter: 8pt, align: horizon, [
      #title(model-c)[Causal transformer] \
      line _i_ sees lines 0 to _i_ only #ref-tag[Vaswani 2017; Liu 2018] \
      #small[3 layers, d = 128, position = lines seen so far]
    ], mask())
  ]),
  edge("-|>", label: shape[_L_ × 128], label-side: center),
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
      #small[label switches at the cut; loss on every line teaches the model to follow a tip change; close to CutMix #ref-tag[Yun 2019]]
    ])
  ]),
  edge((-1, 1), (0, 2), "-|>", stroke: train-c),

  // Evaluation
  node((1, 4), card(eval-c, width: 50mm)[
    #title(eval-c)[Evaluation] \
    whole scans: mean AUROC #ref-tag[Hanley 1982; Fawcett 2006], balanced accuracy #ref-tag[Brodersen 2010] \
    tip changes: lines until the class follows \
    #small[on synthetic splices and on real changes labelled by hand]
  ]),
  edge((0, 4), (1, 4), "-|>", stroke: eval-c, label: shape[_L_ × 4], label-side: left),

  // Control
  node((1, 1), card(base-c, width: 50mm)[
    #title(base-c)[Control: image CNN] \
    whole image, one class at the end #ref-tag[Gordon 2020] \
    #small[the causal model matches it on whole scans]
  ]),
  edge((0, 0), (1, 1), "-|>", stroke: (paint: base-c, dash: "dashed"), bend: 20deg),
)
