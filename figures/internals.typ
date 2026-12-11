// Inside the causal line classifier (src/sequential.rs, default sizes):
// the layers, with the shape of the data on each arrow.
// Compile: typst compile figures/internals.typ
// figures/model.typ puts the overview and this page into one PDF.
// Every reference is in the Zotero collection "Line-wise tip-state
// classification", tagged model-foundations.

#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge
#import "style.typ": *

#set page(width: auto, height: auto, margin: 12pt)
#set text(font: "Inter", size: 9pt)

// A layer: name, detail, and the sources it comes from.
#let layer(c, name, detail, refs: none) = card(c, width: 66mm)[
  #title(c, name) \
  #small(detail)
  #if refs != none { h(1fr); ref-tag(refs) }
]

// The residual sum of a pre-norm block.
#let add = circle(radius: 6pt, fill: white, stroke: 0.8pt + model-c, align(center + horizon, text(fill: model-c, weight: "bold", "+")))

// A note beside the spine.
#let note(body, width: 54mm) = block(width: width, align(left, small(body)))

// A group label beside the spine.
#let group(c, name, body) = block(width: 36mm, align(right)[#text(weight: "bold", fill: c.darken(20%), name) \ #small(body)])

#let res = (paint: model-c, dash: "dashed", thickness: 0.8pt)

// The shape on the arrow leaving node i of the spine; none inside the
// transformer layer, where it stays L × 128.
#let shapes = (
  [1 × 128], [32 × 64], [64 × 32], [128 × 16], [128 × 8], [128],
  [_L_ × 128], none, none, none, none, none, [_L_ × 128], [_L_ × 4],
)

#align(center, text(size: 11pt, weight: "bold")[Inside the causal line classifier])
#v(-2pt)
#align(center, small[on the arrows: channels × width for one scan line, then _L_ lines × features for a scan; the batch dimension is left out])
#v(4pt)

#diagram(
  spacing: (12mm, 8mm),
  edge-stroke: 0.8pt,
  mark-scale: 80%,

  // The two stages, drawn first so they sit behind the layers.
  node(enclose: ((0, 1), (0, 5)), fill: model-c.lighten(95%), stroke: (paint: model-c.lighten(50%), dash: "dotted"), inset: 18pt, corner-radius: 6pt, snap: false),
  node(enclose: ((0, 7), (0, 12)), fill: model-c.lighten(95%), stroke: (paint: model-c.lighten(50%), dash: "dotted"), inset: 18pt, corner-radius: 6pt, snap: false),

  node((-1, 3), group(model-c)[Line tokenizer][each line on its own: lines never see each other here, all _L_ lines run in parallel. A convolutional front end, as in #ref-tag[Baevski 2020; Xiao 2021], not the image patches of #ref-tag[Dosovitskiy 2021]]),
  node((-1, 9.5), group(model-c)[3 × transformer layer][pre-norm #ref-tag[Xiong 2020]; the only place where lines meet. The shape stays _L_ × 128 throughout]),

  // The spine, one arrow from each layer to the next, labelled with the
  // shape that passes along it.
  ..range(14).map(i => {
    let s = shapes.at(i)
    if s == none { edge((0, i), (0, i + 1), "-|>") } else {
      edge((0, i), (0, i + 1), "-|>", label: shape(s), label-side: center)
    }
  }),

  // Tokenizer
  node((0, 0), layer(data-c)[One scan line][slope removed, unit variance]),
  node((0, 1), layer(model-c, refs: [LeCun 1998; Nair 2010])[Conv1d, kernel 7, stride 2][then ReLU]),
  node((0, 2), layer(model-c)[Conv1d, kernel 3, stride 2][then ReLU]),
  node((0, 3), layer(model-c)[Conv1d, kernel 3, stride 2][then ReLU]),
  node((0, 4), layer(model-c, refs: [He 2015])[Adaptive average pool][to 8 positions along the line]),
  node((0, 5), layer(model-c)[Flatten, Linear 1024 → 128][one token for the line]),

  node((1, 0), note[After the scan is levelled line by line, so a tip change shows up as a change in texture, not in height.]),
  node((1, 2), note[Each convolution halves the width: 128 → 64 → 32 → 16 pixels, while the channels grow from 1 to 128.]),
  node((1, 4), grid(columns: (auto, auto), gutter: 6pt, align: horizon, token, note(width: 42mm)[Pooling keeps 8 positions, not 1: the model can tell whether the features of the next line sit above these or are shifted, which separates atoms from rows.])),

  // Sequence
  node((0, 6), layer(model-c, refs: [Vaswani 2017; Srivastava 2014])[Stack the _L_ tokens][add sinusoidal position (and, optionally, Linear(height scale)); dropout 0.1]),
  node((1, 6), note[Position counts the lines seen so far. Training starts at a random line, so a class cannot be tied to an absolute line of the image.]),

  node((0, 7), layer(model-c, refs: [Ba 2016])[LayerNorm][]),
  node((0, 8), layer(model-c, refs: [Vaswani 2017; Liu 2018])[Causal self-attention][4 heads × 32; line _i_ attends to lines 0 … _i_]),
  node((0, 9), add),
  node((0, 10), layer(model-c, refs: [Ba 2016])[LayerNorm][]),
  node((0, 11), layer(model-c, refs: [Hendrycks 2016])[Feed-forward][Linear 128 → 512, GELU, Linear 512 → 128; per line]),
  node((0, 12), add),

  edge((0, 6.8), (-0.555, 6.8), (-0.555, 9), (0, 9), "-|>", stroke: res),
  edge((0, 9.5), (-0.555, 9.5), (-0.555, 12), (0, 12), "-|>", stroke: res),

  node((1, 8), grid(columns: (auto, auto), gutter: 6pt, align: horizon, mask(), note(width: 42mm)[Causal mask: row _i_ may look at columns 0 … _i_. A prediction never uses a line that is not scanned yet.])),
  node((1, 10.5), note[Dashed: residual connections #ref-tag[He 2016], which carry each line's token past the block.]),

  // Head
  node((0, 13), layer(model-c)[LayerNorm, Linear 128 → 4][softmax per line]),
  node((0, 14), layer(eval-c)[A class after every line][atoms · dimers · rows · defects]),
  node((1, 13.5), note[Training puts a cross-entropy loss on every line. In a splice the label switches at the cut, which is how the model learns to follow a tip change; the idea is close to CutMix #ref-tag[Yun 2019], cut along scan lines.]),
)

#v(6pt)
#let params = (
  ([Tokenizer convolutions], "31 168"),
  ([Token projection, 1024 → 128], "131 200"),
  ([Transformer, 3 layers × 198 272], "594 816"),
  ([Final norm and head], "772"),
  (strong[Total], strong[757 956]),
)
#align(center, block(width: 120mm)[
  #small[*Parameters* (d = 128, 4 heads, 3 layers, 4 classes; the optional height-scale input adds 256). Most sit in the transformer, and the next most in the projection that turns 8 positions × 128 channels into one token.]
  #v(2pt)
  #table(
    columns: (1fr, auto),
    stroke: none,
    inset: (x: 4pt, y: 2pt),
    align: (left, right),
    table.hline(stroke: 0.5pt + luma(170)),
    ..params.slice(0, 4).flatten().map(x => text(size: 8pt, x)),
    table.hline(stroke: 0.5pt + luma(170)),
    ..params.at(4).map(x => text(size: 8pt, x)),
  )
])

#v(4pt)
#align(center, block(width: 150mm, align(left)[
  #text(size: 8pt, weight: "bold")[References] #small[(both pages; all in the Zotero collection "Line-wise tip-state classification")]
  #v(1pt)
  #set par(hanging-indent: 8pt, spacing: 3pt)
  #let half = calc.ceil(references.len() / 2)
  #grid(columns: (1fr, 1fr), gutter: 10pt, ..(references.slice(0, half), references.slice(half)).map(rs => text(size: 7pt, fill: luma(60))[
    #for r in rs [#r #parbreak()]
  ]))
]))
