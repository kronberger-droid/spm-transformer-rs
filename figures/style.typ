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
