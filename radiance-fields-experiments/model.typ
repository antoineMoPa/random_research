// Build with: typst compile --pdf-standard 2.0 radiance-fields-experiments/model.typ
// Architecture counts verified against the Experiment 65 checkpoint.
#set document(title: "Radiance cycle model architecture", author: "Radiance fields experiments")
#set page(
  paper: "us-letter",
  margin: (x: 0.63in, top: 0.54in, bottom: 0.60in),
  footer: context align(right, text(8pt, fill: rgb("#536479"))[
    Radiance fields experiments #h(0.6em) · #h(0.6em) #counter(page).display("1 / 1", both: true)
  ]),
)
#set text(font: "Noto Sans", size: 9pt, fill: rgb("#182a40"))
#set par(leading: 0.55em)

#let ink = rgb("#182a40")
#let soft = rgb("#536479")
#let blue = rgb("#234f82")
#let blue-surface = rgb("#edf4fc")
#let teal = rgb("#11685f")
#let teal-surface = rgb("#eaf6f3")
#let rule = rgb("#d4dee9")
#let tokens = 8
#let heads = 4
#let blocks = 2
#let stages = (
  (name: "Text → image", width: 164, in-size: 48, out-size: 1536),
  (name: "Image → multiview", width: 164, in-size: 1536, out-size: 9216),
  (name: "Multiview → field", width: 252, in-size: 9216, out-size: 131072),
  (name: "Field → image", width: 164, in-size: 131072, out-size: 1536),
  (name: "Image → text embedding", width: 164, in-size: 1536, out-size: 48),
)
#let linear(in-size, out-size) = (in-size + 1) * out-size
#let block-size(w) = linear(w, 3 * w) + linear(w, w) + linear(w, 2 * w) + linear(2 * w, w)
#let stage-size(s) = (
  linear(s.in-size, s.width) + tokens * s.width + blocks * block-size(s.width)
  + linear(tokens, tokens) + linear(s.width, s.out-size)
)
#let total = stages.map(stage-size).sum()
#let fmt(n) = {
  let digits = str(n)
  if digits.len() <= 3 { digits } else {
    let split = digits.len() - 3
    fmt(int(digits.slice(0, split))) + "," + digits.slice(split)
  }
}
#let layer-title(body) = text(10pt, weight: "bold", fill: ink, body)
#let label(body) = text(8pt, weight: "bold", fill: blue, body)
#let small(body) = text(8pt, fill: soft, body)
#let arrow = block(width: 100%, height: 13pt, align(center + horizon, text(11pt, fill: teal)[↑]))

#let connection(name, shape, meaning, image-path: false) = block(
  width: 100%, radius: 4pt, inset: (x: 10pt, y: 6pt),
  fill: if image-path { teal-surface } else { blue-surface },
  grid(
    columns: (1fr, auto), column-gutter: 0.45em, row-gutter: 4pt,
    text(9pt, weight: "bold", fill: if image-path { teal } else { blue }, name),
    text(8.5pt, weight: "bold", shape),
    grid.cell(colspan: 2, small(meaning)),
  ),
)
#let stage(index) = {
  let s = stages.at(index)
  let main = index == 1 or index == 2
  block(
    width: 100%, radius: 4pt, stroke: 0.65pt + if main { teal } else { rule },
    inset: (x: 10pt, y: 7pt),
    grid(
      columns: (1fr, auto), column-gutter: 0.45em,
      layer-title(s.name), small(fmt(stage-size(s)) + " parameters"),
    ),
  )
}

#label[EXPERIMENTS 65–66]
#v(5pt)
#text(27pt, weight: "bold")[Radiance cycle architecture]
#v(5pt)
#text(10pt, fill: soft)[Five dense self-attention stages. Read the network from bottom to top.]
#v(15pt)

#grid(
  columns: (2.2fr, 1fr), column-gutter: 0.24in,
  [
    #set block(spacing: 1.6pt)
    #connection("Retrieved embedding", "384", "Unbounded vector used for cosine-similarity lookup.")
    #arrow
    #stage(4)
    #arrow
    #connection("Reconstructed image", "64 × 64 × 3", "Learned RGB reconstruction from the voxel field.")
    #arrow
    #stage(3)
    #arrow
    #connection("Voxel field", "64 × 64 × 64 × 4", "RGB and reference opacity per voxel.", image-path: true)
    #arrow
    #stage(2)
    #arrow
    #connection("Multiview atlas", "128 × 192 × 3", "Six 64 × 64 RGB views in a 2 × 3 grid.", image-path: true)
    #arrow
    #stage(1)
    #arrow
    #connection("Source image", "64 × 64 × 3", "RGB image from the text stage or the viewer.", image-path: true)
    #arrow
    #stage(0)
    #arrow
    #connection("Prompt embedding", "384", "Mean-pooled all-MiniLM-L6-v2 text embedding.")
  ],
  [
    #block(fill: blue-surface, radius: 4pt, width: 100%, inset: 11pt)[
      #label[TOTAL TRAINABLE PARAMETERS]
      #v(4pt)
      #text(18pt, weight: "bold")[#fmt(total)]
      #v(4pt)
      #small[237.6 MiB at float32. MiniLM, retrieval, and rendering sit outside the five-stage count.]
    ]
    #v(13pt)
    #text(9.5pt, weight: "bold", fill: teal)[Image-to-3D entry point]
    #v(3pt)
    The viewer starts at *Source image*, follows the green path, and ray-marches the predicted field at the requested camera. The learned RGB reconstruction above the field is a separate output.
    #v(12pt)
    #layer-title[Atlas camera order]
    #v(4pt)
    #table(
      columns: (1fr, 1fr, 1fr), align: center, inset: 4pt, stroke: 0.55pt + rule,
      [−X], [+X], [−Y],
      [+Y], [−Z], [+Z],
    )
    #v(11pt)
    #layer-title[Field interpretation]
    #v(3pt)
    Each cell stores view-independent RGB and opacity across one grid spacing. The ray marcher converts opacity to density for volume rendering.
    #v(12pt)
    #layer-title[Shape convention]
    #v(3pt)
    Shapes omit batch. Images are height × width × RGB. Fields are X × Y × Z × channels. The first four stage outputs use sigmoid.
  ],
)

#pagebreak()
#label[LAYER DIMENSIONS AND PARAMETER COUNTS]
#v(4pt)
#text(24pt, weight: "bold")[Inside each attention stage]
#v(5pt)
#text(9pt, fill: soft)[All five stages use eight tokens and two residual blocks. The field decoder uses width 252. The other stages use width 164.]
#v(12pt)

#let head(body) = text(8pt, weight: "bold", fill: blue, body)
#let table-style = (
  stroke: (x: none, y: 0.45pt + rule),
  inset: (x: 6pt, y: 5.5pt),
  fill: (x, y) => if y == 0 { blue-surface },
)
#let widths = (164, 252)
#let sized(op) = widths.map(w => [#fmt(op(w))])
#let qkv(w) = linear(w, 3 * w)
#let attention-out(w) = linear(w, w)
#let expand(w) = linear(w, 2 * w)
#let contract(w) = linear(2 * w, w)
#let position(w) = tokens * w

#table(
  ..table-style,
  columns: (1.25fr, 2.4fr, 0.8fr, 0.8fr),
  align: (left, left, right, right),
  table.header(head[Layer, top to bottom], head[Shape or operation], head[Width 164], head[Width 252]),
  [Output projection], [Per token, width → output chunk], [See below], [See below],
  [Token mixing], [8 → 8 across tokens for each channel], [72], [72],
  [Residual block ×2], [Each block contains the four learned layers below.], [*216,316 each*], [*509,796 each*],
  [Feed-forward contraction], [328 → 164 or 504 → 252], ..sized(contract),
  [Feed-forward expansion], [164 → 328 or 252 → 504, then GELU], ..sized(expand),
  [Attention output], [164 → 164 or 252 → 252], ..sized(attention-out),
  [Q, K, V projections], [164 → 492 or 252 → 756, split into four heads], ..sized(qkv),
  [Learned positions], [8 × 164 or 8 × 252, added after input GELU], ..sized(position),
  [Input projection], [Per token, input chunk → width, then GELU], [See below], [See below],
)
#v(7pt)
#small[Read upward within each residual block. Self-attention runs first, using four heads of 41 or 63 channels, then the feed-forward layers. Each residual addition scales its update by 0.5. The token-mixing update is added at full strength. There are no normalization layers. The 216,316 and 509,796 figures are subtotals for a single block.]
#v(17pt)

#layer-title[Stage projections]
#v(5pt)
#let projection(a, b) = [#fmt(a) → #fmt(b) #linebreak() #small[#fmt(linear(a, b)) parameters]]
#let projection-rows = stages.rev().map(s => (
  [#s.name], projection(s.in-size, s.width), projection(s.width, s.out-size), [#fmt(stage-size(s))],
)).flatten()
#table(
  ..table-style,
  columns: (1.35fr, 1.25fr, 1.25fr, 0.85fr),
  align: (left, left, left, right),
  table.header(head[Stage, top to bottom], head[Input projection per token], head[Output projection per token], head[Stage total]),
  ..projection-rows,
  table.cell(colspan: 3)[*Total trainable parameters*], [*#fmt(total)*],
)
#v(7pt)
#small[Each stage flattens its input into eight contiguous chunks, routes all eight tokens through global attention, then projects and reshapes the output. Parameters are shared across tokens within a projection. Counts include biases and learned positions.]
#v(12pt)
#small[Reference implementation: `data/radiance_cycle/core.py`. Dimensions and counts were checked against the Experiment 65 checkpoint, which supplies the architecture for Experiment 66.]
