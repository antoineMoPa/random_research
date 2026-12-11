// Build with: typst compile --pdf-standard 2.0 image-radiance-fields-experiments/model.typ image-radiance-fields-experiments/experiment-221-architecture.pdf
#set document(title: "Image-to-radiance-field architecture · Experiment 221")
#set page(paper: "us-letter", margin: (x: .64in, y: .57in),
  footer: context align(right, text(8pt, fill: rgb("#536479"))[
    Image-to-radiance-field experiments · 221 #h(1em) #counter(page).display("1 / 1", both: true)
  ]))
#set text(font: "Noto Sans", size: 9pt, fill: rgb("#182a40"))
#set par(leading: .55em)
#set heading(numbering: none)
#let blue = rgb("#234f82")
#let teal = rgb("#11685f")
#let soft = rgb("#536479")
#let rule = rgb("#d4dee9")
#let tint = rgb("#edf4fc")
#let fmt(n) = {
  let s = str(n)
  if s.len() <= 3 { s } else {
    let split = s.len() - 3
    fmt(int(s.slice(0, split))) + "," + s.slice(split)
  }
}
#let title(kicker, label) = [
  #text(8pt, fill: blue, weight: "bold", kicker)
  #v(4pt)
  #text(25pt, weight: "bold", label)
  #v(9pt)
]
#let card(name, shape, detail) = block(width: 100%, radius: 4pt, fill: tint, inset: (x: 8pt, y: 5pt))[
  #strong(name) #h(.5em) #text(fill: blue, shape) \
  #text(8pt, fill: soft, detail)
]
#let arrow = align(center, text(10pt, fill: teal)[↑])
#let layers(..cells) = table(
  columns: (1.25fr, 1.7fr, 2fr, .62fr), inset: (x: 5pt, y: 4pt), stroke: .45pt + rule,
  table.header([*Layer*], [*Input → output*], [*Operation / connection*], [*Params*]), ..cells
)
#let patch-widths = (16, 17, 21)
#let pixel-widths = (18, 19, 23, 25, 27, 29, 31, 34, 36, 39, 43, 46, 50, 54, 58,
                    63, 68, 74, 80, 86, 93, 101, 109, 118, 127, 137, 148, 160, 173, 187)
#let block-params(w, k, mask: false, boost: false) = (
  433 * w + 4 + 33 * k + (if mask { 306 } else { 0 }) + (if boost { 1 } else { 0 })
)
#let stem = 86108
#let patch-total = patch-widths.map(w => block-params(w, 8)).sum()
#let pixel-total = range(30).map(i => block-params(pixel-widths.at(i), if i < 7 { 4 } else { 3 },
  mask: i >= 7, boost: i >= 12)).sum()
#let total = stem + patch-total + pixel-total
#assert.eq(total, 1097519)
#assert.eq(block-params(187, 3, mask: true, boost: true), 81381)

#title("EXPERIMENT 221", "Image-to-radiance-field architecture")
Read the network from bottom to top. Tensor shapes omit the batch axis unless shown.
#v(9pt)
#grid(columns: (1.85fr, 1fr), column-gutter: .23in, [
  #set block(spacing: 2pt)
  #card("Monochrome voxel field", "16 × 16 × 16 × 4", "World X × Y × Z × (R, G, B, α). Gray RGB = (0.75, 0.75, 0.75). Opacity is learned.")
  #arrow
  #card("Field output", "4 × 16³ → 16³ × 4", "Sigmoid on the opacity logit, constant RGB, then move channels last.")
  #arrow
  #card("Image-conditioned refinement", "4 × 16³ → 4 × 16³", "3 patch-only and 30 pixel-conditioned residual blocks. All preserve spatial resolution.")
  #arrow
  #card("Base voxel logits", "16 × 4³ → 4 × 16³", "Two transposed 3D convolutions and one 3D convolution.")
  #arrow
  #card("Global image descriptor", "256 × 32 → 32 → 16 × 4³", "Mean over patch tokens, linear expansion, then reshape to a volume.")
  #arrow
  #card("Contextual patch embeddings", "256 × 32", "Two self-attention layers. The same tokens also feed the local refinement blocks as a 32 × 16 × 16 patch map.")
  #arrow
  #card("Source image", "64 × 64 × 3", "One RGB image in [0, 1]. A strided convolution makes 256 non-overlapping 4 × 4 patches.")
], [
  #block(fill: tint, radius: 4pt, inset: 10pt, width: 100%)[
    #text(8pt, fill: blue, weight: "bold")[MODEL SIZE]
    #v(4pt)
    #text(17pt, weight: "bold")[#fmt(total)]
    #linebreak() learned parameters
    #v(6pt)
    4,390,076 bytes of FP32 parameters (4.39 MB). The serialized checkpoint is 4,526,943 bytes (4.53 MB).
  ]
  #v(9pt)
  *Parameter allocation* \
  Encoder and decoder #h(1fr) #fmt(stem) \
  Patch-only refinement #h(1fr) #fmt(patch-total) \
  Pixel refinement #h(1fr) #fmt(pixel-total)

  #v(8pt)
  *Experiment 221 training* \
  Experiment 221 updated 81,381 parameters in its appended block and froze the inherited weights.

  #v(8pt)
  *Inference interface* \
  Input is `[B, 64, 64, 3]`. Output is `[B, 16, 16, 16, 4]`. A separate renderer ray-marches the field for a requested camera. The source camera convention uses yaw 139° and pitch 35.26°. Input pixels supply all inference conditioning.
])
#v(9pt)
#text(8pt, fill: soft)[Source of record is `experiment.py` and the Experiment 221 recipe and checkpoint. Shapes and counts were checked with a CPU forward pass and the loaded state dictionary.]

#pagebreak()
#title("LAYER DIMENSIONS", "Encoder and base volume")
For 2D and 3D convolutions, dimensions are channels first. A token sequence is token count × feature width.
== RGB input and patch embeddings
#layers(
  [Axis reorder], [64 × 64 × 3 → 3 × 64 × 64], [Height-width-RGB to channel-first pixels.], [0],
  [Patch Conv2D], [3 × 64 × 64 → 32 × 16 × 16], [4 × 4 kernel and stride 4, zero padding.], [1,568],
  [Flatten and transpose], [32 × 16 × 16 → 256 × 32], [One row per image patch.], [0],
  [Position addition], [256 × 32 → 256 × 32], [Adds learned 256 × 32 position vectors.], [8,192],
)
== Transformer encoder
Each row below runs once per block, for two blocks. Each block totals *8,544 parameters*. LayerNorm is applied before each branch. Residual adds preserve the token shape.
#layers(
  [LayerNorm 1], [256 × 32 → 256 × 32], [Normalize each token across its 32 features.], [64],
  [Q, K, V projections], [256 × 32 → 3 × 256 × 32], [Three affine projections. Each is split into four heads of width 8.], [3,168],
  [Scaled dot-product attention], [Q, K, V → 4 × 256 × 8], [Per head, 256 × 256 scores and a softmax-weighted sum of values.], [0],
  [Head concat, projection and skip], [4 × 256 × 8 → 256 × 32], [Join heads, project 32 → 32, then add branch input.], [1,056],
  [LayerNorm 2], [256 × 32 → 256 × 32], [Normalize each token before the feed-forward branch.], [64],
  [Linear + ReLU], [256 × 32 → 256 × 64], [Feed-forward expansion and activation.], [2,112],
  [Linear + residual add], [256 × 64 → 256 × 32], [Project to width 32 and add branch input.], [2,080],
)
== Global descriptor and base field decoder
#layers(
  [Mean over patches], [256 × 32 → 32], [Global image descriptor. The local path keeps the full patch map.], [0],
  [Linear + reshape], [32 → 1,024 → 16 × 4³], [Seed volume with 16 feature channels.], [33,792],
  [Transpose Conv3D + GELU], [16 × 4³ → 16 × 8³], [4³ kernel, stride 2, padding 1.], [16,400],
  [Transpose Conv3D + GELU], [16 × 8³ → 8 × 16³], [4³ kernel, stride 2, padding 1.], [8,200],
  [Conv3D], [8 × 16³ → 4 × 16³], [3³ kernel, stride 1, padding 1. Returns base voxel logits.], [868],
)

#pagebreak()
#title("LAYER DIMENSIONS", "Local refinement and output")
Every refinement block receives the preceding 4 × 16³ voxel logits. The first three use patch features. The following 30 also use pixels. Page 4 specifies each block’s width and mask configuration.

== Image connections
#layers(
  [Reshape patch tokens], [256 × 32 → 32 × 16 × 16], [Shared contextual patch map used by every refinement block.], [0],
  [Patch reduction], [32 × 16 × 16 → K × 16 × 16], [1 × 1 Conv2D. K is 8 with patches only, 4 with pixels, or 3 with pixels and a mask.], [33K],
  [Pixel features], [3 × 64 × 64 → 4 × 64 × 64], [RGB plus maximum absolute channel difference from the median border color.], [0],
  [Mask Conv2D + GELU], [4 × 64 × 64 → 8 × 64 × 64], [3 × 3 kernel with padding 1. Mask blocks only.], [296],
  [Mask Conv2D + sigmoid], [8 × 64 × 64 → 1 × 64 × 64], [1 × 1 kernel. Foreground probability appended to the pixel features.], [9],
  [Sample image features], [K × 16 × 16 and up to 5 × 64 × 64 → 8 × 16³], [Project voxel centers onto the fixed input view and bilinearly sample the feature maps. Join channels and reshape.], [0],
)
== Residual volume and opacity
#layers(
  [Feature concat], [4 × 16³ and 8 × 16³ → 12 × 16³], [Join previous voxel logits and sampled image features.], [0],
  [Conv3D + GELU], [12 × 16³ → W × 16³], [3³ kernel and padding 1. W is the block width on page 4.], [325W],
  [Conv3D + skip], [W × 16³ → 4 × 16³], [3³ kernel and padding 1. Add the four residual channels to the previous logits.], [108W + 4],
  [Background suppression], [1 × 16³ → 1 × 16³], [Subtract a learned gain times one minus the projected mask probability from the opacity logit.], [1],
  [Foreground boost], [1 × 16³ → 1 × 16³], [Add a learned gain times the positive foreground probability above 0.5, scaled by a depth-centered Gaussian.], [1],
  [Output conversion], [4 × 16³ → 16 × 16 × 16 × 4], [Sigmoid the fourth logit. Fill RGB with 0.75 and return channels last.], [0],
)
The first three logit channels remain internal features through the stack. The fourth logit determines opacity per voxel spacing. The renderer converts opacity to density for integration along each ray.

#pagebreak()
#title("PER-BLOCK SIZES", "Refinement block inventory")
Read each table top to bottom. Patch blocks P1–P3 run first, followed by pixel blocks I1–I30. Every block maps 4 × 16³ logits to 4 × 16³ logits. Its two residual convolutions map 12 → W → 4 channels at 16³ throughout. K gives the width of its patch projection.
#let entry(id, w, k, feature, n) = (id, str(w), str(k), feature, fmt(n))
#let patch-entries = range(3).map(i => entry("P" + str(i + 1), patch-widths.at(i), 8, "—",
  block-params(patch-widths.at(i), 8)))
#let pixel-entries = range(30).map(i => {
  let k = if i < 7 { 4 } else { 3 }
  entry("I" + str(i + 1), pixel-widths.at(i), k, if i < 7 { "—" } else if i < 12 { "M + S" } else { "M + S + F" },
    block-params(pixel-widths.at(i), k, mask: i >= 7, boost: i >= 12))
})
#let inventory(rows) = table(
  columns: (.65fr, .6fr, .44fr, 1fr, 1.05fr), align: (left, right, right, center, right),
  inset: (x: 4pt, y: 4pt), stroke: .45pt + rule,
  table.header([*Block*], [*W*], [*K*], [*Mask*], [*Params*]), ..rows.flatten()
)
#grid(columns: (1fr, 1fr), column-gutter: .17in,
  inventory(patch-entries + pixel-entries.slice(0, 14)), inventory(pixel-entries.slice(14)))
#v(8pt)
*M* is the foreground mask head, *S* is the background suppression gain, and *F* is the foreground boost gain. Indices here start at 1. Checkpoint module-list indices start at 0.
#v(6pt)
#text(8pt, fill: soft)[Parameter totals include biases, position embeddings, and mask gains. Camera projection grids and depth weights are computed buffers.]
