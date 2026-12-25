// Build with python -m precision.build_guide OUTPUT_DIR for figures and source listings.
#set document(title: "Projected cells | A practical guide to 3D reconstruction", author: "3D latents research project")
#let ink = rgb("#122e40")
#let teal = rgb("#006e66")
#let fog = rgb("#edf5f4")
#let muted = rgb("#4a6571")
#let pics = /* DATA */ ()
#set page(paper:"a4", margin:(x:20mm,top:21mm,bottom:21mm),
  header: context if counter(page).get().first()>1 {
    text(size:8pt,fill:teal,weight:"bold")[3D LATENTS   /   IMPLEMENTATION GUIDE #h(1fr) PROJECTED CELLS    63³]
    v(2pt)
    line(length:100%,stroke:0.5pt + rgb("#aec6c5"))
  },
  footer: context text(size:8pt,fill:muted)[RESEARCH EDITION   /   25 DEC 2026 #h(1fr) #counter(page).display("1 / 1",both:true)])
#set text(font:"Liberation Sans",size:10.8pt,fill:ink,lang:"en")
#set par(leading:0.57em,spacing:0.87em)
#show heading.where(level:1): set text(size:24pt,tracking:-0.45pt)
#show heading.where(level:2): set text(size:14pt,fill:teal)
#show raw: set text(font:"DejaVu Sans Mono",size:8.7pt)
#show raw.where(block:true): it => block(width:100%,fill:rgb("#f1f5f7"),radius:4pt,inset:10pt,breakable:true)[
  #set par(leading:0.43em)
  #it
]
#let tag(body) = text(size:9pt,weight:"bold",fill:teal,tracking:1pt,body)
#let note(body) = block(width:100%,fill:fog,inset:12pt,stroke:(left:2pt+teal),body)
#let small(body) = text(fill:muted,size:9pt,body)
#let chapter(num,title) = {
  pagebreak()
  tag(num)
  heading(level:1,title)
}
#let tab(cols,..cells) = {
  set text(size:9.6pt)
  table(columns:cols,stroke:none,inset:7pt,
    fill:(x,y)=>if y==0 { ink } else if calc.odd(y) { fog } else {rgb("#f7f9fa")},
    ..cells.pos().enumerate().map(((i,c))=>if i < cols.len() {text(fill:white,weight:"bold",c)} else {c}))
}
#let pic(i,j) = if pics.len()>0 {image(pics.at(i).at(j),width:100%,alt:"Model comparison from the selected benchmark")} else {rect(width:100%,height:22mm,fill:fog)}
#let compare(i,angle:0) = {
  let start = 3 + 3 * angle
  grid(columns:(1fr,1fr,1fr,1fr),gutter:5pt,
    ..("Target","Stage 19","Projected · 1 input","Projected · 3 inputs").map(x=>small(strong(x))),
    pic(i,start),pic(i,start+10),pic(i,start+2),pic(i,start+11))
  small[The Stage 19 column uses three inputs. All images on this row share one test camera.]
}
#let listing(title,path) = {
  if path != "precision/harmonics.py" and path != "precision/benchmark.py" and path != "novel_view_quantize.py" {pagebreak()} else {v(10pt)}
  tag("SOURCE  /  " + path)
  heading(level:1,title)
}
#v(8mm)
#tag[3D LATENTS   /   IMPLEMENTATION GUIDE]
#v(7mm)
#text(size:42pt,weight:"bold",tracking:-1pt)[Projected cells]
#v(2mm)
#text(size:19pt,fill:teal)[Reconstructing thin surfaces and local color from posed images]
#v(9mm)
#compare(0)
#v(6mm)
A jet’s wing can disappear even when its outline looks plausible. A broad layer of faint opacity can cover the right pixels while leaving very few voxels above the occupancy threshold. This guide follows that failure from the input cameras to the 3D loss.
#v(3mm)
#note[*The main result* \ With three posed reference images, mean voxel overlap reached *44.5%* across 48 scenes. A separate check on 24 thin objects recovered *89.9%* of their panel voxels. With one image, fine texture remains uncertain.]
#v(5mm)
#grid(columns:(1fr,1fr),gutter:16pt,
  [#tag[INPUT] \ One or more 64 × 64 RGB views with known yaw and pitch, or a complete voxel field.],
  [#tag[OUTPUT] \ A 64³ RGBA field, sparse local codes and rendered views at new angles.])
#v(1fr)
#small[Model snapshot of 24 December 2026   •   PyTorch implementation   •   Typst edition]

#chapter("01   /   READING MAP", "What you need to build")
Start with a renderer and an asymmetric object. Verify that front, side and overhead images line up before training. Next, construct a coarse field and a local codec. Add the projected feature network last so that each new correction has a measurable baseline.

#tab((1.1fr,2.1fr,1.7fr),
[Section],[Build or verify],[Success criterion],
[02–03],[Camera, tensor layouts and ray integration],[A single colored voxel reprojects correctly],
[04–05],[Shared latent, generated orbit and mask],[One image produces a coarse 64³ field],
[06–08],[Eight-corner codec, image planes and 3D correction],[A local edit reaches nearby vertices],
[09–10],[Training curriculum and loss],[A thin slab survives thresholding],
[11–12],[Frame averaging and storage],[Saved codes reproduce a field],
[13–15],[Evaluation, controls and viewer],[Inputs can be compared at identical poses],
[16–17],[Research workflow and source release],[Another run has a recipe and a baseline])
== Two ways to use this guide
*With the research checkout* you can run the viewer and replay commands in sections 12 and 15. The last stage trains against frozen parent, mask and cell networks. Exact output requires compatible local weights and the original training data.

*For a fresh implementation* use the appendix as a reference for the network definitions, sampling operations and loss. Train a new coarse model on your own paired data before fitting the local stages. The reported scores describe one warm-started model. They are not predictions for a new dataset.

#note[*Terminology* \ A view is an RGB observation with a camera. A cell is the space between adjacent grid vertices. A field stores color and opacity at vertices. A latent is a learned representation used to reconstruct one object. Weights are parameters reused across objects.]

#chapter("02   /   DATA CONTRACT", "Keep the axes explicit")
#tab((1.2fr,1.65fr,1.6fr),
[Tensor],[Shape],[Convention],
[Source RGB],[B × N × 64 × 64 × 3],[Bottom row first, 0–1],
[Camera bank],[N × 2],[Yaw, pitch in degrees],
[Shared latent],[B × 26,624],[Global followed by spatial],
[RGBA field],[B × 64 × 64 × 64 × 4],[X, Y, Z, channels],
[Cell code],[B × 8 × 63 × 63 × 63],[Channels first],
[Feature planes],[B × N × 8 × 64 × 64],[One plane per input],
[Lifted features],[B × 16 × 64 × 64 × 64],[At field vertices])
The code assumes the same camera set across a batch. Use a batch of one for arbitrary uploads. Letterbox to a square with the training background, composite transparency on that color and flip the vertical axis exactly once. Store the original yaw and pitch alongside the pixels.

```python
from PIL import Image, ImageOps
import numpy as np
import torch

def prepare(path):
    im = Image.open(path).convert("RGBA")
    im = ImageOps.contain(im, (64, 64), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (64, 64), (17, 19, 26))
    xy = ((64 - im.width) // 2, (64 - im.height) // 2)
    canvas.paste(im, xy, im.getchannel("A"))
    rgb = torch.from_numpy(np.array(canvas)).flip(0).float() / 255
    bg = rgb.new_tensor([.068, .073, .101])
    is_bg = (rgb == (bg * 255).round() / 255).all(-1, keepdim=True)
    return torch.where(is_bg, bg, rgb)
```
#small[This is a minimal loader. Browser canvas resampling may differ by a few RGB levels. Use lossless inputs for numerical comparisons.]
== Reference cameras
Use (139°, 35.26438968°) for the original image. The three-image benchmark adds (0°, 0°) and (90°, 0°). These two images come from the reference field. A generated orbit contains correlated predictions from the same original observation.

#chapter("03   /   GEOMETRY", "A renderer you can differentiate")
Model a cube spanning −1 to 1 on each axis. An orthographic camera sees a square with half-width 1.08. At yaw and pitch zero it faces negative Z. Channel order and axis order are separate concerns. A PyTorch 5D sampling grid addresses width first, so supply world coordinates in Z, Y, X order for a field stored in X, Y, Z order.
```python
# a and p are yaw and pitch in radians
from math import sin, cos
right = (cos(a), 0, -sin(a))
up = (-sin(a)*sin(p), cos(p), -cos(a)*sin(p))
forward = (-sin(a)*cos(p), -sin(p), -cos(a)*cos(p))
# For each pixel center, cast from u*right + v*up - 3*forward.
# Intersect the cube and divide the segment into equal intervals.
```
== Integrate color mass
Interpolate opacity and RGB times opacity together. Divide the interpolated color mass by the sampled opacity before compositing. Otherwise empty neighbors can darken a thin surface. Take 48 midpoint samples in the evaluation renderer. The interactive WebGL display uses 64.
```python
def integrate(rgb_mass, a, step, background):
    # Shapes [..., S, 3], [..., S], [..., 1], [3].
    density = -torch.log1p(-a.clamp(0, 1 - 1e-6)) / (2 / 63)
    alpha = -torch.expm1(-density * step)
    one = torch.ones_like(alpha[..., :1])
    trans = torch.cat([one, 1 - alpha + 1e-10], -1).cumprod(-1)
    w = alpha * trans[..., :-1]
    rgb = rgb_mass / a[..., None].clamp_min(1e-6)
    color = (w[..., None] * rgb).sum(-2)
    return color + trans[..., -1:] * background, w
```
Expected depth is the weighted mean of the normalized sample positions. Divide by the sum of ray weights with a floor of 0.000001. Store that sum as the silhouette. A fully empty ray must return the background with zero opacity.
#note[*Sampling rule* \ Use `align_corners=True` on the 3D vertex grid. Use `False` on 2D pixel planes. Mixing these conventions can shift an edge by half a pixel.]

#chapter("04   /   GLOBAL MODEL", "Build the Stage 19 field")
Each source passes through four stride-two convolutions with 4 × 4 kernels, padding one, and 32, 64, 128 and 256 channels. Flatten the final 4 × 4 map and project it to 2,048 values. Condition features on sine and cosine of yaw and pitch at frequencies one and two. This keeps the encoding continuous at the yaw wrap.
== Pool across cameras
The source encoder also forms a 16-channel 16³ world grid for each view. A learned score gives each camera a global weight. A second spatial confidence branch combines weighted evidence and a channel-wise maximum. A residual convolution adds that result to the global weighted mean.
```python
# g: [B,N,2048], world: [B,N,16,16,16,16], pose: [B,N,8]
score = weight_layer(torch.cat([g, pose], -1)).squeeze(-1)
w = score.float().softmax(1)
global_code = (g * w[..., None]).sum(1)
coarse = (world * w[..., None, None, None, None]).sum(1)
# Apply the spatial confidence residual before compression.
packed = compress(coarse + spatial_residual).flatten(1)
latent = torch.cat([global_code, packed], dim=1).half().float()
assert latent.shape[1] == 2048 + 48 * 8**3
```
A stride-two 2³ convolution packs 16 channels into 48 on the 8³ grid. The configuration calls this six latent channels per subposition times eight positions. Unpack with a transposed convolution. The voxel encoder reaches the same interface through a separate 3D stem.
== Generate six internal views
Seed a 32-channel 16³ volume from the global code. Combine it with the expanded spatial grid. Generate six evenly spaced yaw offsets at the original pitch. Project generated image features and their latent maps back into the volume. Two gates multiply these contributions by twice a sigmoid, initially one. Upsample twice, add the learned 4³ subvoxel patch residual and apply a sigmoid to get the coarse field.
#small[The appendix gives the full generator, voxel encoder, projection modules, patch permutation and gated decoder. The shared code alone can regenerate the coarse field.]

#chapter("05   /   VISIBILITY", "Separate silhouettes from depth")
A silhouette answers whether a ray hits the object. Depth answers where the hit occurs. For one image, the shared mask decoder consumes the parent latent and produces a camera-specific silhouette. For multiple images the coarse field provides initial opacity. The selected route estimates depth by ray integration. It has no separate depth checkpoint at inference.
== Refine the source mask
Feed RGB, RGB minus its 5 × 5 local mean and the prior mask into a seven-channel 2D network. Two 3 × 3 layers of width 16 with SiLU feed a 1 × 1 scalar predictor. Initialize the last layer to zero. Add its output to clamped mask logits and apply a sigmoid. In the native projection, mix 65% refined mask with 35% ray opacity.
== Lift observed color
For a vertex, dot its position with the right and up vectors and divide by 1.08. Sample the pixel features, expected depth and opacity at that location. The projected depth along the forward vector is normalized by twice the half-diagonal of the cube and shifted by one half.
```python
# Input tensors have a separate view dimension at axis 1.
delta = normalized_vertex_depth - expected_depth
confidence = opacity * mixed_mask
visible = confidence * torch.exp(-delta.square() / .0012)
weight = visible / visible.sum(1, keepdim=True).clamp_min(1e-5)
color = (sampled_rgb * weight).sum(1)
high = (sampled_highpass * weight).sum(1)
free = (confidence * torch.sigmoid(-50*delta - 1.8)).amax(1)
features = torch.cat([color, high, free, visible.amax(1),
                      mixed_mask.mean(1), mixed_mask.amin(1)], 1)
```
These ten channels describe observed pixels at each vertex. A learned pixel prior uses them to refine local color. Keep coarse opacity in the image-side corner observations to avoid moving the surface before the cell decoder sees it.
#note[*Why another projection later?* \ A missing wing can receive almost no weight here. The later network also takes features pooled over all rays, which can bring evidence into a region the coarse field missed.]

#chapter("06   /   SPATIAL LATENTS", "Encode the gaps between vertices")
A line of 64 vertices defines 63 intervals. Their Cartesian product contains 250,047 cells, each bounded by eight vertices. Give each active cell eight learned values. This is a dense tensor while learning and a sparse list in the archive.
```python
def corners(field):
    # RGBA samples, then corner offsets, then cell position.
    v = field.movedim(-1, 1)
    v = v.unfold(2, 2, 1).unfold(3, 2, 1).unfold(4, 2, 1)
    return v.permute(0,1,5,6,7,2,3,4).reshape(-1,32,63,63,63)
```
== Encode a difference
Use the actual field for voxel inputs. For images use color from the pixel prior and opacity from Stage 19. Subtract coarse logits from the observed logits, clipping the difference to ±8. Average color differences with opacity weights across corners. Average the opacity difference normally. Pad these four initial values with four zeros.

The learned residual receives 32 corner channels, 20 pooled pixel channels and 16 context channels. The second ten pixel channels are zeros in the selected path. Global context is a linear projection to eight values. Spatial context is a 1³ projection of the 48-channel grid to eight channels followed by trilinear resizing. Use a 1³ layer to width 24, a grouped 3³ layer with six groups, and a 1³ output. Limit the residual with `8*tanh(x/8)`.
== Restrict support and share corners
Keep cells whose neighborhood has maximum observed or base opacity above 0.035. Apply max pooling with kernel two, stride one, then kernel three with padding one. Round the code to FP16 using a straight-through gradient. The decoder predicts 32 residuals per cell from its code, context and four pooled parent logits.
```python
for x, y, z in itertools.product((0, 1), repeat=3):
    pad = (z, 1-z, y, 1-y, x, 1-x)
    value = (code[:, :4] + residual[:, :, x, y, z]) * active
    total += F.pad(value, pad)
    count += F.pad(active.float(), pad)
field = (parent_logits + total / count.clamp_min(1)).sigmoid()
```
#small[Initialize total and count as zero tensors on the vertex grid. Average only active contributions. Dividing by eight at a boundary would attenuate the correction.]

#chapter("07   /   IMAGE EVIDENCE", "Preserve detail before projection")
Re-render the decoded cell field from each source camera. A learned 2D encoder sees the source image together with the difference between that image and the current field. This is the point at which a missing stripe or a gap in a wing can enter the correction network at full input resolution.
#tab((1.3fr,0.6fr,2.3fr),
[Signal],[Width],[Purpose],
[RGB],[3],[Observed color],
[RGB − rendered RGB],[3],[Appearance errors],
[RGB − local mean],[3],[Contrast over a 5 × 5 patch],
[Rendered alpha],[1],[Existing surface support],
[Distance to background],[1],[Largest absolute channel difference],
[Clipped contrast],[1],[Eight times contrast capped first at 0.12])
Two 3 × 3 convolutions of width 32 with SiLU feed a 1 × 1 layer with eight outputs. Each camera gets its own 8 × 64 × 64 plane. Round the planes to FP16 during training and inference. Save them with the latent when replay must work without access to the original images.
== Make a 16-channel volume
Project the vertices into each camera as in section 05. Sample the eight features and two depth-map channels together. Use the cell field to estimate depth here. Keep a visibility-weighted branch and two branches independent of this visibility estimate.
```python
# f: [B,N,8,64,64,64] after sampling the planes
w = alpha * torch.exp(-(z - depth).square() / .0012)
visible = (w * f).sum(1) / w.sum(1).clamp_min(.1)
mean = f[:, :, :4].mean(1)
minimum = f[:, :, :4].amin(1)
projected = torch.cat([visible, mean, minimum], 1)
```
#note[*Failure to test* \ Erase a small region from the coarse field and hold the source images fixed. The weighted branch can vanish. Check that the mean and minimum branches still carry source evidence through that region. Their presence does not guarantee recovery.]

#chapter("08   /   FIELD REFINEMENT", "Connect local and global scales")
Map the cell code back to the vertex grid by padding one cell on each face and taking a stride-one average over 2³ neighbors. Repeat for the difference between the code and its 3³ moving average. This operation uses zero padding. The earlier corner decoder used a count of active cells.
#tab((1fr,1.2fr,2.5fr),
[Scale],[Channels],[Computation],
[64³ input],[40],[8 code + 8 high-pass + 4 coarse + 4 cell field + 16 projected],
[64³ entry],[40 → 16],[1³ convolution],
[32³],[16 → 24 → 24],[Average pool, two 3³ blocks],
[16³],[24 → 32 → 32 → 24],[Average pool, three 3³ blocks],
[32³ merge],[48 → 16],[Trilinear upsample, concatenate skip, 3³ block],
[64³ merge],[32 → 16 → 4],[Upsample, concatenate skip, 3³ block, 1³ output])
A block is convolution, group normalization with four groups and SiLU. Interpolation uses `align_corners=False`. Zero-initialize the last layer. The learned 2D and 3D correction together add 143,860 parameters.
== Anchor opacity in logit space
The cell field can already have dropped part of a surface. Average its alpha with the independent coarse estimate first. Predict a bounded change in log odds so the network can restore a weak surface without arbitrarily large logits.
```python
# raw is channels-last here. Both input fields have straight RGB.
anchor = .5 * (cell[..., 3:] + base[..., 3:])
delta = 6 * torch.tanh(raw[..., 3:] / 6)
a = (torch.logit(anchor.clamp(1e-5, 1-1e-5)) + delta).sigmoid()
rgb = (cell[..., :3] + .5 * raw[..., :3].tanh()).clamp(0, 1)
result = torch.cat((rgb, a), dim=-1)
```
#note[*Initialization check* \ With zero output weights, RGB equals the cell field. Opacity equals the clamped average of both inputs. Test these two statements separately before starting the optimizer.]

#chapter("09   /   TRAINING", "Train in dependency order")
== 1. Construct paired data
Start from objects with known 64³ RGBA fields. Normalize each object once into the same cube for all cameras. Save an object identifier, a canonical RGB image and posed views with alpha. Split by object before making pattern variants. Generate supervision by rendering the same target. Independent real photographs without a reference field can support qualitative inspection only.
== 2. Establish the shared model
Train the image and voxel encoders against the same field and rendered views. Include supervision for the generated views and match the observed source-camera rendering. For a new project, overfit a small asymmetric set first and add the camera-conditioned branch only after the coordinate test passes.

The retained Stage 19 run continued from Stage 18 for 10,000 steps with batches of three. The main learning rate was 0.00012, the source rate 0.0000144 and the view decoder rate 0.000018. It sampled one, three or six sources, varying the primary pose on 70% of image steps. Use `stage-19-recipe.json` and `compact_latent_train.py` for the original continuation.
== 3. Learn geometry and the cell codec
Train the mask branch with binary cross entropy, soft Dice and errors on the contour and its adjacent gradients. Retain the shared mask decoder. Fit the pixel prior and then the corner codec. The local training sequence went through cells, patterns, bounded corrections, mask refinement and a dedicated image encoder. The voxel path provides a teacher that sees real corners.
```python
# During the image-only phase, freeze the teacher and cell decoder.
with torch.no_grad():
    teacher = codec.encode_cells(base, features, latent, target)
student = codec.encode_cells(base, features, latent)
active = (teacher.abs().amax(1, True) > 0) | (
    student.detach().abs().amax(1, True) > 0)
diff = F.smooth_l1_loss(student[:, :4], teacher[:, :4],
                        reduction="none")
distill = .25 * (diff * active).sum() / (4 * active.sum().clamp_min(1))
```
The image-only phase uses target corners only for supervision. The retained image encoder ran for 10,107 steps. Freeze all three upstream checkpoints before training the projection network. Never feed target geometry through the image path during evaluation.

#chapter("10   /   OBJECTIVE", "Teach the model to keep a wing")
A thin voxel is occupied at 0.5, has at least 15 occupied sites in a centered 5 × 5 plane and at most two in the perpendicular five-site line. Take the union over three axes. This heuristic favors axis-aligned surfaces. The independent benchmark labels each panel directly.
```python
p, t = result[..., 3], truth[..., 3]
soft = torch.sigmoid(16 * (p - .5))
target = (t >= .5).float()
hit = (soft * target).sum()
dice_error = 1 - 2 * hit / (soft.sum() + target.sum()).clamp_min(1)
miss = 1 - hit / target.sum().clamp_min(1)
flat = thin_mask(truth).float()
miss += .45 * ((1 - soft) * flat).sum() / flat.sum().clamp_min(1)
```
#tab((1.25fr,2.7fr),
[Coefficient],[Loss term],
[1.20 / 0.28],[Soft overlap error and the coverage loss above],
[0.17 / 0.25],[Absolute opacity difference and loss of anchored occupancy],
[0.40],[Occupied-voxel RGB error],
[0.50 / 1.30],[Rendered alpha error on edges and silhouette Dice error],
[0.70 / 0.50 / 2.00],[Foreground RGB, local chroma and gradients, interior high-pass error])
== Optimize the projected decoder
Use seed 20261224 and AdamW with a batch of one for 18,000 steps. Alternate single and three-source batches. On step residues 0 and 1 modulo 5, paint a procedural pattern and render fresh source images. Alternate checker and stripe choices using `step % 4 < 2`. Sample the loss camera at yaw `137*step % 360` and pitch `23*step % 121 - 60`.

Cosine-decay the learning rate from 0.00045 to 0.00004. Clip gradient norm to one, reject nonfinite values and use BF16 autocast for the 3D network. The code appendix includes the full objective and optimizer loop. Check the recorded step count because a time limit can stop the run early.

#chapter("11   /   INFERENCE", "Average eight coordinate frames")
A model trained on a finite set of poses can favor particular orientations. Evaluate four quarter turns and the four mirrored equivalents with identical weights. In the mirrored branch flip the image horizontally and negate yaw before adding the quarter turn. Pitch is unchanged.
```python
@torch.inference_mode()
def consensus(images, cams, predict):
    aligned = []
    for mirror in [False, True]:
        rgb = images.flip(3) if mirror else images
        for k in range(4):
            poses = [(((-y if mirror else y)+90*k) % 360, p)
                     for y, p in cams]
            field = predict(rgb, poses)
            field = torch.rot90(field, k, (1, 3))
            aligned.append(field.flip(1) if mirror else field)
    stack = torch.stack(aligned)
    a = stack[..., 3:]
    rgb = (stack[..., :3] * a).sum(0) / a.sum(0).clamp_min(1e-6)
    mean = a.mean(0)
    if len(cams) == 1:
        full = torch.cat([rgb, mean], -1)
        return aligned[0].lerp(full, .5)
    a = mean + .4 * mean * (1 - mean)
    return torch.cat([rgb, a.clamp(0, 1)], -1)
```
Here `predict` is one call through the shared model, the cell codec and the projected decoder. No reference geometry enters any pass. For a single photograph, half of the final result comes from the untransformed prediction. With multiple images, the extra term increases intermediate opacity most around 0.5.
== What this costs
Eight passes reuse the same parameters but multiply the work. A wider soft surface can improve recall at the cost of false positives, so always pair panel recovery with voxel precision. In the independent check both improved. On a single jet, whole-object overlap actually fell.
#note[*A useful invariant* \ Render an asymmetric field under a transformed camera and compare against the appropriately reflected source. Undo the field transform and assert exact array equality. The appendix includes a test for both properties.]

#chapter("12   /   STORAGE", "Replay without the source images")
The shared object latent contains 26,624 values or 53,248 bytes at FP16. An uncompressed eight-channel cell array would cost 4,000,752 bytes per pass. Sparse storage keeps one INT32 index and eight FP16 values for each nonzero cell. Every feature plane costs 65,536 bytes per input and pass before compression.
== Save each aligned pass separately
The archive stores global codes, indices, local vectors and projected image planes for each frame. It also records the cameras, precision, version and weight hashes. INT8 mode applies symmetric quantization per local channel. Decode the rounded codes before calculating image planes so that replay starts from the same state.
```python
scale = np.maximum(np.abs(values.astype("float32")).max(
    axis=0, initial=0) / 127, 1e-6)
q = np.clip(np.rint(values / scale), -127, 127).astype("int8")
restored = q.astype("float32") * scale
```
#tab((1.3fr,1fr,1fr),
[Mean archive],[One input],[Three inputs],
[FP16 local cells],[6.14 MB],[5.35 MB],
[INT8 local cells],[3.59 MB],[3.49 MB])
The size depends on active support. More sources can narrow that support enough to offset the extra feature planes. Across the 96 image input sets, the maximum absolute overlap change from local quantization was about 0.069 percentage points.
== Run an encode and a separate replay
From `radiance-fields-experiments` with the repository environment activated and compatible files present, run the following commands. Replace the source with a real image path. Change the output directories for each new object.
```bash
D=data/experiment/compact-latent/geometry/detail
flags=(--cells "$D/cells-image.pt" --projected "$D/precision/projected.pt")
python -m precision.infer "${flags[@]}" --image object.png \
  --camera 139 35.26438968 --bits 16 --output encoded
python -m precision.infer "${flags[@]}" --archive encoded/ensemble.npz \
  --output replay
```
#small[Compare the RGBA arrays in field.npz and all twelve renders. Repeat image and camera flags in the same order for multiple inputs. The browser’s shared-code download is only one component of this archive.]

#chapter("13   /   EVALUATION", "Measure what survives")
Use the same 48 scenes for each route. Count each scene once after averaging over eight test cameras. The set includes 24 held-out compositions, eight fresh shapes and striped and checked variants of those eight. Treat those variants as related examples.
#tab((1.1fr,1.1fr,1fr,1.15fr),
[Input],[Voxel IoU ↑],[RGB error ↓],[Detail error ↓],
[One image],[25.2 → 26.9%],[.1627 → .1261],[.05037 → .05021],
[Three images],[32.9 → 44.5%],[.1410 → .0813],[.04954 → .04215],
[Complete grid],[63.6 → 99.0%],[See report],[See report])
#small[All pairs show Stage 19 → projected system. The complete-grid route uses the cell codec directly. It measures compression of known geometry.]
== Define the measurements
Threshold alpha at 0.5 and divide the intersection of occupied sets by their union. In rendered images, compute absolute RGB error weighted by target alpha. Subtract a 5 × 5 local mean from the RGB residual for the detail score. Weight this error by the target silhouette eroded with a 3 × 3 minimum. This reduces the contribution of silhouette boundaries.
```python
test = [(180,0),(270,0),(45,35),(225,-25),
        (20,72),(120,-60),(315,16),(210,37)]
a, b = pred[..., 3] >= .5, target[..., 3] >= .5
iou = (a & b).sum() / (a | b).sum().clamp_min(1)
precision = (a & b).sum() / a.sum().clamp_min(1)
panel_recall = (a & panel).sum() / panel.sum().clamp_min(1)
```
== The jet as a diagnostic
#compare(0,angle:1)
From three images, retained thin voxels rose from 1,219 to 1,418 out of 1,693. From one, the count rose from 973 to 982 while whole-object IoU fell from 36.5% to 34.5%. Keep both measurements visible.

#chapter("14   /   CONTROLS", "Isolate the source of the gain")
== Independent thin objects
After selection, generate eight gliders, eight desks and eight screens with known panel masks. Use the first pose (121°, 28°) and add (7°, −8°) and (76°, 5°) for three views. These examples test a narrow synthetic distribution. A photograph gallery cannot establish real-world voxel accuracy.
#tab((1.1fr,1.35fr,1.3fr,1.2fr),
[Three views],[Panel recall],[Voxel precision],[Voxel IoU],
[Stage 19],[53.3%],[31.4%],[23.7%],
[Projected],[89.9%],[48.2%],[45.8%])
Every object improved in panel recall and detail error. For a 95% interval, resample objects with replacement within each family and average the paired improvements. The interval for the recall gain was 30.3 to 43.2 percentage points. With one image, recall rose from 44.0% to 61.1% while texture error rose slightly from .0849 to .0853.
== Try the alternatives under matched conditions
*Directional features.* Append 16 channels made from two image signals and eight nonconstant degree-one and degree-two spherical harmonics. Compare with zero channels under identical initialization and an 11,000-step budget. Mean IoU moved by under 0.01 percentage points. The extra branch did not earn its cost.

*More input views.* Twelve generated extras lowered single-source IoU from 26.9% to 22.5%. Twelve independent reference extras reached 47.4%. The two layouts and the six-view ring change both count and angles. Keep these inputs distinct from the six internal views of the parent.

*Pose errors.* Perturb yaw by 5° and pitch by 3°. Three-source IoU dropped from 44.5% to 38.2%, versus 32.0% for Stage 19 with those errors. Gaussian pixel noise at five levels out of 255 gave 41.5% with correct poses.
#note[*Decision* \ Use the projected network with three well-aligned source images when possible. Keep the single-photo comparison available and test thin structures separately. The earlier six-view generator stays frozen.]

#chapter("15   /   INTERACTIVE TEST", "Compare the same camera")
Launch the local viewer from the experiment directory. It binds to the loopback address. The browser resizes source images, sends RGB and poses to the local process and receives both fields and two twelve-view atlases. The service keeps the four inference checkpoints on the host. The optional 2D refinement head used by the report is separate.
```bash
cd radiance-fields-experiments
../.venv/bin/python -m precision.viewer
# Open http://127.0.0.1:8765/model-viewer/
# Use --device cpu for a slower machine without CUDA.
```
+ Select the jet with three sources and press *Reconstruct voxels*. Switch between Projected and Stage 19 without touching the camera. Rotate to a shallow angle and inspect the wings.
+ Select the same object with one source. Reconstruct again and compare the missing surfaces. The example dropdown also includes fresh and patterned shapes.
+ Upload your own images together. Use a common center, scale and background. Supply yaw and pitch for each file. The three-image preset assumes original, front, side in that order. Perspective and unknown camera poses can reduce accuracy.
== Two texture probes
#compare(3,angle:2)
#v(3mm)
#compare(4,angle:2)
#small[Striped and checked variants of the same staircase, seen at 315° yaw and 16° pitch. The viewer uses quantized source images, so results can differ slightly from evaluation on original floating-point renders.]

#chapter("16   /   META WORK", "Make the experiment auditable")
The research workflow in `PROCESS.md` keeps three things distinct. A parent establishes the comparison. A candidate changes one aspect of that parent. A selected model is the result a reader can inspect. Testing a candidate on a local viewer leaves the public release untouched.
== Before training
Record the parent and dataset hashes, the hypothesis, the view layout, the allocated steps and time limit, the metrics and the failure to inspect. Keep compatible parameters when widening a network. Use a matched control when the additional channels might themselves change model capacity.
== During training
Retain a recoverable checkpoint locally and log the step and elapsed time. Keep the short update focused on the selected model and the active experiment. Refresh the main report with comparable pictures, architecture and scores. A status file alone does not establish that a planned step count was reached.
```bash
# From the experiment directory, with the environment activated.
python -m unittest precision.test_precision
# Use a distinct name to preserve the selected checkpoint.
deadline=$(($(date +%s) + 14400))
python -m precision.projected --name trial --steps 18000 \
  --deadline "$deadline"
python -m precision.evaluate trial-result trial projected
```
== After evaluation
Review aggregate wins and individual regressions. Generate the same camera panels for the candidate and reference. Keep an independent object family for confirmation. For a failed hypothesis, record the outcome and keep the prior selection. For an accepted change, retain the recipe, scores, provenance and required runtime assets. Apply the historical cleanup rules only to their stated scope.
#note[*Release boundary* \ The current viewer uses a local Python inference service. The historical export command in the process document targets the browser model. Running that command alone does not implement this projected decoder in JavaScript. No checkpoint is included with this guide.]

#chapter("17   /   META WORK", "The project process")
#small[Verbatim project instructions from PROCESS.md, with line wrapping for print. The specific commands and asset names belong to this repository.]
/* PROCESS */
== Which files establish reproducibility?
The configuration lives in `data/experiment/compact-latent/geometry/precision-recipe.json`. It records the parent and auxiliary hashes, training commands, controls, poses, report regeneration and the CLI for latent replay. Retain the matching local corpus and weights separately. A hash verifies an available file and cannot reconstruct an absent one.

#chapter("APPENDIX   /   IMPLEMENTATION", "How to read the code")
The following listings come from the project files named above each section, with formatting adjusted for print. They provide definitions to port into modules. They omit application imports, dataset paths, generated files, and historical training infrastructure. Use the network classes with these settings.
```python
import torch, math, itertools, copy, json, time
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
from torch import nn
import torch.nn.functional as F

GLOBAL_SIZE, CELL_SIDE, CHANNELS, SEED = 2048, 63, 10, 20261224
CHROMA_WEIGHT, GRADIENT_WEIGHT = 1., .5
BACKGROUND, ISO = (.068, .073, .101), (139, 35.26438968)
TRANSFORMS = tuple((k,m) for m in (False,True) for k in range(4))
pipeline = SimpleNamespace(ISO=ISO, BACKGROUND=BACKGROUND,
                           render_field=render_field)
models = SimpleNamespace(color=SimpleNamespace(
    weighted_error=weighted_error, color_detail=color_detail))
generator = ViewGenerator(pose_film=True, geometric=True,
    composite=True, source_pose=True, pixel_lift=True)
parent = CompactLatent(generator, spatial_detail=True,
    source_detail=True, view_latent_detail=True, latent_channels=6,
    latent_patch=2, view_count=6, view_layout="orbit", gated_views=True)
mask = GeometryLatent(parent, "mask", shared_only=True)
mask.lift_counts = [1]
net = CellLatentDetail(channels=8, novel_evidence=True,
    bounded_codes=True, source_mask_detail=True, separate_image_encoder=True)
decoder = ProjectedSurface()
```
This constructs modules with fresh parameters. Train or load each one before evaluation. Set frozen models to evaluation mode and disable their gradients. The code refers to the rendering module as `pipeline` and to the two color helpers via `models.color`. The training data adapter must return source images, camera lists and target fields in the layouts on page 3.
== Suggested tests before a long run
+ Render an empty grid, a saturated point and an asymmetric two-color slab. Check empty pixels, handedness and silhouette coverage.
+ Round-trip a sparse code with empty and nonempty cells. Test duplicate indices, bounds, finite values and weight fingerprints.
+ Permute feature planes and cameras together and compare the lifted features. The full system still uses the first camera to anchor its orbit.
+ Fit a tiny known dataset. Measure gradients in the projection encoder and verify that frozen teacher parameters stay unchanged.
#set text(size:9pt)
#show raw: set text(size:8.3pt)
#show raw.where(block:true): set par(leading:0.4em)
/* LISTINGS */
== Reference check with trained weights
The first glider is a useful end-to-end check. With three inputs and the selected local checkpoints, the CPU implementation from these listings yielded *0.563692 voxel IoU*. This matched the stored evaluation for that object. Treat the value as a diagnostic for the stated weights only.

Load the state dictionaries using strict matching. The paths below are relative to `data/experiment/compact-latent`. The versioned recipe records SHA-256 digests for the parent, mask, cells and projection network.
```python
def verify_glider(root):
    import pathlib
    modules = [
        (parent, "stage-19-inference.pt"),
        (mask, "geometry/mask-shared-decoder.pt"),
        (net, "geometry/detail/cells-image.pt"),
        (decoder, "geometry/detail/precision/projected.pt"),
    ]
    for module, rel in modules:
        state = torch.load(pathlib.Path(root) / rel,
                           weights_only=True, map_location="cpu")
        module.load_state_dict(state["state"])
        module.eval().requires_grad_(False)
    item = next(row for row in cases("cpu") if len(row[4]) == 3)
    _, name, target, images, cams, panel = item
    field = estimate(parent, mask, net, decoder, images, cams)
    pred, truth = field[..., 3] >= .5, target[..., 3] >= .5
    score = (pred & truth).sum() / (pred | truth).sum().clamp_min(1)
    return name, float(score)
```
#small[Call this function after initializing the modules. It replaces their parameters with trained weights. If the score diverges, inspect camera orientation, quantization boundaries and the mask policy before adjusting the network.]
#chapter("APPENDIX   /   SMOKE TEST", "Run without a checkpoint")
The guide builder also writes `projected_demo.py`. This small program uses the printed definitions to construct a fresh model, synthesize a test object and run a single projection pass on a CPU. Its output tests shapes and finite gradients. Random weights produce no meaningful reconstruction.

To assemble it by hand, put the imports and constants from the start of the appendix first. Next paste the source definitions, then the namespace bindings, model constructors and the following block. The research training loop still depends on the project’s data and reporting modules. This test needs only PyTorch and NumPy.
```python
if __name__ == "__main__":
    torch.set_num_threads(4)
    for frozen in (parent, mask, net):
        frozen.eval().requires_grad_(False)
    check("cpu")
    _, _, truth, images, cams, panel = next(cases("cpu"))
    latent, base, code, cell = encode(parent, mask, net, images, cams)
    assert latent.shape == (1, 26624)
    assert code.shape == (1, 8, 63, 63, 63)
    assert sum(p.numel() for p in decoder.parameters()) == 143860
    pred = decoder(images, cams, code, base, cell)
    assert pred.shape == truth.shape and torch.isfinite(pred).all()
    objective = losses(pred, truth, base, cell, (180, 0))
    objective.backward()
    grad = decoder.surface.out[-1].weight.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    print("Passed", tuple(pred.shape), float(objective.detach()))
```
#note[*Why check the last layer first?* \ The zero-initialized output layer can temporarily block gradients to earlier layers. After the first optimizer update, check that gradients reach the feature encoder too.]
