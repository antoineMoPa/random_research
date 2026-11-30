#set document(title: "Inside the Neural SDF: derivatives and GPU training", author: "Neural SDF implementation notes")
#set page(paper: "a4", margin: (x: 17mm, top: 15mm, bottom: 15mm), footer: context [#text(size: 8pt, fill: rgb("64748b"))[NEURAL SDF / IMPLEMENTATION NOTES] #h(1fr) #counter(page).display() / 4])
#set text(font: "Libertinus Serif", size: 9.7pt, fill: rgb("172334"))
#set par(justify: true, leading: 0.48em)
#set heading(numbering: none)
#show heading.where(level: 1): set text(font: "Avenir Next", size: 21pt, weight: "bold", fill: rgb("123e55"))
#show heading.where(level: 2): set text(font: "Avenir Next", size: 11.2pt, weight: "bold", fill: rgb("123e55"))
#show raw.where(block: true): it => block(width: 100%, fill: rgb("f0f4f7"), inset: 7pt, radius: 3pt)[#text(font: "Menlo", size: 7.5pt, it)]
#set math.equation(block: true, supplement: none)
#let tag(s) = text(font: "Avenir Next", size: 8pt, weight: "bold", fill: rgb("527284"), s)
#let note(body) = block(fill: rgb("edf5f6"), inset: 8pt, radius: 3pt, body)

#tag[01 / FORWARD PASS AND LOCAL DERIVATIVES]
= Inside the Neural SDF
#text(size: 11pt)[How positions become distance and color, and how shader code learns the mapping.]

This note follows the local implementation of `neural-sdf.html` and `lib/shader-neural`, inspected on 30 November 2026. The default is one attention block, head width 8, hidden width 64, ReLU, and Adam at 0.002. The selectable second attention block repeats the same residual pattern. Code excerpts below simplify generated names and indexing, while preserving the computation.

== 1. The actual network, with tensor shapes
A position $p=(x,y,z)$ is treated as *three scalar tokens*, not three training examples. The first dense layer shares eight slopes and eight biases across the axes: $E_(t j)=max(0,w_j p_t+b_j)$, giving $E in RR^(3 times 8)$. There is no separate axis embedding. One head computes
$ Q=E W_Q^T, quad K=E W_K^T, quad V=E W_V^T, quad S=Q K^T / sqrt(d), $
$ A_(t k)=exp(S_(t k)-m_t)/(sum_l exp(S_(t l)-m_t)), quad m_t=max_k S_(t k), $
$ M=A V, quad F=E+M W_O^T, quad h=phi(W_H "vec"(F)+b_H), quad o=W_F h+b_F. $
Here $W_Q,W_K,W_V in RR^(d times 8)$, $W_O in RR^(8 times d)$; $A$ is $3 times 3$ regardless of $d$. Attention projections have no biases. Flattening $F$ gives 24 features. The five *linear* outputs are $o=(s,r,g,b,a)$: one distance and four material channels, with no final sigmoid. ReLU always follows the position embedding; the chosen activation $phi$ applies only to the later hidden layer.

== 2. What supervision means, and where the loss starts
The GPU samples batches of $B=64$ points from a rolling pool of up to 24 mesh views. For a captured first hit $q$ and camera-forward unit vector $f$, it chooses $p=q+delta f$. At the hit, $s^*=0$; in front ($delta<0$), $s^*=min(0.18,-delta)$. Just behind, the weak target is $-0.65delta$, unless another view sees free space, in which case it is $+delta$. Extra free-space anchors use $s^*=0.08$. The hit's RGBA is extended along the sampled ray.

These are *ray-derived distance proxies*, not exact nearest-surface distances. “Weak interior” means a smaller target magnitude here, not a separate loss weight. The loss gives all five channels equal coefficients:
$ ell_b=1/5 sum_(c=0)^4 (o_(b c)-y_(b c))^2, quad L=1/B sum_(b=1)^B ell_b, quad overline(o)_(b c)=2/5 (o_(b c)-y_(b c)). $
A derivative measures local sensitivity: $f(u+epsilon) approx f(u)+epsilon f'(u)$. A bar denotes a per-example derivative, $overline(v)=frac(partial ell_b,partial v)$. The loss seed deliberately omits $1/B$; parameter kernels average over the batch later. Distance, RGB, and alpha errors all flow into the same shared features. The page uses `mse()`, not the library's separate RGBA-specific loss.

== 3. Activations are values; their derivatives are gates
For $z=W u+b$, chain rule gives $overline(z)=overline(h) ⊙ phi'(z)$, where $⊙$ means elementwise multiplication. ReLU has derivative 1 for $z>0$ and the implementation chooses 0 at $z=0$ and below. Sigmoid $h=1/(1+exp(-z))$ has derivative $h(1-h)$; saturated values therefore transmit small gradients. Hidden softmax couples *all* hidden units:
$ h_i=exp(z_i)/(sum_j exp(z_j)), quad frac(partial h_j, partial z_i)=h_j (bb(1)_(i=j)-h_i), quad overline(z)_i=h_i (overline(h)_i-sum_j h_j overline(h)_j). $
The peak-subtracted implementation above prevents exponential overflow; it computes the same softmax. Its derivative is a vector-Jacobian product, so no full Jacobian is stored.

#pagebreak()
#tag[02 / CHAIN RULE THROUGH DENSE LAYERS AND ATTENTION]
= Backpropagation in shaders

== 4. Dense layers: transpose the weights, accumulate products
For one dense application, $z_j=sum_i W_(j i)u_i+b_j$. The two derivative paths are
$ overline(u)_i=sum_j W_(j i)overline(z)_j, quad frac(partial L, partial W_(j i))=1/B sum_b sum_t overline(z)_(b t j)u_(b t i), quad frac(partial L, partial b_j)=1/B sum_b sum_t overline(z)_(b t j). $
The token sum $sum_t$ applies where weights are shared over tokens (the embedding and Q/K/V/output projections); after flattening there is one row per example. It is a sum over tokens, not an additional average. Forward activations must remain available because each weight derivative is “incoming value times outgoing error.”

```glsl
// Dense input derivative; i is an input feature, row an example.
float du = 0.0;
for (int j = 0; j < OUT; ++j)
  du += gradZ(j, row) * weight(base + j * IN + i);
// Parameter pass, one fragment per W[j,i].
float g = 0.0;
for (int b = 0; b < batch; ++b)
  for (int t = 0; t < TOKENS; ++t)
    g += inputValue(t * IN + i, b) * gradZ(t * OUT + j, b);
g /= float(batch);
```

For a single output, target 0.1 and prediction 0.3 give $overline(o)=2(0.2)/5=0.08$. If its hidden input is 0.5, that example contributes 0.04 to the output weight gradient before batch averaging. The positive derivative tells gradient descent to decrease that weight when the input is positive. The final dense weights start at zero: on the first step its weights and biases can learn, but $overline(h)=W_F^T overline(o)=0$, so earlier layers initially receive no loss signal.

== 5. Attention: differentiate every branch, including the skip
Use row-vector activations as on page 1. Starting with $overline(F)$ from the hidden dense layer, split the residual addition: the direct path contributes $overline(F)$ to $overline(E)$ and the attention path receives the same $overline(F)$. Then
$ overline(M)=overline(F)W_O, quad overline(V)=A^T overline(M), quad overline(A)=overline(M)V^T, $
$ overline(S)_(t k)=A_(t k)(overline(A)_(t k)-sum_l A_(t l)overline(A)_(t l)), $
$ overline(Q)=overline(S)K/sqrt(d), quad overline(K)=overline(S)^T Q/sqrt(d), $
$ overline(E)=overline(F)+overline(Q)W_Q+overline(K)W_K+overline(V)W_V. $
Each projection also gets its own parameter gradient: for example, $nabla_(W_Q)L=1/B sum_b overline(Q)_b^T E_b$ and $nabla_(W_O)L=1/B sum_b overline(F)_b^T M_b$. Thus changing a query changes its scores, changing a key affects multiple queries, and changing a value affects the mixed features. Differentiating only $V$ would miss how attention learns *where* to look.

```glsl
// Softmax backward, used on each three-key attention row.
float weighted = 0.0;
for (int j = 0; j < WIDTH; ++j)
  weighted += prob(start + j, row) * upstream(start + j, row);
float dScore = prob(i, row) * (upstream(i, row) - weighted);
// Other local backward rules from the same kernel generator:
float dRelu = z > 0.0 ? upstreamValue : 0.0;
float dSigmoid = upstreamValue * h * (1.0 - h);
```

#note[*Why reverse order matters.* The graph compiler walks nodes backward from the loss. If a value feeds several consumers, it sums every consumer's derivative contribution before proceeding. This handles the residual and the shared Q/K/V input correctly. Flattening only reinterprets indices and adds no parameters. The optional chained block repeats this logic before propagating to the first block.]

#pagebreak()
#tag[03 / GPU EXECUTION, ADAM, AND SPATIAL DERIVATIVES]
= Turning gradients into learning

== 6. A training step is a sequence of render passes
WebGL2 fragment shaders act as numerical kernels. In the trainer, an activation texture has one column per scalar feature and one row per batch example; scalar values and activation gradients live in its red channel. Fullscreen triangle draws populate these RGBA32F textures. Training uses `highp` float arithmetic and requires `EXT_color_buffer_float`. This is analytic differentiation, not pixel-neighbor derivatives such as `dFdx`/`dFdy`.

The step first binds GPU-sampled XYZ and target tensors, runs forward kernels, and optionally reduces the loss for reporting. It always seeds the output gradient, runs the reverse kernels, then runs parameter kernels. Those last kernels reduce the batch and update Adam in the same pass. A parameter texel stores `(weight, first moment, second moment, 1)`. Two state textures alternate: every update reads the complete old state and writes the next state, then the handles swap. All activation derivatives therefore use the same pre-update weights; parameters do not update halfway through backpropagation.

== 7. Adam: a distinct adaptive step for each parameter
Let $g_t=frac(partial L,partial theta)$ be a batch-averaged derivative. For every scalar weight or bias, with initial moments zero,
$ m_t=0.9m_(t-1)+0.1g_t, quad v_t=0.999v_(t-1)+0.001g_t^2, $
$ hat(m)_t=m_t/(1-0.9^t), quad hat(v)_t=v_t/(1-0.999^t), quad theta_t=theta_(t-1)-eta hat(m)_t/(sqrt(hat(v)_t)+10^(-8)). $
The first moment smooths signed gradients; the second tracks their squared magnitude. Bias correction compensates for starting both accumulators at zero. The denominator rescales each parameter's update; the learning rate $eta=0.002$ controls the overall step. It is not a fixed multiple of the raw gradient. The shader uses the following update, with beta values and epsilon emitted as literals:

```glsl
vec4 before = weightState(p);
float g = parameterGradient(localIndex); // already batch-averaged
float m = 0.9 * before.g + 0.1 * g;
float v = 0.999 * before.b + 0.001 * g * g;
float after = before.r - eta * (m / firstCorrection)
            / (sqrt(v / secondCorrection) + 1e-8);
pixel = vec4(after, m, v, 1.0);
```

Fresh points are sampled on the GPU; a new random-angle mesh capture is added every 12 batches. Updating the learning rate preserves optimizer state; resetting the model clears it. The plotted loss is sampled about every 0.8 seconds and smoothed as $0.92 L_"old"+0.08 L_"batch"$ after initialization. It is not the objective of a different optimizer. Held-out distance/RGB/alpha MAEs are diagnostics, not extra loss terms. The shown field can lag the latest weights while a new cache finishes baking.

== 8. Parameter gradients and spatial SDF gradients are different
Training computes $nabla_theta L$: how the error changes when the *network parameters* change. A spatial derivative $nabla_p s_theta(p)=(frac(partial s,partial x),frac(partial s,partial y),frac(partial s,partial z))$ asks how distance changes when the *query position* moves, with weights fixed. One could seed only the distance output with 1 and propagate to XYZ, or estimate it with six distance queries (two per axis):
$ frac(partial s,partial x) approx (s(p+epsilon e_x)-s(p-epsilon e_x))/(2epsilon). $
That is a possible extension: this trainer skips the input-gradient pass and the current preview does not compute these spatial gradients or surface normals.

Instead, the preview bakes distance and clamped RGBA into $32^3$ textures, then integrates up to 32 ray samples. With $beta=0.02$, it maps distance to density:
$ rho(s)=50 times cases(0.5exp(-s/beta) & "if" s>=0, 1-0.5exp(s/beta) & "if" s<0). $
It multiplies this by material alpha, and composites each step with opacity $1-exp(-rho a Delta t)$. Training does not backpropagate through this preview. There is no Eikonal penalty $(norm(nabla_p s)-1)^2$, gradient clipping, or weight decay in this configured graph. Consequently the learned field need not be a true unit-gradient SDF.

#block(above: 5pt)[#text(size: 7.6pt, fill: rgb("526474"))[*Source map (repository-relative).* `pages/3d_games_and_rendering_research/neural-sdf/`: `training.mjs` (graph, schedule), `gpu-samples.mjs` (targets), `settings.mjs` (defaults), `preview.mjs` (density). `lib/shader-neural/src/`: `graph.ts` (attention expansion), `gpu-kernels.ts` (forward/backward/parameter rules), `gpu-training.ts` (loss, textures, update order), `index.ts` (Adam defaults). Describes the local working tree; the localhost URL was unavailable during inspection.]]


#pagebreak()
#tag[04 / PRECISION LIMITS AND EXPERIMENTS TO TRY]
= How precise can this get?
#text(size: 11pt)[A useful error budget, and a few directions worth playing with.]

== 9. Precision is more than the number of floating-point bits
The current demo has several independent sources of error: imperfect targets, limited representation, incomplete optimization, and a sampled preview. A sharper picture or lower training loss alone cannot tell us which one improved. The scales below come from the implementation; they are *not measured reconstruction errors* or guaranteed accuracy bounds.

#table(
  columns: (1.1fr, 1.6fr, 2.5fr),
  inset: 5pt, stroke: 0.4pt + rgb("d2dfe5"),
  fill: (x, y) => if y == 0 { rgb("edf5f6") } else { none },
  [*Stage*], [*Current scale*], [*What can be lost*],
  [Supervision], [$72 times 72$ pixels per view; up to 24 views], [Pixel footprints span about $2(1.08)/72=0.03$ scene units. Thin features and occluded cavities may be missed.],
  [Color targets], [RGBA8 capture textures], [Each stored channel has increments of $1/255 approx 0.0039$. This is target quantization, not an MAE floor.],
  [Field cache], [$32^3$ cell-centered samples over $[-1,1]^3$], [Voxel pitch is $2/32=0.0625$. Interpolation can move a zero crossing within a cell but cannot restore unsampled detail.],
  [Ray integration], [32 samples; density width $beta=0.02$], [Step length is ray-box length divided by 32: 0.0625 along a full axis, up to about 0.108 along a diagonal. Narrow transitions may be undersampled.],
)

*Arithmetic is another layer.* Weight, moment, activation, and derivative storage is FP32; the preview caches use R16F/RGBA16F. For ordinary IEEE binary32/binary16 values, relative spacing within a normal-value binade is roughly $10^(-7)$/$10^(-3)$, respectively; spacing changes with magnitude. Shader arithmetic is requested as `highp`, and hardware rounding and reduction order still matter. FP16 cache rounding does not reduce the precision of the training weights. Small parameter updates can nevertheless round away, sigmoid gates can saturate, and accumulated sums can lose small contributions. More bits would not fix biased supervision or coarse sampling.

== 10. Limits that a wider network cannot automatically remove
The default head width 8 changes the learned feature dimension, not the number of tokens: attention still routes among three axes. The shared scalar embedding and 64-unit hidden layer must encode the whole van without explicit multiscale spatial features. More width or a second block increases capacity and GPU work, but is not a guarantee of finer geometry or better generalization.

Ray offsets are not Euclidean distance near oblique surfaces; weak interior labels and contradictory views add bias. The model predicts one RGBA value per XYZ, with no view direction, so it cannot reproduce arbitrary view-dependent appearance. Surface color extended along a ray can also bleed into free space. Equal-channel MSE can favor common regions over small details, and fitted distance and material alpha both affect visible opacity. A visually plausible render therefore need not imply correct geometry.

Distance error also translates into surface-position error through the local slope. Near a regular zero crossing, if the field error is $epsilon_s$,
$ abs(Delta p_"normal") approx abs(epsilon_s)/norm(nabla_p s). $
Without a unit-gradient constraint, a small distance MAE can coexist with a larger surface displacement where the field is flat. Hidden surfaces remain underconstrained even when held-out ray targets look good.

== 11. Future explorations: change one bottleneck at a time
*First, separate model error from display error.* Freeze the weights and sweep cache resolution (32, 64, 128) and ray steps (32, 64, 128) independently. Compare direct network queries with cached values and renders. Doubling cache resolution costs eight times as many voxels; doubling ray steps roughly doubles integration work. Keep the density width fixed initially so its effect is not confused with sampling.

*Then improve geometry and representation.* Compare ray-derived labels with mesh closest-point distances and reliable sign tests. Try more near-surface samples, difficult-view sampling, Fourier features, or a multiresolution grid against the current width/chained-block controls. Add an Eikonal term only as an explicit experiment: training it requires parameter derivatives through spatial derivatives (mixed second derivatives), or a finite-difference approximation using extra network evaluations. It is not just an extra output-gradient seed.

*Finally, measure the tradeoffs.* Use fixed unseen views and points across multiple seeds. Report signed-distance error, surface displacement, silhouette/RGB error, parameter bytes, and batch/preview time separately. Test learning-rate decay and channel loss weights against the baseline. A view-conditioned color branch or multiple-hit supervision could address appearance and transparency limits. These are proposed experiments; none has been benchmarked in this note.
