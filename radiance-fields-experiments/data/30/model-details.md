# Radiance cycle v2: model details and size

Generated from `radiance_cycle.core.Cycle` and `DirectField` with the notebook configuration. Object count changes batch size, not model size; the counts apply to every dataset using this configuration.

```json
{
  "text_dim": 384,
  "image_side": 64,
  "field_side": 32,
  "tokens": 8,
  "width": 164,
  "heads": 4,
  "blocks": 2
}
```

## Five trainable stages

Text embedding → image → six views → radiance field → image → text embedding. Each stage has its own weights. Tensor shapes below omit batch dimension.

| Stage | Input → output | Parameters | FP32 weights |
|---|---|---:|---:|
| Text embedding → image | `(384,)` → `(64, 64, 3)` | 695,492 | 2.653 MiB |
| Image → six views | `(64, 64, 3)` → `(128, 192, 3)` | 2,206,724 | 8.418 MiB |
| Six views → radiance field | `(128, 192, 3)` → `(32, 32, 32, 4)` | 4,648,964 | 17.734 MiB |
| Radiance field → image (learned decoder) | `(32, 32, 32, 4)` → `(64, 64, 3)` | 3,374,596 | 12.873 MiB |
| Image → text embedding | `(64, 64, 3)` → `(384,)` | 694,004 | 2.647 MiB |

**Full chain: 11,619,780 trainable parameters, 44.326 MiB of FP32 weights.**

Each stage flattens and zero-pads its input into 8 contiguous chunks, projects each chunk to width 164, and adds a learned position embedding. 2 blocks each apply 4-head self-attention and a 164 → 328 → 164 GELU MLP, with scaled residual additions. A learned 8 → 8 token mix and an output projection produce the next tensor. The first four stages use sigmoid outputs; image→embedding is unbounded. There are no normalization layers or text/object-identity bypasses in these trainable stages. Chunks are contiguous flattened tensor segments, not a spatial patch grid.

```text
Cycle(
  (stages): ModuleDict(
    (text_to_image): DenseAttention(
      (input): Linear(in_features=48, out_features=164, bias=True)
      (attention): ModuleList(
        (0-1): 2 x MultiheadAttention(
          (out_proj): NonDynamicallyQuantizableLinear(in_features=164, out_features=164, bias=True)
        )
      )
      (dense): ModuleList(
        (0-1): 2 x Sequential(
          (0): Linear(in_features=164, out_features=328, bias=True)
          (1): GELU(approximate='none')
          (2): Linear(in_features=328, out_features=164, bias=True)
        )
      )
      (token_mix): Linear(in_features=8, out_features=8, bias=True)
      (output): Linear(in_features=164, out_features=1536, bias=True)
    )
    (image_to_multiview): DenseAttention(
      (input): Linear(in_features=1536, out_features=164, bias=True)
      (attention): ModuleList(
        (0-1): 2 x MultiheadAttention(
          (out_proj): NonDynamicallyQuantizableLinear(in_features=164, out_features=164, bias=True)
        )
      )
      (dense): ModuleList(
        (0-1): 2 x Sequential(
          (0): Linear(in_features=164, out_features=328, bias=True)
          (1): GELU(approximate='none')
          (2): Linear(in_features=328, out_features=164, bias=True)
        )
      )
      (token_mix): Linear(in_features=8, out_features=8, bias=True)
      (output): Linear(in_features=164, out_features=9216, bias=True)
    )
    (multiview_to_field): DenseAttention(
      (input): Linear(in_features=9216, out_features=164, bias=True)
      (attention): ModuleList(
        (0-1): 2 x MultiheadAttention(
          (out_proj): NonDynamicallyQuantizableLinear(in_features=164, out_features=164, bias=True)
        )
      )
      (dense): ModuleList(
        (0-1): 2 x Sequential(
          (0): Linear(in_features=164, out_features=328, bias=True)
          (1): GELU(approximate='none')
          (2): Linear(in_features=328, out_features=164, bias=True)
        )
      )
      (token_mix): Linear(in_features=8, out_features=8, bias=True)
      (output): Linear(in_features=164, out_features=16384, bias=True)
    )
    (field_to_image): DenseAttention(
      (input): Linear(in_features=16384, out_features=164, bias=True)
      (attention): ModuleList(
        (0-1): 2 x MultiheadAttention(
          (out_proj): NonDynamicallyQuantizableLinear(in_features=164, out_features=164, bias=True)
        )
      )
      (dense): ModuleList(
        (0-1): 2 x Sequential(
          (0): Linear(in_features=164, out_features=328, bias=True)
          (1): GELU(approximate='none')
          (2): Linear(in_features=328, out_features=164, bias=True)
        )
      )
      (token_mix): Linear(in_features=8, out_features=8, bias=True)
      (output): Linear(in_features=164, out_features=1536, bias=True)
    )
    (image_to_text): DenseAttention(
      (input): Linear(in_features=1536, out_features=164, bias=True)
      (attention): ModuleList(
        (0-1): 2 x MultiheadAttention(
          (out_proj): NonDynamicallyQuantizableLinear(in_features=164, out_features=164, bias=True)
        )
      )
      (dense): ModuleList(
        (0-1): 2 x Sequential(
          (0): Linear(in_features=164, out_features=328, bias=True)
          (1): GELU(approximate='none')
          (2): Linear(in_features=328, out_features=164, bias=True)
        )
      )
      (token_mix): Linear(in_features=8, out_features=8, bias=True)
      (output): Linear(in_features=164, out_features=48, bias=True)
    )
  )
)
```

## Separate coordinate + text → radiance-field baseline

**333,296 trainable parameters, 1.271 MiB of FP32 weights**, plus 16 bytes of fixed frequency buffers.

XYZ produces three coordinate tokens using the raw coordinate and sine/cosine features at four frequencies (9 features per axis). A 9 → 164 projection and 4-head attention yield 492 flattened features. The text embedding has a separate 384 → 164 projection. Three GELU hidden layers use 128 units each, concatenating the 164-value text condition at every layer. A final 292 → 4 sigmoid output predicts RGB and opacity. This model is a comparator; its weights do not initialize any of the five stages.

```text
DirectField(
  (position): Linear(in_features=9, out_features=164, bias=True)
  (attention): MultiheadAttention(
    (out_proj): NonDynamicallyQuantizableLinear(in_features=164, out_features=164, bias=True)
  )
  (condition): Linear(in_features=384, out_features=164, bias=True)
  (hidden): ModuleList(
    (0): Linear(in_features=656, out_features=128, bias=True)
    (1-2): 2 x Linear(in_features=292, out_features=128, bias=True)
  )
  (output): Linear(in_features=292, out_features=4, bias=True)
)
```

## What the sizes include

MiB means 1,048,576 bytes. Counts use actual parameter tensors and their dtypes; current weights are FP32. The frozen text encoder is external to these counts and is used only to prepare 384-value teacher embeddings (MiniLM in this notebook). The physical volume renderer has no trainable parameters. Adam training additionally stores gradients and two moment tensors, approximately four times the parameter storage in total, before activations, targets, attention workspaces, and framework overhead. Serialized checkpoints include metadata and may include optimizer state; their file sizes are not the raw weight-storage figures above.
