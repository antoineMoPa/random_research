"""Preserve the trained text-to-image mapping while adding trainable channels."""
from math import sqrt

import torch


@torch.no_grad()
def widen_text(target, source):
    """Keep the old residual channels first, but expand Q/K/V inside each head."""
    old, new = source.width, target.width
    assert new > old
    target.position[..., :old].copy_(source.position)
    target.token_mix.load_state_dict(source.token_mix.state_dict())

    def expand_linear(dst, src):
        # Old outputs initially ignore new inputs. Extra outputs keep random weights.
        dst.weight[:src.out_features].zero_()
        dst.weight[:src.out_features, :src.in_features].copy_(src.weight)
        dst.bias[:src.out_features].copy_(src.bias)

    expand_linear(target.input, source.input)
    expand_linear(target.output, source.output)
    for dst, src in zip(target.dense, source.dense, strict=True):
        expand_linear(dst[0], src[0])
        expand_linear(dst[2], src[2])
    for dst, src in zip(target.attention, source.attention, strict=True):
        heads = src.num_heads
        assert heads == dst.num_heads
        d, D = old // heads, new // heads
        weights = dst.in_proj_weight.view(3, heads, D, new)
        bias = dst.in_proj_bias.view(3, heads, D)
        weights[:, :, :d].zero_()
        weights[:, :, :d, :old].copy_(src.in_proj_weight.view(3, heads, d, old))
        bias[:, :, :d].copy_(src.in_proj_bias.view(3, heads, d))
        # Match the old attention logits after division by sqrt(new head width).
        # Extra keys stay random so the zeroed query rows can learn immediately.
        weights[0, :, d:].zero_()
        bias[0, :, d:].zero_()
        weights[0].mul_(sqrt(D / d))
        bias[0].mul_(sqrt(D / d))
        out = dst.out_proj.weight.view(new, heads, D)
        out[:old].zero_()
        out[:old, :, :d].copy_(src.out_proj.weight.view(old, heads, d))
        dst.out_proj.bias[:old].copy_(src.out_proj.bias)
