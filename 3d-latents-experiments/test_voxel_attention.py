"""Compare the vectorized neighborhood layer with explicit neighbor sums."""
import unittest

import torch
from torch.nn import functional as F

from voxel_attention import Neighborhood, VoxelAttention


class AttentionTests(unittest.TestCase):
    def test_attention_and_gradients(self):
        torch.manual_seed(173)
        layer = Neighborhood()
        tokens = torch.randn(2, 10, 4, 5, 32, requires_grad=True)
        query, key, value = layer.qkv(tokens).split((2, 2, 4), dim=-1)
        actual = layer(tokens)
        self.assertEqual(actual.shape, tokens.shape)
        for x, y, z in ((0, 0, 0), (9, 3, 4), (7, 1, 2), (8, 2, 3)):
            neighbors = (slice(None), slice(max(0, x-1), x+2), slice(max(0, y-1), y+2),
                         slice(max(0, z-1), z+2))
            q = F.softplus(query[:, x, y, z])
            k = F.softplus(key[neighbors].flatten(1, 3))
            weights = (q[:, None] * k).sum(-1)
            weights = weights / weights.sum(-1, keepdim=True)
            attended = (weights.unsqueeze(-1) * value[neighbors].flatten(1, 3)).sum(1)
            expected = tokens[:, x, y, z] + layer.out(attended)
            center = actual[:, x, y, z]
            torch.testing.assert_close(center, expected)
            gradients = [torch.autograd.grad(v.sum(), tokens, retain_graph=True)[0]
                         for v in (center, expected)]
            torch.testing.assert_close(*gradients)

    def test_global_code_only(self):
        torch.manual_seed(173)
        model = VoxelAttention()
        shapes = []
        model.local.register_forward_hook(lambda module, inputs, output: shapes.append(output.shape))
        with torch.inference_mode():
            source = torch.rand(1, 4, 64, 64, 64)
            code = model.encode(source)
            self.assertEqual(code.shape, (1, 1024))
            result, auxiliary = model.decode_logits(code, return_coarse=True)
            self.assertEqual(result.shape, source.shape)
            self.assertIsNone(auxiliary)
            self.assertTrue(torch.isfinite(result).all())
            self.assertEqual(shapes, [(1, 64, 64, 64, 32)] * 2)
