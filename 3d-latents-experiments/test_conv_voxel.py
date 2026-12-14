"""Regression checks for the patch-free convolutional autoencoder."""
import unittest

import torch
from torch import nn

from conv_voxel import ConvVoxel
from model import reconstruction_loss


class ConvVoxelTests(unittest.TestCase):
    def test_loss_matches_untied_spatial_head_without_auxiliary_supervision(self):
        logits = torch.randn(2, 4, 16, 16, 16)
        target = torch.rand_like(logits)
        old = reconstruction_loss(logits, target, torch.zeros(2, 2, 2, 2), coarse_supervision=False)
        new = reconstruction_loss(logits, target, fine_rgba=True)
        torch.testing.assert_close(old, new)

    def test_overlapping_kernels_and_tied_global_code(self):
        torch.manual_seed(173)
        model = ConvVoxel()
        for layer in model.modules():
            self.assertNotIsInstance(layer, (nn.MultiheadAttention, nn.ConvTranspose3d))
            if isinstance(layer, nn.Conv3d):
                self.assertTrue(all(k > stride for k, stride in zip(layer.kernel_size, layer.stride)))
        source = torch.rand(1, 4, 64, 64, 64)
        code = model.encode(source)
        self.assertEqual(code.shape, (1, 1024))
        weight = model.to_latent.weight
        enc_grad, = torch.autograd.grad(code[0, 0], weight)
        # Detach to check that decoding alone also trains the same projection.
        result, auxiliary = model.decode_logits(code.detach(), return_coarse=True)
        self.assertIsNone(auxiliary)
        self.assertEqual(result.shape, source.shape)
        dec_grad, = torch.autograd.grad(result.mean(), weight)
        for grad in (enc_grad, dec_grad):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum(), 0)
