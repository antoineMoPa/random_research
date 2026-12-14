import unittest

import torch

from blocks import voxel2image
from model import VolumeHead
from voxel_artifacts import PatchContinuity, edge_means, edge_stats


class VoxelArtifacts(unittest.TestCase):
    def test_empty_cell_color_cannot_tint_foreground(self):
        dark = torch.zeros(1, 4, 16, 16, 16)
        dark[:, :, 3:13, 3:13, 3:13] = 1
        light = dark.clone()
        light[:, :3] = 1
        options = dict(side=32, steps=32, return_alpha=True)
        _, alpha = voxel2image(dark, **options)
        a, actual_alpha = voxel2image(dark, alpha_aware=True, **options)
        b, _ = voxel2image(light, alpha_aware=True, **options)
        torch.testing.assert_close(actual_alpha, alpha)
        torch.testing.assert_close(a, b)

    def test_measure_aligned_rgb_steps(self):
        grid = torch.ones(1, 4, 16, 16, 16)
        grid[:, :3, :8] = 0
        rgb, alpha = edge_means(edge_stats(grid, grid))
        self.assertEqual(rgb.tolist(), [85., 0.])
        self.assertEqual(alpha.tolist(), [0., 0.])

    def test_one_output_receives_input_from_both_sides(self):
        torch.manual_seed(1)
        head = VolumeHead(8, 4)
        tokens = torch.randn(1, 512, 8, requires_grad=True)
        head(tokens)[0, 0, 7, 4, 4].backward()
        gradient = tokens.grad.view(8, 8, 8, 8)
        self.assertGreater(gradient[0, 0, 0].abs().sum(), 0)
        self.assertGreater(gradient[1, 0, 0].abs().sum(), 0)
        self.assertEqual(gradient[7, 0, 0].abs().sum(), 0)

    def test_continuity_preserves_linear_logit_ramp(self):
        ramp = torch.linspace(-3, 3, 64).expand(1, 4, 64, 64, 64).sigmoid()
        torch.testing.assert_close(PatchContinuity()(ramp), ramp, atol=1e-6, rtol=1e-5)
