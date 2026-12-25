"""Small CPU checks for surface geometry, camera convention and latent replay."""

import unittest

import torch

from precision.benchmark import thin_mask, geometry
from precision.harmonics import Appearance, basis
from precision.consensus import fuse
from precision.pose_ensemble import check, combine
from precision.projected import ProjectedSurface


class PrecisionTests(unittest.TestCase):
    def test_plane_recall(self):
        for dim in (1, 2, 3):
            target = torch.zeros(1, 16, 16, 16, 4)
            target[..., 3].narrow(dim, 7, 2).fill_(1)
            flat = thin_mask(target)
            self.assertTrue(flat[0, 7, 7, 7])
            self.assertFalse(flat[0, 2, 2, 2])
            pred = target.roll(1, dim)
            scores = geometry(pred, target, flat)
            self.assertEqual(scores["hit"] * 2, scores["thin"])
            self.assertEqual(scores["near"], scores["thin"])
            target[..., 3].fill_(1)
            self.assertFalse(thin_mask(target).any())

    def test_spherical_features(self):
        for pose in ((0, 0), (180, 0), (51, 29), (47, 90)):
            values = basis(pose)
            self.assertAlmostEqual(sum(v * v for v in values), 9.0)
        field = torch.rand(1, 8, 8, 8, 4)
        model = Appearance(9)
        code = torch.rand(1, 8, 7, 7, 7)
        torch.testing.assert_close(model(code, field, (10, 0)), field)
        with torch.no_grad():
            model.layers[-1].weight.normal_()
        self.assertTrue(torch.equal(model(code, field, (37, 42))[..., 3], field[..., 3]))

    def test_pose(self):
        check("cpu")

    def test_combine(self):
        occupied = torch.rand(1, 4, 4, 4, 4)
        occupied[..., 3] = 1.0
        empty = torch.rand_like(occupied)
        empty[..., 3] = 0.0
        fused = combine([empty, occupied])
        self.assertTrue(torch.equal(fused[..., :3], occupied[..., :3]))
        self.assertTrue((fused[..., 3] == 0.5).all())

    def test_single_view_anchor_and_multi_view_consensus(self):
        fields = [torch.zeros(1, 4, 4, 4, 4) for _ in range(8)]
        for index, field in enumerate(fields):
            field[..., 3] = index / 7
        single = fuse(fields, 1, "anchor")
        multi = fuse(fields, 3, "anchor")
        torch.testing.assert_close(single[..., 3], torch.full_like(single[..., 3], 0.25))
        torch.testing.assert_close(multi[..., 3], torch.full_like(multi[..., 3], 0.6))
        self.assertTrue(torch.equal(multi[..., 3] >= 0.5, fuse(fields, 3, "reject")[..., 3] >= 0.5))

    @torch.inference_mode()
    def test_directional_moments(self):
        cams = ((139, 35), (0, 0), (90, 0))
        planes = torch.rand(1, 3, 8, 64, 64)
        field = torch.rand(1, 12, 12, 12, 4)
        model = ProjectedSurface(angular=True)
        features = model.project(planes, cams, field)
        permuted = model.project(planes.flip(1), cams[::-1], field)
        torch.testing.assert_close(features, permuted, atol=2e-6, rtol=1e-5)
        plain = ProjectedSurface(control=True).project(planes, cams, field)
        torch.testing.assert_close(plain[:, :16], features[:, :16])
        self.assertFalse(plain[:, 16:].any())
        self.assertTrue(features[:, 16:].any())

    @torch.inference_mode()
    def test_feature_plane_replay(self):
        torch.manual_seed(12)
        model = ProjectedSurface().eval()
        model.surface.out[-1].weight.normal_(0, 0.05)
        cams = ((139, 35), (0, 0), (90, 0))
        images = torch.rand(1, 3, 64, 64, 3)
        field = torch.rand(1, 12, 12, 12, 4)
        code = torch.rand(1, 8, 11, 11, 11)
        planes = model.planes(images, cams, field)
        direct = model(images, cams, code, field, field)
        replay = model.decode(planes.half().float(), cams, code, field, field)
        self.assertTrue(torch.equal(direct, replay))
        ordered = model.decode(planes.flip(1), cams[::-1], code, field, field)
        torch.testing.assert_close(direct, ordered, atol=2e-6, rtol=1e-5)
        self.assertTrue(torch.isfinite(direct).all())


if __name__ == "__main__":
    unittest.main()
