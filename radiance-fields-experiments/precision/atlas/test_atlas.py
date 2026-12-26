import unittest

import torch

from .scenes import basis, draw, RIG, BG
from .pose import Poses, predict
from .train import schedule, NTRAIN, MIX
from .benchmark import align, errors


class AtlasTests(unittest.TestCase):
    def test_no_holdout_mixtures(self):
        sources = list(range(64, 64 + NTRAIN))
        work = schedule(sources)
        original = [x for x, in (item for item in work if len(item) == 1)]
        self.assertEqual(sorted(original), sources)
        pairs = [tuple(sorted(x)) for x in work if len(x) == 2]
        self.assertEqual(len(set(pairs)), MIX)
        self.assertTrue(all(64 <= a < b < 64 + NTRAIN for a, b in pairs))
        self.assertEqual(work, schedule(sources))

    def test_density_conservation(self):
        from .surface import sharpen

        field = torch.rand((1, 8, 8, 8, 4)) * 0.75
        result = sharpen(field)

        def mass(value):
            return -torch.log1p(-value[..., 3]).reshape(1, 4, 2, 4, 2, 4, 2).sum((2, 4, 6))

        torch.testing.assert_close(mass(result), mass(field), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(sharpen(torch.zeros_like(field)), torch.zeros_like(field))

    def test_render(self):
        # Front camera sees the point with positive Z. A rear camera reverses this.
        points = torch.tensor(
            [[64, 64, 110, 255, 0, 0, 255], [64, 64, 15, 0, 255, 0, 255]], dtype=torch.uint8
        )
        angles = torch.tensor([[[0.0, 0.0], [180.0, 0.0]]])
        image = draw(points, angles)
        torch.testing.assert_close(image[0, 0, 64, 64], torch.tensor([1.0, 0.0, 0.0]))
        torch.testing.assert_close(image[0, 1, 64, 64], torch.tensor([0.0, 1.0, 0.0]))
        torch.testing.assert_close(image[0, 0, 0, 0], torch.tensor(BG))
        # A batched scatter must not let one object's depth occlude another object.
        image = draw(points, angles.repeat(2, 1, 1), owner=torch.arange(2))
        torch.testing.assert_close(image[1, 0, 64, 64], torch.tensor([0.0, 1.0, 0.0]))

    def test_uploads(self):
        from .local import PIXELS, inputs

        with self.assertRaises(ValueError):
            inputs(b"")
        for size in [13 * PIXELS, PIXELS - 1]:
            with self.assertRaises(ValueError):
                inputs(bytes(size))
        self.assertEqual(inputs(bytes(12 * PIXELS)).shape, (12, 256, 256, 3))

    def test_framing(self):
        from .framing import compose, invert, plain_background, Framing

        x = torch.tensor([[0.12, -0.1, 0.69], [0.2, 0.17, 1.42]])
        torch.testing.assert_close(compose(x, invert(x)), torch.tensor([[0.0, 0.0, 1.0]]).expand(2, -1))
        white = torch.ones((1, 64, 64, 3))
        white[:, 12:-12, 12:-12] = 0
        white[:, 25:39, 25:39] = 1.0
        result = plain_background(white)
        torch.testing.assert_close(result[0, 0, 0], torch.tensor(BG))
        torch.testing.assert_close(result[0, 32, 32], torch.ones(3))
        net = Framing().eval()
        rgb = torch.rand(1, 3, 64, 64, 3)
        torch.testing.assert_close(net(rgb.flip(1)), net(rgb).flip(1))

    def test_color_only(self):
        from .appearance import Appearance

        net = Appearance()
        field = torch.rand(1, 9, 9, 9, 4)
        rgb = torch.rand((2, 32, 32, 3))
        cams = list(RIG[:2])
        initial = net(field, rgb, cams)
        torch.testing.assert_close(initial, field)
        initial[..., :3].sum().backward()
        self.assertGreater(net.decode[-1].weight.grad.abs().sum().item(), 0.0)
        with torch.no_grad():
            net.decode[-1].weight.normal_(std=0.2)
        result = net(field, rgb, cams)
        self.assertTrue(torch.equal(result[..., 3], field[..., 3]))
        torch.testing.assert_close(result, net(field, rgb.flip(0), cams[::-1]))
        blank = torch.zeros_like(field)
        torch.testing.assert_close(net(blank, rgb, cams), blank)

    def test_padded_photo(self):
        from .framing import plain_background

        photo = torch.tensor(BG).expand(1, 64, 64, 3).clone()
        photo[:, 8:-8] = 1
        photo[:, 20:-20, 20:-20] = 0.3
        clean = plain_background(photo)
        torch.testing.assert_close(clean[0, 10, 33], torch.tensor(BG))
        torch.testing.assert_close(clean[0, 21, 22], torch.full((3,), 0.3))

    def test_sheet_refinement(self):
        from .correction import compact, expand_children, Correction, blend_prior
        from .train_appearance import surface_loss

        x = torch.rand(1, 16, 16, 16, 4)
        torch.testing.assert_close(x, expand_children(compact(x)))
        model = Correction()
        result = model(x, torch.rand(2, 64, 64, 3), RIG[:2])
        torch.testing.assert_close(result, x)
        torch.testing.assert_close(blend_prior(x, torch.zeros_like(x), RIG[:1]), x)
        plane = torch.zeros_like(x)
        plane[:, 8, :, :, 3] = 1
        self.assertLess(surface_loss(plane, plane), surface_loss(torch.zeros_like(x), plane))

    def test_calibration(self):
        from .alignment import energy, observations

        rgb = torch.tensor(BG).expand(2, 128, 128, 3).clone()
        rgb[:, 24:96, 25:100] = 0.6
        angles = torch.tensor([[0.0, 5.0], [82.0, 12.0]], requires_grad=True)
        value = energy(angles, *observations(rgb, count=16), steps=40)
        value.backward()
        self.assertTrue(torch.isfinite(angles.grad).all())

    def test_coordinates(self):
        cameras = basis(torch.tensor(RIG))
        torch.testing.assert_close(cameras @ cameras.transpose(-1, -2), torch.eye(3).expand(3, -1, -1))
        field = torch.zeros((1, 7, 7, 7))
        field[0, 3, 3, 5] = 1
        rotated = torch.zeros_like(field)
        rotated[0, 5, 3, 3] = 1
        torch.testing.assert_close(align(rotated, 90), field)
        self.assertEqual(errors([(359, 5), (24, 15)], [(1, 5), (26, 15)]), (358, 0.0, 0.0))

    def test_shuffle_and_duplicates(self):
        torch.manual_seed(17)
        net = Poses().eval()
        rgb = torch.rand((4, 64, 64, 3))
        ids, cams = predict(net, rgb)
        shuffled = rgb[[2, 0, 2, 3, 1]]
        ids2, cams2 = predict(net, shuffled)
        torch.testing.assert_close(rgb[ids], shuffled[ids2])
        self.assertEqual(cams, cams2)
        self.assertEqual(len(ids), 4)
        self.assertEqual(predict(net, rgb[:1])[1], list(RIG[:1]))


if __name__ == "__main__":
    unittest.main()
