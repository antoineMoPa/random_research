import unittest
import torch
from precision.scaleup import Detail, resize_field, update


class ScaleTests(unittest.TestCase):
    def test_density(self):
        field = torch.full((1, 8, 8, 8, 4), 0.5)
        scaled = resize_field(field, 15)
        torch.testing.assert_close(scaled[..., :3], torch.full_like(scaled[..., :3], 0.5))
        torch.testing.assert_close((1 - scaled[..., 3]) ** 2, torch.full_like(scaled[..., 3], 0.5))

    def test_tiled_training(self):
        torch.manual_seed(6)
        net = Detail()
        with torch.no_grad():
            net.volume[-1].weight.normal_(std=0.1)
        field = torch.rand(1, 12, 12, 12, 4)
        target = torch.rand_like(field)
        poses = ((139, 35), (0, 0), (90, 0))
        rgb = torch.rand(3, 32, 32, 3)
        depths = torch.rand(3, 2, 16, 16)
        planes = net.planes(rgb, 256)
        torch.testing.assert_close(
            net(field, planes, depths, poses, 5), net(field, planes, depths, poses, 12)
        )
        opt = torch.optim.SGD(net.parameters(), lr=0)

        def grads(tile):
            update(net, opt, rgb, target, field, depths, poses, 256, tile, occupancy=True)
            return torch.cat([p.grad.flatten() for p in net.parameters()])

        torch.testing.assert_close(grads(5), grads(12), atol=1e-6, rtol=1e-4)
        self.assertGreater(float(net.image[0].weight.grad.abs().sum()), 0)

    def test_native_signal(self):
        net = Detail()
        rgb = torch.zeros(1, 256, 256, 3)
        rgb[:, :, ::2] = 1
        other = 1 - rgb
        self.assertEqual(net.planes(rgb, 256).shape, (1, 8, 256, 256))
        torch.testing.assert_close(net.planes(rgb, 64), net.planes(other, 64))
        self.assertFalse(torch.allclose(net.planes(rgb, 256), net.planes(other, 256)))
