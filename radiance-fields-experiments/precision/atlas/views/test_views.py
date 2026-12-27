"""Lightweight camera, visibility, geometry and release checks without model files."""

import unittest
from unittest.mock import patch
import torch
from .generator import project
from .volume import march, Surface
from .panel import angles
from .warp import correspondences
from .select import verified
from .pipeline import combine
from .reproduce import commands


class ViewTests(unittest.TestCase):
    def test_request_offsets(self):
        self.assertEqual(angles((345.0, 21.0)), [(50.0, 10.0), (280.0, 10.0), (165.0, 25.0)])

    def test_projection_identity_and_empty_space(self):
        field = torch.zeros(1, 16, 32, 32, 32)
        field[:, 0] = -100.0
        field[0, 0, 4, 9, 20] = 100.0
        field[0, 1, 4, 9, 20] = 0.5
        pose = torch.zeros(1, 2)
        result = project(field, pose, pose[:, None])
        self.assertAlmostEqual(float(result[0, 0, 9, 20]), 0.5, places=5)
        self.assertAlmostEqual(float(result[0, 15, 9, 20]), 1.0, places=5)
        self.assertEqual(float(result[0, 15, 0, 0]), 0.0)
        uvw = correspondences(result)[0, :, 9, 20]
        self.assertTrue(torch.allclose(uvw, (torch.tensor([20, 9, 4]) + 0.5) / 16 - 1, atol=1e-5))

    def test_shared_surface_and_target_order(self):
        field = torch.zeros(1, 11, 64, 64, 64)
        field[0, 3, 12, 17, 26] = 1
        field[0, 0, 12, 17, 26] = 1
        field[0, 3, 27, 17, 26] = 1
        src = torch.tensor([[45.0, 0.0]])
        dst = torch.tensor([[[45.0, 0.0], [135.0, 0.0], [225.0, 0.0]]])
        xyz = Surface().xyz
        a = march(field, src, dst, xyz)
        b = march(field, src, dst.flip(1), xyz)
        self.assertTrue(torch.allclose(a, b.flip(0), atol=1e-5))
        self.assertAlmostEqual(float(a[0, 0, 17, 26]), 1.0, places=4)
        self.assertAlmostEqual(float(a[2, 0, 17, 37]), 0.0, places=4)
        self.assertAlmostEqual(float(a[1, 3, 17, 12]), 1.0, places=4)

    def test_blend_keeps_primary_geometry_at_zero(self):
        a, b = torch.rand(2, 4, 4), torch.rand(2, 4, 4)
        self.assertTrue(torch.equal(combine(a, b, 0.0)[..., 3], a[..., 3]))

    def test_release_gate(self):
        with self.assertRaises(ValueError):
            verified(dict(test=False), {})
        values = dict(native_iou=0.1, native_f1=0.2, native_thin=0.4, rgb=0.2, silhouette=0.5)
        new = dict(native_iou=0.2, native_f1=0.3, native_thin=0.5, rgb=0.15, silhouette=0.6)
        group = {"Atlas-128": values, "Three predicted views": new, "Atlas-128 + views": new}
        result = dict(
            test=True,
            pipeline="joint",
            weight=None,
            signature={},
            rows=[dict(id=i, fields=group, views=group) for i in range(48)],
        )
        with patch("precision.atlas.views.select.signature", return_value={}):
            self.assertEqual(verified(result, {}), {})
            new["native_thin"] = 0.2
            with self.assertRaises(ValueError):
                verified(result, {})

    def test_recipe_is_disjoint(self):
        import json
        from .panel import PLAN, RECIPE, DEV, TOTAL

        plan = json.loads(PLAN.read_text())
        rows = plan["rows"]
        extra = plan["replication"]
        self.assertEqual((len(rows), len(extra)), (TOTAL, 48))
        self.assertEqual(len(set(rows + extra)), TOTAL + 48)
        for file in [RECIPE, RECIPE.with_name("atlas-native-recipe.json")]:
            data = json.loads(file.read_text())
            self.assertFalse(set(rows + extra).intersection(data["rows"]))
            prior = (
                data.get("independent_rows", [])
                + data.get("demo_rows", [])
                + data.get("gap_rows", {}).get("unseen", [])
            )
            self.assertFalse(set(rows[DEV:] + extra).intersection(prior))

    def test_similarity_grid(self):
        import numpy as np
        from .neighbors import coarse, score

        ids = np.array([0, 128**3 - 1, 8 * 128 * 128 + 16 * 128 + 24])
        grid = coarse(ids)
        self.assertEqual(grid[1, 2, 3], 1)
        self.assertEqual(grid.sum(), 3)
        q = grid.reshape(1, -1)
        self.assertEqual(score(q, q).item(), 1.0)

    def test_training_order(self):
        steps = list(commands(False, False))
        self.assertTrue(steps[0].endswith(".panel"))
        self.assertTrue(steps[-2].endswith(".photos"))
        self.assertFalse(any("git " in s for s in steps))


if __name__ == "__main__":
    unittest.main()
