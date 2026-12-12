"""Optional assets leave the original object set intact and require pinned sources."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from radiance_cycle.color_variants import default_color_variants
from radiance_cycle.data import object_specs
from radiance_cycle.dataset_storage import archive_dataset, restore_dataset
from radiance_cycle.mesh import surface_colors
from radiance_cycle.short_prompts import short_prompt_groups


class ObjectSelectionTests(unittest.TestCase):
    def test_dataset_archive_round_trip_and_hash_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'dataset.pt'
            content = b'voxel fixture' * 10000
            digest = hashlib.sha256(content).hexdigest()
            path.write_bytes(content)
            with patch('radiance_cycle.dataset_storage.subprocess.run', return_value=SimpleNamespace(returncode=0)):
                with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                    archive_dataset(path, '0' * 64, root)
                archive = archive_dataset(path, digest, root)
            self.assertFalse(path.exists())
            self.assertTrue(archive.is_file())
            self.assertEqual(restore_dataset(path, digest).read_bytes(), content)

    def test_default_three_and_explicit_four(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'apple.usda'
            path.write_bytes(b'fixture')
            apple = dict(name='Apple', path='apple.usda', id='fixture',
                         description='An apple.', source_sha256=hashlib.sha256(b'fixture').hexdigest())
            with patch('radiance_cycle.data.json.loads', return_value={'assets': {'apple': apple}}):
                baseline = object_specs(root)
                expanded = object_specs(root, extra_objects=('apple',))
                self.assertEqual([s['name'] for s in baseline], ['Car', 'Bench', 'Streetlamp'])
                self.assertEqual(expanded[:3], baseline)
                self.assertEqual([s['name'] for s in expanded], ['Car', 'Bench', 'Streetlamp', 'Apple'])
                self.assertEqual(expanded[-1]['path'], path)
                path.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'hash differs'):
                    object_specs(root, extra_objects=('apple',))
                path.unlink()
                with self.assertRaisesRegex(FileNotFoundError, 'Missing apple'):
                    object_specs(root, extra_objects=('apple',))

    def test_unknown_or_repeated_selection_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Unknown extra object'):
            object_specs(Path('.'), extra_objects=('Apple',))
        with self.assertRaisesRegex(ValueError, 'unique'):
            object_specs(Path('.'), extra_objects=('apple', 'apple'))

    def test_texture_color_and_alpha_are_sampled_at_the_surface(self):
        texture = Image.fromarray(np.array([[[255, 0, 0, 255], [0, 255, 0, 128]]], dtype=np.uint8))
        faces = np.array([[0, 1, 2], [0, 1, 2]])
        uv = np.array([[[0.1, 0.5], [0.9, 0.5], [0.1, 0.5]]])
        obj = dict(mesh=SimpleNamespace(faces=faces), rgba=np.ones((3, 4)),
                   textures=[(0, uv, texture, 'BLEND', None)])
        colors = surface_colors(obj, np.array([0, 0, 1]),
                                np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0]]))
        np.testing.assert_allclose(colors, [[1, 0, 0, 1], [0, 1, 0, 128 / 255], [1, 1, 1, 1]])

    def test_short_van_aliases_keep_separate_targets(self):
        specs = [{'name': 'Car'}, {'name': 'Road van'},
                 {'name': 'Red van', 'source_object': 'Car'}, {'name': 'Ski chalet'}]
        train, held_out = short_prompt_groups(specs, [['An orange van with wheels.']])
        self.assertEqual(train[3][1], 'a van')
        self.assertEqual(train[0], ['hover van', 'road van', 'red hover van', 'ski chalet'])
        self.assertTrue(set().union(*train).isdisjoint(set().union(*held_out.values())))

    def test_short_prompt_growth_disambiguates_new_labels(self):
        prior_specs = [{'name': 'Garden house'}]
        train, held_out = short_prompt_groups(prior_specs, [])
        inherited = {'training': train, 'short_held_out': held_out}
        specs = [*prior_specs, {'name': 'Brick house', 'id': 'trellis-abcdef012345'}]
        expanded, expanded_held_out = short_prompt_groups(specs, [], inherited=inherited)

        self.assertEqual([group[:1] for group in expanded], train)
        self.assertEqual({name: group[:1] for name, group in expanded_held_out.items()}, held_out)
        self.assertIn('brick house abcdef01', expanded[0])
        self.assertTrue(set().union(*expanded).isdisjoint(set().union(*expanded_held_out.values())))

    def test_new_objects_with_palettes_get_one_alternate_color(self):
        specs = [{'name': 'Ski chalet'}, {'name': 'Pedestrian'}, {'name': 'Snow groomer'}]
        self.assertEqual(default_color_variants(specs), ['ski-chalet:red-roofed', 'snow-groomer:red'])
