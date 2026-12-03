"""Optional assets leave the original object set intact and require pinned sources."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from radiance_cycle.data import object_specs


class ObjectSelectionTests(unittest.TestCase):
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
