from pathlib import Path
import sys
import unittest
import json
import hashlib
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sand3d_selection import color_statistics
from curate_sand3d import curate


class SelectionTests(unittest.TestCase):
    def test_authored_gray_and_near_gray_are_excluded(self):
        for rgb in ([100,100,100], [139,137,139], [255,255,255], [0,0,0]):
            statistics = color_statistics(np.array([rgb]), [255], [1])
            self.assertFalse(statistics['accepted'])
            self.assertEqual(statistics['reason'], 'gray_or_negligible_color')

    def test_fallback_red_is_not_valid_source_color(self):
        statistics = color_statistics(np.array([[255,0,0]]), [255], [0])
        self.assertFalse(statistics['accepted'])
        self.assertEqual(statistics['reason'], 'missing_source_color')

    def test_visible_chroma_is_accepted_and_transparent_chroma_is_ignored(self):
        rgb = np.array([[100,100,100], [255,0,0]])
        self.assertTrue(color_statistics(rgb, [255,255], [1,1])['accepted'])
        self.assertFalse(color_statistics(rgb, [255,0], [1,1])['accepted'])
        self.assertFalse(color_statistics(rgb, [255,255], [1,1], [True,False])['accepted'])

    def test_area_weights_and_small_accent_threshold(self):
        rgb = np.array([[100,100,100], [255,0,0]])
        self.assertFalse(color_statistics(rgb, [255,255], [1,1], weights=[999,1])['accepted'])
        self.assertTrue(color_statistics(rgb, [255,255], [1,1], weights=[99,1])['accepted'])

    def test_curation_archives_original_and_keeps_only_chromatic_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for label, color in [('gray',[100,100,100]), ('red',[255,0,0])]:
                source = root / 'sources/example' / (label+'.usda')
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_text(label)
                digest = hashlib.sha256(label.encode()).hexdigest()
                row = dict(id=label, path=source.relative_to(root).as_posix(), usda_sha256=digest, usda_bytes=len(label))
                rows.append(row)
                grid = root / 'voxels/example' / (label+'.npz')
                grid.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(grid, rgb=[color], alpha=[255], color_source=[1],
                                    surface_mask=[True], source_sha256=digest)
            (root/'manifest.json').write_text(json.dumps(dict(assets=rows)))
            selected = curate(root, root/'pinned.json', 10, 100)
            self.assertEqual([r['id'] for r in selected], ['red'])
            self.assertEqual(len(json.loads((root/'selection-before-color-filter.json').read_text())['assets']), 2)
            self.assertEqual(json.loads((root/'curation-report.json').read_text())['rejected'][0]['id'], 'gray')
            self.assertTrue((root/'sources/example/gray.usda').exists())
            self.assertFalse((root/'voxels/example/gray.npz').exists())
            self.assertTrue((root/'excluded/voxels/example/gray.npz').exists())


if __name__ == '__main__':
    unittest.main()
