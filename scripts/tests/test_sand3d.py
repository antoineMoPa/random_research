import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from pxr import Gf, Usd, UsdGeom
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import download_sand3d as download
import voxelize_sand3d as voxel
from export_sand3d_training import export_training


class Sand3DTests(unittest.TestCase):
    def test_budget_rejected_before_network(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(download, 'request') as request:
                with self.assertRaisesRegex(ValueError, 'budget'):
                    download.download({'assets': [{'usda_bytes': 11}]}, Path(directory), 10)
                request.assert_not_called()

    def test_rejected_sources_still_count_towards_download_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'sources').mkdir()
            (root/'sources/rejected.usda').write_bytes(b'123456789')
            row = dict(path='sources/test/new.usda', usda_bytes=3)
            with patch.object(download, 'request') as request:
                with self.assertRaisesRegex(ValueError, 'budget'):
                    download.download({'assets': [row]}, root, 10)
                request.assert_not_called()

    def test_download_hash_failure_leaves_no_partial(self):
        import io
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = dict(path='sources/test/a.usda', repo='test/repo', revision='abc',
                       usda_path='a.usda', usda_bytes=3, usda_sha256='bad')
            with patch.object(download, 'request', return_value=io.BytesIO(b'abc')):
                with self.assertRaisesRegex(ValueError, 'mismatch'):
                    download.download({'assets': [row]}, root, 10)
            self.assertFalse(list(root.rglob('*.part')))
            self.assertFalse((root / row['path']).exists())

    def test_cached_download_does_not_use_network(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'sources/test/a.usda'
            path.parent.mkdir(parents=True)
            path.write_bytes(b'abc')
            row = dict(path='sources/test/a.usda', usda_bytes=3,
                       usda_sha256=hashlib.sha256(b'abc').hexdigest())
            with patch.object(download, 'request') as request:
                self.assertEqual(download.download({'assets': [row]}, root, 10), 3)
                request.assert_not_called()

    def test_stream_larger_than_declared_is_rejected(self):
        import io
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = dict(path='sources/test/a.usda', repo='test/repo', revision='abc',
                       usda_path='a.usda', usda_bytes=2, usda_sha256='unused')
            with patch.object(download, 'request', return_value=io.BytesIO(b'abc')):
                with self.assertRaisesRegex(ValueError, 'exceeds'):
                    download.download({'assets': [row]}, root, 10)
            self.assertFalse(list(root.rglob('*.part')))

    def test_path_cannot_escape_data(self):
        for path in ('../escape', '/absolute', 'sources/../../escape'):
            with self.assertRaises(ValueError):
                download.local_path(Path('/tmp/data'), path)

    def test_training_export_preserves_metadata_and_filters_gray(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = dict(id='example', path='sources/nature/example.usda',
                       usda_sha256='digest', family='plants', license='CC-BY-4.0',
                       repo='Sandflow/sand3d-nature', revision='abc', usda_path='example.usda')
            (root / 'manifest.json').write_text(json.dumps({'assets': [row]}))
            output = root / 'voxels/nature/example.npz'
            output.parent.mkdir(parents=True)
            indices = np.array([[0, 1, 2], [255, 3, 4]], dtype=np.int32)
            np.savez_compressed(output, indices=indices, source_sha256='digest',
                                shape=[256, 4, 5], origin=[10, 20, 30], pitch=.1,
                                meters_per_unit=.001, up_axis='Y', resolution=256, solid=False,
                                rgb=[[255,0,0],[0,0,255]], alpha=[255,128], color_source=[1,1],
                                title='Example plant', title_source='usd.default_prim',
                                description='A plant.', description_source='dataset.prompt',
                                has_source_description=True, text_quality='source_description',
                                appearance_warnings='[]', format_version=2,
                                surface_mask=[True, True],
                                color_method='nearest_subdivided_surface_sample', scene_label='example_plant')
            records = export_training(root)
            self.assertEqual(records[0]['up_axis'], 'Y')
            self.assertEqual(records[0]['origin'], [10, 20, 30])
            training = json.loads((root / 'training.jsonl').read_text())
            self.assertEqual(training['title'], 'Example plant')
            self.assertEqual(training['caption_source'], 'dataset.prompt')
            self.assertEqual(training['npz_path'], 'voxels/nature/example.npz')
            with np.load(output, allow_pickle=False) as grid:
                gray = {key:grid[key] for key in grid.files}
            gray['rgb'] = np.array([[118,118,118],[118,118,118]], dtype=np.uint8)
            np.savez_compressed(output, **gray)
            self.assertEqual(export_training(root), [])
            self.assertEqual((root/'training.jsonl').read_text(), '')
            report = json.loads((root/'selection-report.json').read_text())
            self.assertEqual(report['excluded'][0]['reason'], 'gray_or_negligible_color')

    def test_world_transform_units_and_voxel_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'box.usda'
            stage = Usd.Stage.CreateNew(str(path))
            UsdGeom.SetStageMetersPerUnit(stage, 0.001)
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            parent = UsdGeom.Xform.Define(stage, '/object')
            parent.AddTranslateOp().Set(Gf.Vec3d(10, 20, 30))
            box = trimesh.creation.box(extents=[2, 4, 6])
            mesh = UsdGeom.Mesh.Define(stage, '/object/mesh')
            mesh.CreatePointsAttr(box.vertices.tolist())
            mesh.CreateFaceVertexCountsAttr([3] * len(box.faces))
            mesh.CreateFaceVertexIndicesAttr(box.faces.reshape(-1).tolist())
            stage.GetRootLayer().Save()
            loaded, meters, up = voxel.read_mesh(path)
            np.testing.assert_allclose(loaded.bounds, [[9, 18, 27], [11, 22, 33]])
            self.assertEqual(meters, 0.001)
            self.assertEqual(up, 'Z')
            surface = voxel.voxel_grid(loaded, 16, False)
            solid = voxel.voxel_grid(loaded, 16, True)
            self.assertGreater(len(solid['indices']), len(surface['indices']))
            centers = surface['indices'] * surface['pitch'] + surface['origin']
            self.assertLessEqual(np.max(np.abs(centers.min(axis=0) - loaded.bounds[0])), surface['pitch'] / 2)
            self.assertTrue((surface['shape'] <= 16).all())
            homogeneous = np.column_stack((surface['indices'], np.ones(len(centers))))
            np.testing.assert_allclose((homogeneous @ surface['grid_to_world'].T)[:, :3], centers)
            row = dict(id='box', path=path.name, usda_sha256=download.file_hash(path))
            job = (path.parent, row, 16, False)
            self.assertEqual(voxel.convert(job)['status'], 'generated')
            self.assertEqual(voxel.convert(job)['status'], 'cached')
            self.assertEqual(voxel.convert((path.parent, row, 24, False))['status'], 'generated')
            row['prompt'] = 'A newly described box.'
            self.assertEqual(voxel.convert((path.parent, row, 24, False))['status'], 'generated')


if __name__ == '__main__':
    unittest.main()
