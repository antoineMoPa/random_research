from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sand3d_materials import ColorSource, linear_rgb_to_srgb, mesh_surface_attributes
from sand3d_metadata import training_text
from voxelize_sand3d import read_mesh, voxel_grid


def box_mesh(stage, path, offset=0):
    box = trimesh.creation.box()
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr((box.vertices + [offset, 0, 0]).tolist())
    mesh.CreateFaceVertexCountsAttr([3] * len(box.faces))
    mesh.CreateFaceVertexIndicesAttr(box.faces.reshape(-1).tolist())
    return mesh, box.faces


def material(stage, path, rgb, opacity=1):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + '/shader')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    shader.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(opacity)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return mat, shader


class ColorTests(unittest.TestCase):
    def test_linear_color_mapping(self):
        np.testing.assert_allclose(linear_rgb_to_srgb(np.array([0, .0031308, .5, 1])),
                                   [0, .040449936, .735356983, 1], atol=1e-7)

    def test_material_colors_alpha_and_solid_fill(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'red_and_blue.usda'
            stage = Usd.Stage.CreateNew(str(path))
            for label, offset, rgb, alpha in [('red',0,[1,0,0],.25),('blue',3,[0,0,1],1)]:
                mesh, _ = box_mesh(stage, '/'+label, offset)
                mat, _ = material(stage, '/materials/'+label, rgb, alpha)
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
            stage.GetRootLayer().Save()
            mesh, _, _ = read_mesh(path)
            for solid in (False, True):
                grid = voxel_grid(mesh, 24, solid)
                centers = grid['origin'] + grid['indices'] * grid['pitch']
                left = centers[:,0] < 1.5
                np.testing.assert_array_equal(np.unique(grid['rgb'][left], axis=0), [[255,0,0]])
                np.testing.assert_array_equal(np.unique(grid['rgb'][~left], axis=0), [[0,0,255]])
                self.assertTrue((grid['alpha'][left] == 64).all())
                self.assertTrue((grid['alpha'][~left] == 255).all())
                self.assertTrue((grid['color_source'] == ColorSource.MATERIAL).all())
                if solid:
                    self.assertTrue((~grid['surface_mask']).any())

    def test_display_color_and_uncolored_provenance(self):
        stage = Usd.Stage.CreateInMemory()
        mesh, triangles = box_mesh(stage, '/plain')
        rgba, source, _ = mesh_surface_attributes(mesh, triangles, np.arange(len(triangles)), {})
        self.assertTrue((source == ColorSource.FALLBACK).all())
        mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([Gf.Vec3f(.5, .2, .1)])
        mesh.CreateDisplayOpacityPrimvar(UsdGeom.Tokens.constant).Set([.5])
        rgba, source, _ = mesh_surface_attributes(mesh, triangles, np.arange(len(triangles)), {})
        self.assertTrue((source == ColorSource.DISPLAY_COLOR).all())
        np.testing.assert_allclose(rgba[0,0], [.5,.2,.1,.5])
        indexed = mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)
        indexed.Set([Gf.Vec3f(1,0,0),Gf.Vec3f(0,1,0)])
        indexed.SetIndices([0,1] * 4)
        rgba, _, _ = mesh_surface_attributes(mesh, triangles, np.arange(len(triangles)), {})
        np.testing.assert_allclose(rgba[:,:,0], (triangles % 2 == 0))

    def test_subset_material_and_unsupported_texture_are_explicit(self):
        stage = Usd.Stage.CreateInMemory()
        mesh, triangles = box_mesh(stage, '/box')
        red, _ = material(stage, '/materials/red', [1,0,0])
        blue, shader = material(stage, '/materials/blue', [0,0,1])
        binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
        binding.Bind(red)
        subset = binding.CreateMaterialBindSubset('blue_faces', list(range(6)))
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(blue)
        rgba, sources, _ = mesh_surface_attributes(mesh, triangles, np.arange(len(triangles)), {})
        np.testing.assert_allclose(rgba[0,0,:3], [0,0,1])
        np.testing.assert_allclose(rgba[-1,0,:3], [1,0,0])
        texture = UsdShade.Shader.Define(stage, '/materials/texture')
        texture.CreateIdAttr('UsdUVTexture')
        texture.CreateOutput('rgb', Sdf.ValueTypeNames.Float3)
        shader.GetInput('diffuseColor').ConnectToSource(texture.ConnectableAPI(), 'rgb')
        _, sources, warnings = mesh_surface_attributes(mesh, triangles, np.arange(len(triangles)), {})
        self.assertTrue((sources[:6] == ColorSource.UNSUPPORTED_SHADER).all())
        self.assertTrue(warnings)

    def test_training_text_provenance(self):
        row = dict(id='nature-1', subject='red-fern', prompt='A red fern on soil.')
        text = training_text(row, 'plant')
        self.assertEqual(text['title'], 'red fern')
        self.assertEqual(text['description'], row['prompt'])
        self.assertEqual(text['description_source'], 'dataset.prompt')
        self.assertTrue(text['has_source_description'])
        text = training_text(dict(id='objaverse-1', attribution='"TV Tower" by Author'), 'spire')
        self.assertEqual(text['title'], 'TV Tower')
        self.assertEqual(text['description_source'], 'generated_template')
        self.assertEqual(text['text_quality'], 'title_only')
        text = training_text(dict(id='cad-1', family='111'), 'part')
        self.assertEqual(text['title_source'], 'asset_id')
        self.assertEqual(text['text_quality'], 'identifier_only')


if __name__ == '__main__':
    unittest.main()
