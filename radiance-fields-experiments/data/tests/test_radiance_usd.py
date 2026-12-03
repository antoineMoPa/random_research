"""Verify authored materials and transforms survive the dataset adapter."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,UsdShade,Gf,Sdf
from radiance_cycle.usd import read_usd_mesh,ColorSource

class USDTests(unittest.TestCase):
    def test_world_transform_material_opacity_and_up_axis(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'test.usda'
            stage=Usd.Stage.CreateNew(str(path))
            UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
            mesh=UsdGeom.Mesh.Define(stage,'/triangle')
            mesh.CreatePointsAttr([(0,0,0),(1,0,0),(0,1,0)])
            mesh.CreateFaceVertexCountsAttr([3]);mesh.CreateFaceVertexIndicesAttr([0,1,2])
            mesh.AddTranslateOp().Set(Gf.Vec3d(2,3,4))
            material=UsdShade.Material.Define(stage,'/material')
            shader=UsdShade.Shader.Define(stage,'/material/shader')
            shader.CreateIdAttr('UsdPreviewSurface')
            shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.8,0.1,0.05))
            shader.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(0.4)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
            stage.GetRootLayer().Save()
            result,_,axis=read_usd_mesh(path)
            np.testing.assert_allclose(result.bounds,[[2,3,4],[3,4,4]])
            np.testing.assert_allclose(result.metadata['rgba_linear'],np.tile([0.8,0.1,0.05,0.4],(3,1)),atol=1e-7)
            self.assertTrue((result.metadata['color_source']==ColorSource.MATERIAL).all())
            self.assertEqual(axis,'Z')
