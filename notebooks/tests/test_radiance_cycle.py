import tempfile
import unittest
from pathlib import Path
import torch
from radiance_cycle.core import Config,Cycle,STAGES,FACES,render_field,ray_samples,save_modules,load_module,field_loss

class RadianceCycleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        torch.set_num_threads(2)
        self.config=Config(text_dim=12,image_side=4,field_side=4,tokens=4,width=8,heads=2,blocks=1)

    def test_render_step_invariance_and_axis_parallel_misses(self):
        field=torch.zeros(1,4,4,4,4)
        field[...,:3]=torch.tensor([0.7,0.2,0.1])
        field[...,3]=0.3
        a=render_field(field,0,0,8,32)
        b=render_field(field,0,0,8,128)
        # Constant slab integration is stable under a 4x step-count change.
        torch.testing.assert_close(a,b,atol=0.003,rtol=0.003)
        _,delta=ray_samples(0,0,32,32,'cpu')
        self.assertTrue((delta==0).any())
        self.assertTrue(torch.isfinite(a).all())

    def test_face_names_match_camera_positions(self):
        axes={'X':0,'Y':1,'Z':2}
        for name,yaw,pitch in FACES:
            points,_=ray_samples(yaw,pitch,1,32,'cpu')
            sign=1 if name[0]=='+' else -1
            self.assertGreater(float(points[0,0,axes[name[1]]])*sign,0.9)

    def test_renderer_world_axes(self):
        field=torch.zeros(1,8,8,8,4)
        field[:,5:,:,:,:3]=torch.tensor([1.,0.,0.])
        field[:,5:,:,:,3]=0.8
        # Camera at -Z: increasing world X projects to the left.
        image=render_field(field,180,0,16)
        self.assertGreater(float(image[0,:,:8,0].mean()),float(image[0,:,8:,0].mean()))

    def test_all_stage_gradients_and_independent_exports(self):
        model=Cycle(self.config)
        x=torch.randn(2,12)
        outputs=model(x)
        targets=[torch.rand_like(v) for v in outputs.values()]
        loss=sum(field_loss(v,t) if name=='multiview_to_field' else (v-t).square().mean()
                 for (name,v),t in zip(outputs.items(),targets))
        loss.backward()
        for stage in model.stages.values():
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in stage.parameters()))
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in stage.parameters()),0)
        model.eval()
        with tempfile.TemporaryDirectory() as directory:
            save_modules(model,directory)
            value=x
            for name in STAGES:
                module=load_module(Path(directory)/f'{name}.pt')
                value=module(value)
                torch.testing.assert_close(value,outputs[name])
        torch.testing.assert_close(model.run(outputs['multiview_to_field'],start='field_to_image'),outputs['image_to_text'])

    def test_independent_stage_rejects_wrong_shape(self):
        with self.assertRaises(ValueError):
            Cycle(self.config).stages['field_to_image'](torch.rand(1,12))

if __name__=='__main__':
    unittest.main()
