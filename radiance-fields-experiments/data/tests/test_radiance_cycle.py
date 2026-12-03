import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import torch
from radiance_cycle.core import Config,Cycle,STAGES,FACES,render_field,ray_samples,save_modules,load_module,field_loss

from radiance_cycle.experiment import train_cycle, continue_joint, residual_scores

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

    def test_post_joint_preserves_adam_and_matches_uninterrupted_training(self):
        data = dict(text=torch.randn(2,12), image=torch.rand(2,4,4,3),
                    multiview=torch.rand(2,8,12,3), field=torch.rand(2,4,4,4,4))
        with tempfile.TemporaryDirectory() as temp, patch('radiance_cycle.experiment.preview'):
            root = Path(temp)
            full, _ = train_cycle(data, self.config, root/'full', teacher_steps=1,
                                  joint_steps=3, report_every=3)
            train_cycle(data, self.config, root/'split', teacher_steps=1,
                        joint_steps=1, report_every=1)
            source = root/'split/joint-00001'
            original = (source/'training.pt').read_bytes()
            resumed, history = continue_joint(data, self.config, source, root/'post',
                                             steps=2, report_every=2)
            for name, value in full.state_dict().items():
                torch.testing.assert_close(value, resumed.state_dict()[name], rtol=0, atol=0)
            saved = torch.load(root/'post/post_joint-00002/training.pt', weights_only=True)
            self.assertEqual(saved['optimizer']['param_groups'][0]['lr'], 0.0002)
            self.assertTrue(all(int(s['step']) == 3 for s in saved['optimizer']['state'].values()))
            self.assertEqual([r['phase'] for r in history],
                             ['independent', 'joint', 'post_joint', 'post_joint'])
            self.assertEqual(original, (source/'training.pt').read_bytes())
            for stage in STAGES:
                torch.testing.assert_close(load_module(root/'post/post_joint-00002'/f'{stage}.pt').state_dict(),
                                           resumed.stages[stage].state_dict())
            for destination in (source, source.parent, source/'nested', source.parent/'sibling'):
                with self.assertRaisesRegex(ValueError, 'separate'):
                    continue_joint(data, self.config, source, destination, steps=1)
            with self.assertRaisesRegex(ValueError, 'joint checkpoint'):
                continue_joint(data, self.config, root/'split/independent-00001', root/'invalid', steps=1)
            with self.assertRaisesRegex(ValueError, 'configuration'):
                continue_joint(data, Config(), source, root/'invalid', steps=1)

    def test_independent_stage_rejects_wrong_shape(self):
        with self.assertRaises(ValueError):
            Cycle(self.config).stages['field_to_image'](torch.rand(1,12))

class ResidualScoresTests(unittest.TestCase):
    def test_constant_bias_has_error_but_no_high_frequency_residual(self):
        target = torch.zeros(2, 6, 6, 3)
        scores = residual_scores(target+0.2, target, torch.ones(2,6,6,dtype=torch.bool))
        self.assertAlmostEqual(scores['rmse'], 0.2, places=6)
        self.assertEqual(scores['difference_rms'], 0)

    def test_checkerboard_residual_increases_difference_score(self):
        target = torch.zeros(6, 6, 3)
        grid = torch.arange(6)[:,None] + torch.arange(6)[None,:]
        prediction = (grid%2)[...,None].expand(6,6,3).float()*0.2
        scores = residual_scores(prediction, target, torch.ones(6,6,dtype=torch.bool))
        self.assertAlmostEqual(scores['difference_rms'], 0.2, places=6)

    def test_mask_excludes_foreground_boundary(self):
        target = torch.zeros(6, 6, 3)
        prediction = target.clone(); prediction[:,3:] = 0.2
        mask = torch.zeros(6,6,dtype=torch.bool); mask[:,:3] = True
        self.assertEqual(residual_scores(prediction,target,mask)['difference_rms'], 0)
        with self.assertRaisesRegex(ValueError,'contain pixels'):
            residual_scores(prediction,target,torch.zeros_like(mask))


if __name__=='__main__':
    unittest.main()
