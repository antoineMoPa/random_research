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

    def test_final_embedding_loss_reaches_every_stage(self):
        model=Cycle(self.config)
        embedding=torch.randn(2,12)
        final=model(embedding)['image_to_text']
        (final-embedding).square().mean().backward()
        for name,stage in model.stages.items():
            gradient=sum(float(p.grad.abs().sum()) for p in stage.parameters() if p.grad is not None)
            self.assertGreater(gradient,0,msg=f'Final embedding loss is disconnected from {name}')

    def test_first_joint_step_updates_every_stage_with_one_optimizer(self):
        from unittest.mock import patch
        from radiance_cycle.experiment import train_cycle
        seed=911
        torch.manual_seed(seed)
        initial=Cycle(self.config).state_dict()
        data={'text':torch.randn(2,12),'image':torch.rand(2,4,4,3),
              'multiview':torch.rand(2,8,12,3),'field':torch.rand(2,4,4,4,4)}
        with tempfile.TemporaryDirectory() as directory,patch('radiance_cycle.experiment.preview'):
            model,history=train_cycle(data,self.config,directory,steps=1,seed=seed)
            saved=torch.load(Path(directory)/'joint-00001/training.pt',weights_only=True)
            self.assertEqual(saved['training_mode'],'full_chain')
            self.assertEqual(history[0]['phase'],'joint')
            self.assertEqual(len(saved['optimizer']['param_groups']),1)
            for state in saved['optimizer']['state'].values():
                self.assertEqual(float(state['step']),1)
            updated=model.state_dict()
            for name in STAGES:
                keys=[k for k in initial if k.startswith('stages.'+name+'.')]
                self.assertTrue(any(not torch.equal(initial[k],updated[k]) for k in keys),name)

    def test_pretraining_uses_teacher_inputs_then_preserves_optimizer(self):
        from unittest.mock import patch
        from radiance_cycle.experiment import train_cycle,cycle_losses
        model=Cycle(self.config)
        data={'text':torch.randn(2,12),'image':torch.rand(2,4,4,3),
              'multiview':torch.rand(2,8,12,3),'field':torch.rand(2,4,4,4,4)}
        _,teacher=cycle_losses(model,data,teacher_inputs=True)
        torch.testing.assert_close(teacher['image_to_multiview'],model.stages['image_to_multiview'](data['image']))
        with tempfile.TemporaryDirectory() as directory,patch('radiance_cycle.experiment.preview'):
            _,history=train_cycle(data,self.config,directory,steps=2,pretrain_steps=1,checkpoint_every=2)
            before=torch.load(Path(directory)/'pretrain-00001/training.pt',weights_only=True)
            after=torch.load(Path(directory)/'joint-00002/training.pt',weights_only=True)
            self.assertEqual([r['phase'] for r in history],['pretrain','joint'])
            self.assertEqual(after['training_mode'],'pretrain_then_joint')
            self.assertEqual(float(history[0]['image_cycle']),0)
            for key,state in after['optimizer']['state'].items():
                self.assertEqual(float(before['optimizer']['state'][key]['step']),1)
                self.assertEqual(float(state['step']),2)

    def test_original_staged_recipe_matches_reference_updates(self):
        from unittest.mock import patch
        from radiance_cycle.experiment import train_cycle,cycle_losses
        data={'text':torch.randn(2,12),'image':torch.rand(2,4,4,3),
              'multiview':torch.rand(2,8,12,3),'field':torch.rand(2,4,4,4,4)}
        seed=711
        torch.manual_seed(seed)
        reference=Cycle(self.config)
        for teacher,lr in [(True,.002),(False,.0002)]:
            optimizer=torch.optim.Adam(reference.parameters(),lr=lr)
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                losses,_=cycle_losses(reference,data,teacher_inputs=teacher)
                loss=sum(losses.values())
                if not teacher:
                    local,_=cycle_losses(reference,data,teacher_inputs=True)
                    loss=loss+0.5*sum(local.values())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(reference.parameters(),1.0)
                optimizer.step()
        with tempfile.TemporaryDirectory() as directory,patch('radiance_cycle.experiment.preview'):
            actual,_=train_cycle(data,self.config,directory,steps=4,pretrain_steps=2,lr=.002,
                joint_lr=.0002,reset_joint_optimizer=True,joint_teacher_weight=.5,seed=seed,checkpoint_every=4,
                save_initial_checkpoint=False)
            saved=torch.load(Path(directory)/'joint-00004/training.pt',weights_only=True)
            self.assertFalse((Path(directory)/'pretrain-00001').exists())
            self.assertTrue((Path(directory)/'pretrain-00002/training.pt').exists())
            self.assertEqual(saved['optimizer']['param_groups'][0]['lr'],.0002)
            self.assertEqual({int(v['step']) for v in saved['optimizer']['state'].values()},{2})
            for name,value in reference.state_dict().items():
                torch.testing.assert_close(actual.state_dict()[name],value,atol=0,rtol=0)

    def test_physical_loss_uses_cube_face_camera_and_grid_tile(self):
        from unittest.mock import patch
        from radiance_cycle.experiment import physical_view_loss
        grid=torch.zeros(1,8,12,3)
        for i in range(6):
            row,col=divmod(i,3)
            grid[:,row*4:(row+1)*4,col*4:(col+1)*4]=(i+1)/7
        field=torch.zeros(1,4,4,4,4)
        for i,(_,yaw,pitch) in enumerate(FACES):
            with patch('radiance_cycle.experiment.render_field',return_value=torch.full((1,4,4,3),(i+1)/7)) as render:
                self.assertEqual(float(physical_view_loss(field,grid,i)),0)
                render.assert_called_once_with(field,yaw,pitch,side=4,steps=64)

    def test_physical_render_loss_gradients_reach_field_and_upstream_stages(self):
        from radiance_cycle.experiment import cycle_losses
        model=Cycle(self.config)
        data={'text':torch.randn(2,12),'image':torch.rand(2,4,4,3),
              'multiview':torch.rand(2,8,12,3),'field':torch.rand(2,4,4,4,4)}
        loss,_=cycle_losses(model,data,physical_face=0,physical_steps=16)
        loss['physical_render'].backward()
        for name in STAGES[:3]:
            gradient=sum(float(p.grad.abs().sum()) for p in model.stages[name].parameters() if p.grad is not None)
            self.assertGreater(gradient,0,name)
        for name in STAGES[3:]:
            self.assertTrue(all(p.grad is None for p in model.stages[name].parameters()),name)
        model.zero_grad(set_to_none=True)
        local,_=cycle_losses(model,data,teacher_inputs=True,physical_face=1,physical_steps=16)
        local['physical_render'].backward()
        self.assertTrue(all(p.grad is None for p in model.stages['image_to_multiview'].parameters()))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.stages['multiview_to_field'].parameters()),0)

    def test_foreground_balancing_is_independent_of_silhouette_size(self):
        from radiance_cycle.experiment import image_reconstruction_loss
        from radiance_cycle.core import BACKGROUND
        target=torch.tensor(BACKGROUND).expand(2,4,4,3).clone()
        target[0,0,0]=1
        target[1,:2]=1
        prediction=target.clone()
        foreground=(target-target.new_tensor(BACKGROUND)).abs().amax(-1)>1e-5
        prediction[foreground]+=0.2
        prediction[~foreground]+=0.1
        loss=image_reconstruction_loss(prediction,target,True)
        self.assertAlmostEqual(float(loss),0.5*(0.04+0.01),places=6)
        empty=torch.tensor(BACKGROUND).expand(1,4,4,3).clone()
        self.assertAlmostEqual(float(image_reconstruction_loss(empty+0.1,empty,True)),0.01,places=6)

    def test_six_object_sampling_includes_surface_for_every_object(self):
        from radiance_cycle.experiment import sample_field_indices
        train_ids=torch.arange(1,100)
        occupied=[torch.tensor([i+1]) for i in range(6)]
        objects,points=sample_field_indices(occupied,train_ids,120)
        for i in range(6):
            selected=points[objects==i]
            self.assertEqual(len(selected),20)
            self.assertGreaterEqual(int((selected==i+1).sum()),10)
        self.assertTrue(torch.isin(points,train_ids).all())

    def test_independent_stage_rejects_wrong_shape(self):
        with self.assertRaises(ValueError):
            Cycle(self.config).stages['field_to_image'](torch.rand(1,12))

if __name__=='__main__':
    unittest.main()
