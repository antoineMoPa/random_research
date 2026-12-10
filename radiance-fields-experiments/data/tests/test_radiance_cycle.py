import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch
from pathlib import Path
import torch
from radiance_cycle.core import Config,Cycle,STAGES,FACES,render_field,ray_samples,save_modules,load_module,field_loss

from radiance_cycle.backgrounds import PATTERNED_RECIPE, backdrop, training_images
from radiance_cycle.deformation import LARGE_WAVE_RECIPE, coordinate_grid, deformation_targets
from radiance_cycle.experiment import (train_cycle, continue_joint, growth_batch_rows, noise_diagnostics,
                                       residual_scores, subset_training_entries)
from radiance_cycle.framing import RECIPE as FRAMING_RECIPE, draw_framing, scale_source
from radiance_cycle.image_pose import EXPANDED_RECIPE, angle_growth_recipe, pose_angles, pose_transforms

class RadianceCycleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        torch.set_num_threads(2)
        self.config=Config(text_dim=12,image_side=4,field_side=4,tokens=4,width=8,heads=2,blocks=1)

    def test_entry_minibatch_preserves_independent_overlay_pool(self):
        entries = torch.arange(5)
        data = {'text': entries[:, None], 'field': entries[:, None],
                'text_variants': entries[None, :, None],
                'orbit_source_bank': entries[None, None, :, None],
                'source_overlay_rgba': entries[:, None],
                'source_overlay_weights': torch.eye(5)}
        batch = subset_training_entries(data, torch.tensor([4, 1]))
        self.assertEqual(batch['text'][:, 0].tolist(), [4, 1])
        self.assertEqual(batch['text_variants'][0, :, 0].tolist(), [4, 1])
        self.assertEqual(batch['orbit_source_bank'][0, 0, :, 0].tolist(), [4, 1])
        self.assertEqual(batch['source_overlay_rgba'][:, 0].tolist(), list(range(5)))
        self.assertEqual(tuple(batch['source_overlay_weights'].shape), (2, 5))

    def test_new_objects_receive_mesh_sources_not_parent_generated_orbits(self):
        for _ in range(5):
            recycled = growth_batch_rows(110, 100, 8, True, 'cpu')
            mesh = growth_batch_rows(110, 100, 8, False, 'cpu')
            self.assertEqual(len(recycled), 8)
            self.assertTrue((recycled < 100).all())
            self.assertEqual(int((mesh >= 100).sum()), 4)
            self.assertEqual(len(mesh.unique()), 8)

    def test_quality_diagnostics_process_every_entry_in_bounded_batches(self):
        model = Cycle(self.config).eval()
        inputs = torch.randn(10, self.config.text_dim)
        image = torch.tensor([0.068, 0.073, 0.101]).expand(10, 4, 4, 3).clone()
        image[:, :2, :2] = 0.7
        data = {'text': inputs, 'image': image, 'heldout': image[:, None].expand(-1, 3, -1, -1, -1),
                'specs': [{'name': str(i)} for i in range(10)]}
        calls = []
        hook = model.register_forward_pre_hook(lambda _, args: calls.append(len(args[0])))
        try:
            report = noise_diagnostics(model, data)
        finally:
            hook.remove()
        self.assertEqual(calls, [8, 2])
        self.assertEqual(set(report), {str(i) for i in range(10)})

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

    def test_deformation_replay_matches_targets_and_varies_source(self):
        side = 9
        fields = torch.zeros(2, side, side, side, 4)
        fields[:, 2:7, 2:7, 3:7] = torch.tensor([0.8, 0.2, 0.4, 0.95])
        recipe = dict(LARGE_WAVE_RECIPE, replay_steps=216)
        data = dict(field=fields, image=torch.zeros(2, side, side, 3),
                    deformation_pose_transforms=pose_transforms(pose_angles(2, EXPANDED_RECIPE)),
                    deformation_object_heights=torch.ones(2), pose_shift_fraction=0.0575)
        xyz = coordinate_grid(fields)
        for step in (1, 216):
            old_source, old_targets = deformation_targets(
                dict(data, deformation_recipe=LARGE_WAVE_RECIPE), step, xyz)
            source, targets = deformation_targets(dict(data, deformation_recipe=recipe), step + 216, xyz)
            for actual, expected in zip(targets, old_targets):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertFalse(torch.equal(source, old_source))

    def test_patterned_backgrounds_resample_and_preserve_opaque_foreground(self):
        side = 64
        draws = torch.zeros(2, 11)
        draws[:, 3:6] = 1
        draws[:, 6] = torch.tensor([0.7, 0.9])
        first = backdrop(draws, side, recipe=PATTERNED_RECIPE, generator=torch.Generator().manual_seed(1))
        second = backdrop(draws, side, recipe=PATTERNED_RECIPE, generator=torch.Generator().manual_seed(2))
        self.assertFalse(torch.equal(first[0], second[0]))
        self.assertGreater(first[0].unique().numel(), 1000)
        stripe = first[1, 0, :, 0]
        widths = torch.where(stripe[1:] != stripe[:-1])[0].diff()
        self.assertGreater(widths.unique().numel(), 1)
        self.assertTrue(((widths >= 2) & (widths <= 12)).all())

        images = torch.rand(16, side, side, 3)
        clear = torch.ones(16, side, side, 1)
        clear[:, 8:-8, 8:-8] = 0
        source = training_images(images, clear, 10, recipe=PATTERNED_RECIPE)
        replay = training_images(images, clear, 226, recipe=PATTERNED_RECIPE)
        self.assertTrue(torch.equal(source[:, 8:-8, 8:-8], images[:, 8:-8, 8:-8]))
        self.assertFalse(torch.equal(source, replay))

    def test_source_scale_and_camera_fov_change_apparent_size(self):
        field = torch.zeros(2, 12, 12, 12, 4)
        field[:, 3:9, 3:9, 3:9] = torch.tensor([0.8, 0.2, 0.4, 0.95])
        _, alpha = render_field(field, 0, 0, 32, fov=torch.tensor(FRAMING_RECIPE['fov_degrees']),
                                return_alpha=True)
        self.assertGreater(float(alpha[0].sum()), float(alpha[1].sum()))
        pair = alpha[:1, ..., None].expand(2, -1, -1, 4)
        zoomed = scale_source(pair, torch.tensor(FRAMING_RECIPE['scale']))
        self.assertGreater(float(zoomed[1, ..., 3].sum()), float(zoomed[0, ..., 3].sum()))
        scales, fovs = draw_framing(100, torch.Generator().manual_seed(3))
        self.assertTrue(((0.9 <= scales) & (scales <= 1.1)).all())
        self.assertTrue(((36 <= fovs) & (fovs <= 44)).all())

    def test_angle_growth_keeps_parent_views_and_adds_wider_ones(self):
        previous = pose_angles(12, EXPANDED_RECIPE)
        for round_number, count, bound in ((1, 11, 22.77), (2, 12, 25.047)):
            recipe = angle_growth_recipe(round_number)
            current = pose_angles(12, recipe)
            self.assertEqual(current.shape, (12, count, 3))
            self.assertEqual(recipe['max_angle_degrees'], bound)
            self.assertTrue(torch.equal(previous, current[:, :previous.shape[1]]))
            self.assertGreater(current[:, previous.shape[1]:].abs().amax().item(), previous.abs().amax().item())
            previous = current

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

    def test_widened_field_preserves_predictions_and_loads_as_a_standalone_stage(self):
        parent = Cycle(self.config).eval()
        model = Cycle(self.config.with_field_width(12)).eval()
        model.load_widened_field(parent)
        text = torch.randn(3, self.config.text_dim)
        with torch.no_grad():
            expected = parent(text)
            torch.testing.assert_close(model(text), expected, atol=2e-7, rtol=2e-6)
            with tempfile.TemporaryDirectory() as directory:
                save_modules(model, directory)
                field = load_module(Path(directory) / 'multiview_to_field.pt')
                self.assertEqual(field.width, 12)
                torch.testing.assert_close(field(expected['image_to_multiview']),
                                           expected['multiview_to_field'])
        for name in STAGES:
            if name != 'multiview_to_field':
                torch.testing.assert_close(model.stages[name].state_dict(),
                                           parent.stages[name].state_dict(), rtol=0, atol=0)

    def test_independent_stage_rejects_wrong_shape(self):
        with self.assertRaises(ValueError):
            Cycle(self.config).stages['field_to_image'](torch.rand(1,12))

    def test_doubled_grid_copies_rgb_and_rescales_opacity(self):
        parent = Cycle(self.config).eval()
        model = Cycle(replace(self.config, field_side=8)).eval()
        model.load_finer_field(parent)
        with torch.no_grad():
            views = torch.rand(2, 8, 12, 3)
            coarse = parent.run(views, start='multiview_to_field', end='multiview_to_field')
            fine = model.run(views, start='multiview_to_field', end='multiview_to_field')
            expected = coarse.repeat_interleave(2, 1).repeat_interleave(2, 2).repeat_interleave(2, 3)
            torch.testing.assert_close(fine[..., :3], expected[..., :3])
            opacity = expected[..., 3]
            scaled = (3 / 7) * opacity
            torch.testing.assert_close(fine[..., 3], scaled / (1 - opacity + scaled))
            expected[..., 3] = scaled
            old_image = parent.run(coarse, start='field_to_image', end='field_to_image')
            new_image = model.run(expected, start='field_to_image', end='field_to_image')
            torch.testing.assert_close(old_image, new_image)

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


class CapacitySweepTests(unittest.TestCase):
    def test_deadline_stops_before_any_optimizer_update(self):
        from radiance_cycle.experiment import train_direct
        config=Config(text_dim=12,image_side=4,field_side=4,tokens=4,width=8,heads=2,blocks=1)
        data=dict(text=torch.randn(2,12),image=torch.rand(2,4,4,3),
                  multiview=torch.rand(2,8,12,3),field=torch.rand(2,4,4,4,4))
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(TimeoutError,'time limit'):
                train_cycle(data,config,directory,teacher_steps=1,joint_steps=1,deadline=0)
            saved=torch.load(Path(directory)/'time-limit.pt',weights_only=True)
            self.assertEqual(saved['step'],0)
            self.assertEqual(saved['phase'],'independent')
            self.assertEqual(saved['optimizer']['state'],{})
        with self.assertRaisesRegex(TimeoutError,'time limit'):
            train_direct(data,config,steps=1,deadline=0)

    def test_two_weak_gains_are_required_for_the_stop_rule(self):
        from radiance_cycle.capacity_sweep import diminishing_returns
        weak=dict(status='complete',mean_image_gain=0.3,physical_gain=0.1)
        self.assertFalse(diminishing_returns([weak]))
        self.assertTrue(diminishing_returns([weak,weak]))
        strong=dict(status='complete',mean_image_gain=0.6,physical_gain=0.1)
        self.assertFalse(diminishing_returns([weak,strong]))
        physical=dict(status='complete',mean_image_gain=0.1,physical_gain=0.3)
        self.assertFalse(diminishing_returns([weak,physical]))

    def test_generated_versions_keep_the_predecessor_path_and_views(self):
        import shutil,nbformat
        from radiance_cycle.capacity_sweep import create_notebook,next_config,parameter_counts
        reference=Config(image_side=64,field_side=32,tokens=8,width=72,heads=4,blocks=2)
        config=next_config(reference)
        self.assertEqual(config.width,104)
        ratio=parameter_counts(config)['total']/parameter_counts(reference)['total']
        self.assertLess(abs(ratio-1.5),0.01)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);folder=root/'radiance-fields-experiments';folder.mkdir()
            shutil.copy2(Path(__file__).resolve().parents[2]/'000002.ipynb',folder/'000002.ipynb')
            path=create_notebook(root,3,2,config,reference,'test-commit')
            n=nbformat.read(path,4)
            self.assertIn("LOCKED_RUN = SUPPORT / '2/runs/width72'",n.cells[1].source)
            self.assertIn('width-72 predictions, and width-104 predictions',n.cells[11].source)
            self.assertIn('deadline=TRAINING_DEADLINE',n.cells[9].source)
            self.assertTrue(all(c.execution_count is None and not c.outputs for c in n.cells if c.cell_type=='code'))


class TrainingRecipeSweepTests(unittest.TestCase):
    def test_reduced_lr_reaches_joint_training_and_continuation(self):
        config=Config(text_dim=12,image_side=4,field_side=4,tokens=4,width=8,heads=2,blocks=1)
        data=dict(text=torch.randn(2,12),image=torch.rand(2,4,4,3),
                  multiview=torch.rand(2,8,12,3),field=torch.rand(2,4,4,4,4))
        with tempfile.TemporaryDirectory() as directory, patch('radiance_cycle.experiment.preview'):
            root=Path(directory)
            train_cycle(data,config,root/'stages',teacher_steps=1,joint_steps=1,lr=0.0005,report_every=1)
            continue_joint(data,config,root/'stages/joint-00001',root/'post',steps=1,report_every=1)
            saved=torch.load(root/'post/post_joint-00001/training.pt',weights_only=True)
            self.assertEqual(saved['optimizer']['param_groups'][0]['lr'],0.00005)
            self.assertTrue(all(int(v['step'])==2 for v in saved['optimizer']['state'].values()))

    def test_extra_condition_cannot_reset_the_original_deadline(self):
        import json
        from radiance_cycle.capacity_sweep import training_sweep
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);folder=root/'radiance-fields-experiments/data/training-sweep'
            folder.mkdir(parents=True)
            (folder/'summary.json').write_text(json.dumps(dict(status='complete',hard_deadline_epoch=100)))
            with patch('radiance_cycle.capacity_sweep.subprocess.check_output',return_value='test-commit\n'):
                with self.assertRaisesRegex(ValueError,'original hard deadline'):
                    training_sweep(root,200,extra_recipe=(148,0.0005,1))

    def test_generated_lr_and_budget_conditions_have_valid_display_calls(self):
        import ast,json,shutil,nbformat
        from radiance_cycle.capacity_sweep import create_training_notebook
        config=Config(image_side=64,field_side=32,tokens=8,width=104,heads=4,blocks=2)
        from dataclasses import asdict
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);folder=root/'radiance-fields-experiments';(folder/'data/3').mkdir(parents=True)
            shutil.copy2(Path(__file__).resolve().parents[2]/'000002.ipynb',folder/'000002.ipynb')
            (folder/'data/3/provenance.json').write_text(json.dumps(dict(config=asdict(config))))
            path,_,parent=create_training_notebook(root,5,104,0.0005,2,'test-commit')
            n=nbformat.read(path,4)
            self.assertEqual(parent,3)
            self.assertIn('EACH_STAGE_PRETRAIN_STEPS = 3500',n.cells[1].source)
            self.assertIn('EXTRA_FULL_CHAIN_STEPS = 3500',n.cells[1].source)
            self.assertIn('PRETRAIN_LR = 0.0005',n.cells[1].source)
            self.assertIn('lr=PRETRAIN_LR',n.cells[9].source)
            self.assertNotIn('train_direct(',n.cells[8].source)
            for c in n.cells:
                if c.cell_type=='code':
                    for call in ast.walk(ast.parse(c.source)):
                        if isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id=='str':
                            self.assertEqual(call.keywords,[])
            self.assertIn('reference_label=BASE_LABEL',n.cells[12].source)


class ObjectCountQualityTests(unittest.TestCase):
    def test_gate_accepts_exactly_fifteen_percent_linear_error(self):
        from radiance_cycle.object_series import physical_quality_gate, ERROR_KEY
        base={name:{ERROR_KEY:0.1} for name in ('A','B')}
        candidate={name:{ERROR_KEY:0.115} for name in ('A','B','C')}
        result=physical_quality_gate(base,candidate)
        self.assertTrue(result['passed'])
        self.assertAlmostEqual(result['allowed_psnr_loss_db'],1.213956807,places=7)

    def test_gate_rejects_single_object_regression_hidden_by_mean(self):
        from radiance_cycle.object_series import physical_quality_gate, ERROR_KEY
        base={name:{ERROR_KEY:0.1} for name in ('A','B')}
        candidate={'A':{ERROR_KEY:0.12},'B':{ERROR_KEY:0.01},'C':{ERROR_KEY:0.01}}
        result=physical_quality_gate(base,candidate)
        self.assertTrue(result['mean_passed'])
        self.assertFalse(result['passed'])
        self.assertEqual(result['failed_objects'],['A'])

    def test_gate_preserves_original_and_new_object_anchors(self):
        from radiance_cycle.object_series import physical_quality_gate, ERROR_KEY
        base={'A':{ERROR_KEY:0.1}}
        candidate={'A':{ERROR_KEY:0.116},'B':{ERROR_KEY:0.05}}
        result=physical_quality_gate(base,candidate,anchors={'A':0.1,'B':0.05})
        self.assertFalse(result['passed'])
        self.assertAlmostEqual(result['objects']['A']['limit'],0.115)
        with self.assertRaises(ValueError):physical_quality_gate(base,{'A':{ERROR_KEY:float('nan')}})
        with self.assertRaises(ValueError):physical_quality_gate(base,{},anchors={'A':0.1})

    def test_expired_object_run_starts_no_kernel(self):
        from radiance_cycle.object_series import execute_version
        with patch('radiance_cycle.object_series.subprocess.Popen') as start:
            self.assertEqual(execute_version(Path('/missing'),11,0),('deadline',0.0))
            start.assert_not_called()

    def test_object_notebook_uses_local_paths_and_deadlines(self):
        import shutil,nbformat,ast,json
        from radiance_cycle.object_series import create_notebook,add_deadline_controls
        source=Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);folder=root/'radiance-fields-experiments';folder.mkdir()
            shutil.copy2(source/'000010.ipynb',folder/'000010.ipynb')
            for name in ('10/provenance.json','radiance_cycle/assets.json'):
                target=folder/'data'/name;target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(source/'data'/name,target)
            path=create_notebook(root,11,('apple','bench_vise'));add_deadline_controls(path)
            n=nbformat.read(path,4)
            text='\n'.join(c.source for c in n.cells)
            self.assertIn("ARTIFACTS = SUPPORT / '11'",text)
            self.assertIn('RUN.mkdir(',text)
            self.assertIn('steps=COORD_TEXT_TO_FIELD_STEPS,batch=192, deadline=TRAINING_DEADLINE)',text)
            self.assertIn("EXTRA_OBJECTS = ('apple', 'bench_vise')",text)
            for c in n.cells:
                if c.cell_type=='code':
                    ast.parse(c.source);self.assertIsNone(c.execution_count);self.assertEqual(c.outputs,[])
            self.assertNotIn('reference_model',text)

    def test_resume_cannot_reset_deadline_or_cross_quality_failure(self):
        import json
        from radiance_cycle.object_series import run_series
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);folder=root/'radiance-fields-experiments/data/object-sweep'
            folder.mkdir(parents=True)
            state=dict(hard_deadline_epoch=100,status='stopped',runs=[dict(gate=dict(passed=False))])
            (folder/'summary.json').write_text(json.dumps(state))
            with self.assertRaisesRegex(ValueError,'original hard deadline'):
                run_series(root,200,resume=True)
            with self.assertRaisesRegex(ValueError,'quality failure'):
                run_series(root,100,resume=True)

    def test_expanded_dataset_preserves_original_targets_bit_exactly(self):
        from radiance_cycle.object_series import expanded_targets
        from dataclasses import asdict
        config=Config(text_dim=12,image_side=4,field_side=4,tokens=4,width=8,heads=2,blocks=1)
        keys=('text','image','multiview','field','heldout')
        original={k:torch.arange(8).reshape(4,2).float() for k in keys}
        original['specs']=[{'name':name} for name in ('Car','Bench','Streetlamp','Apple')]
        larger={k:torch.full((5,2),-99.) for k in keys}
        larger['specs']=[*original['specs'],{'name':'Bench vise'}]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'radiance-fields-experiments/data/10/runs/width104/dataset.pt'
            path.parent.mkdir(parents=True);torch.save(original,path)
            artifacts=root/'radiance-fields-experiments/data/11'
            with patch('radiance_cycle.data.build_dataset',return_value=larger):
                result=expanded_targets(root,config,artifacts,('apple','bench_vise'))
            for key in keys:
                self.assertTrue(torch.equal(result[key][:4],original[key]))
                self.assertTrue(torch.equal(result[key][4],torch.tensor([-99.,-99.])))
            again=expanded_targets(root,config,artifacts,('apple','bench_vise'))
            self.assertTrue(torch.equal(again['text'],result['text']))


class ContinuationBudgetTests(unittest.TestCase):
    def test_new_budget_keeps_prior_study_and_initial_anchors(self):
        import json
        from radiance_cycle.object_series import continue_study
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);prior=root/'radiance-fields-experiments/data/object-sweep';prior.mkdir(parents=True)
            state=dict(status='time_limit',runs=[dict(number=i,gate=dict(passed=True),elapsed_seconds=10) for i in range(11,16)])
            (prior/'summary.json').write_text(json.dumps(state));original=(prior/'summary.json').read_bytes()
            snapshot=dict(noise={'A':{'physical_novel_foreground_rmse':0.1}},anchors={'A':0.1,'B':0.2})
            (prior/'baseline.json').write_text(json.dumps(snapshot))
            with patch('radiance_cycle.object_series.time.time',return_value=2000),patch('radiance_cycle.object_series.run_additions',return_value='ready') as run:
                self.assertEqual(continue_study(root,6400,1000),'ready')
            self.assertEqual(original,(prior/'summary.json').read_bytes())
            new=json.loads((prior.parent/'object-sweep-2/baseline.json').read_text())
            self.assertEqual(new['initial_anchors'],snapshot['anchors'])
            self.assertEqual(run.call_args.args[5],5)
            with self.assertRaises(FileExistsError):continue_study(root,6400,1000)

    def test_continuation_resume_cannot_reset_deadline_or_cross_failure(self):
        import json
        from radiance_cycle.object_series import resume_continuation
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);folder=root/'radiance-fields-experiments/data/object-sweep-2';folder.mkdir(parents=True)
            state=dict(hard_deadline_epoch=100,status='stopped',runs=[dict(gate=dict(passed=False))])
            (folder/'summary.json').write_text(json.dumps(state))
            with self.assertRaisesRegex(ValueError,'declared hard deadline'):resume_continuation(root,200)
            with self.assertRaisesRegex(ValueError,'quality failure'):resume_continuation(root,100)

    def test_phase_end_checkpoints_preserve_weights_and_optimizer(self):
        from radiance_cycle.experiment import CheckpointPolicy
        config=Config(text_dim=12,image_side=4,field_side=4,tokens=4,width=8,heads=2,blocks=1)
        data=dict(text=torch.randn(2,12),image=torch.rand(2,4,4,3),multiview=torch.rand(2,8,12,3),field=torch.rand(2,4,4,4,4))
        with tempfile.TemporaryDirectory() as directory,patch('radiance_cycle.experiment.preview'):
            root=Path(directory)
            for name,policy in [('all',CheckpointPolicy.REPORTS),('ends',CheckpointPolicy.PHASE_ENDS)]:
                train_cycle(data,config,root/name,teacher_steps=2,joint_steps=2,report_every=1,checkpoint_policy=policy)
            a=torch.load(root/'all/joint-00002/training.pt',weights_only=True);b=torch.load(root/'ends/joint-00002/training.pt',weights_only=True)
            self.assertTrue(all(torch.equal(v,b['state'][k]) for k,v in a['state'].items()))
            for key,row in a['optimizer']['state'].items():
                for field,value in row.items():self.assertTrue(torch.equal(value,b['optimizer']['state'][key][field]))
            self.assertTrue((root/'all/joint-00001/training.pt').exists())
            self.assertFalse((root/'ends/joint-00001').exists())
            continue_joint(data,config,root/'ends/joint-00002',root/'post',steps=2,report_every=1,checkpoint_policy=CheckpointPolicy.PHASE_ENDS)
            self.assertTrue((root/'post/post_joint-00002/training.pt').exists())
            self.assertFalse((root/'post/post_joint-00001').exists())


if __name__=='__main__':
    unittest.main()
