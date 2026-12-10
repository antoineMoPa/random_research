"""Run a numbered radiance experiment on the host CUDA device."""
import argparse
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('number', type=int)
    parser.add_argument('--parent', type=int)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--field-width', type=int)
    parser.add_argument('--field-side', type=int, help='Double the parent voxel grid side')
    parser.add_argument('--learning-rate', type=float)
    parser.add_argument('--preserve-dataset', action='store_true')
    parser.add_argument('--add-objects', nargs='+', default=(), help='Append these registered mesh IDs to the parent dataset')
    parser.add_argument('--batch-size', type=int, help='Train on a random subset of entries per update')
    parser.add_argument('--focus-new-meshes', action='store_true',
                        help='Teach new entries from real meshes; recycle images only from prior entries')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--image-backgrounds', action='store_true', help='Vary source image backdrops during training')
    mode.add_argument('--image-pose', action='store_true', help='Vary source image angles and position with background augmentation')
    mode.add_argument('--match-image-rotation', action='store_true', help='Match image-path supervision to the sampled source rotation')
    mode.add_argument('--tune', action='store_true')
    parser.add_argument('--expand-image-poses', action='store_true', help='Extend the rotation-matched pose bank and shift range')
    parser.add_argument('--angle-growth-round', type=int, help='Apply the given successive 10% increase in pose count and angle range')
    parser.add_argument('--image-deformations', action='store_true', help='Apply matched 3D image and field deformations during training')
    parser.add_argument('--broad-deformation-waves', action='store_true', help='Strengthen the longer, object-relative sine waves')
    parser.add_argument('--deformation-replay-steps', type=int, help='Repeat the deformation draws after this many steps')
    parser.add_argument('--patterned-backgrounds', action='store_true', help='Include white noise and alternating stripes in training backgrounds')
    parser.add_argument('--short-prompts', action='store_true', help='Add short labels and aliases that share existing targets')
    parser.add_argument('--normalize-framing', action='store_true', help='Train source-only scale and perspective changes against the original objects')
    parser.add_argument('--multiview-mix', type=int, choices=range(1, 101), metavar='PERCENT',
                        help='Fraction of field-decoder training inputs with corrupted multiview tiles')
    parser.add_argument('--degrade-source-images', action='store_true',
                        help='Train on degraded source images with clean views and fields')
    parser.add_argument('--train-orbit-sources', action='store_true',
                        help='Include frozen-parent text-to-3D renders in source-image training')
    parser.add_argument('--orbit-source-percent', type=int, metavar='PERCENT',
                        help='Percentage of image batches sourced from model-rendered orbits')
    parser.add_argument('--orbit-source-experiment', type=int, help='Freeze this experiment as the orbit generator')
    parser.add_argument('--fit-only', action='store_true', help='Save the checkpoint and standard quality diagnostics')
    parser.add_argument('--denoiser-only', action='store_true', help='Fit added residual denoisers with frozen base stages')
    parser.add_argument('--denoiser-width', type=int, help='Set the hidden width of both denoisers')
    parser.add_argument('--silhouette-cameras', type=int, help='Sample this many training cameras per update (zero for control)')
    parser.add_argument('--strip-denoisers', action='store_true', help='Resume from the frozen base with new Adam state')
    parser.add_argument('--image-field', choices=('skip', 'direct'), help='Fit a spatial image-to-field branch')
    parser.add_argument('--launch-deadline', type=int, help='UTC epoch seconds for the last training launch')
    parser.add_argument('--wait-for-parent', action='store_true')
    args = parser.parse_args()
    if args.wait_for_parent and args.launch_deadline is None:
        parser.error('--wait-for-parent requires --launch-deadline')
    if args.expand_image_poses and not args.match_image_rotation:
        parser.error('--expand-image-poses requires --match-image-rotation')
    if args.image_deformations and not args.match_image_rotation:
        parser.error('--image-deformations requires --match-image-rotation')
    if args.broad_deformation_waves and not args.image_deformations:
        parser.error('--broad-deformation-waves requires --image-deformations')

    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / 'radiance-fields-experiments/data'))
    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/radiance-gpu-matplotlib')
    if args.launch_deadline is not None:
        os.environ['RADIANCE_LAUNCH_DEADLINE'] = str(args.launch_deadline)

    import torch
    if not torch.cuda.is_available():
        parser.exit(1, 'CUDA is unavailable. Run this command with host GPU access.\n')
    print(f'Using CUDA on {torch.cuda.get_device_name()}', flush=True)

    parent = args.number - 1 if args.parent is None else args.parent
    if args.wait_for_parent:
        provenance = root / 'radiance-fields-experiments/data' / str(parent) / 'provenance.json'
        print(f'Waiting for Experiment {parent} evaluation', flush=True)
        while not provenance.is_file():
            if time.time() >= args.launch_deadline:
                parser.exit(1, 'The launch window closed before the parent was evaluated.\n')
            time.sleep(5)
    if args.tune:
        from radiance_cycle.growth_tuning import tune_growth
        result = tune_growth(root, args.number, parent)
        print(f"Selected trial: {result['selected'] or 'parent checkpoint'}", flush=True)
    else:
        from radiance_cycle.color_experiments import run_experiment
        from radiance_cycle.final_preview import standard_report_format, update_unseen_field_report
        model, data, _, _ = run_experiment(root, args.number, parent=parent, steps=args.steps,
            preserve_dataset=args.preserve_dataset, field_width=args.field_width, field_side=args.field_side,
            learning_rate=args.learning_rate, image_backgrounds=args.image_backgrounds, image_pose=args.image_pose,
            match_image_rotation=args.match_image_rotation, expand_image_poses=args.expand_image_poses,
            deform_images=args.image_deformations, broad_deformation_waves=args.broad_deformation_waves,
            deformation_replay_steps=args.deformation_replay_steps, patterned_backgrounds=args.patterned_backgrounds,
            short_prompts=args.short_prompts, normalize_framing=args.normalize_framing,
            angle_growth_round=args.angle_growth_round, multiview_mix=args.multiview_mix,
            degrade_source_images=args.degrade_source_images, train_orbit_sources=args.train_orbit_sources,
            orbit_source_percent=args.orbit_source_percent, orbit_source_experiment=args.orbit_source_experiment,
            denoiser_only=args.denoiser_only, denoiser_width=args.denoiser_width,
            silhouette_cameras=args.silhouette_cameras, strip_denoisers=args.strip_denoisers, image_field_mode=args.image_field,
            added_objects=args.add_objects, batch_size=args.batch_size, focus_new_meshes=args.focus_new_meshes)
        if args.fit_only:
            return
        out = root / 'radiance-fields-experiments/data' / str(args.number)
        standard_report_format(model, data, out / 'pipeline-preview.html',
                               title=f'Experiment {args.number} · Full radiance pipeline')
        if args.image_pose or args.match_image_rotation:
            from radiance_cycle.pose_evaluation import evaluate
            evaluate(root, args.number, device='cuda', patterned_backgrounds=args.patterned_backgrounds)
            if args.broad_deformation_waves:
                evaluate(root, args.number, device='cuda', wave_sweep=True)
        if args.normalize_framing:
            from radiance_cycle.pose_evaluation import evaluate
            evaluate(root, args.number, device='cuda', framing=True)
        if args.angle_growth_round is not None:
            from radiance_cycle.pose_evaluation import evaluate
            evaluate(root, args.number, device='cuda', varied_angles=True)
            update_unseen_field_report(out / 'pipeline-preview.html')
        if args.degrade_source_images:
            from radiance_cycle.pose_evaluation import evaluate
            evaluate(root, args.number, device='cuda', source_degradation=True)
        if args.train_orbit_sources:
            from radiance_cycle.pose_evaluation import evaluate
            evaluate(root, args.number, device='cuda', model_orbits=True)
        if args.denoiser_only:
            from radiance_cycle.pose_evaluation import evaluate_denoisers
            evaluate_denoisers(root, args.number, 'cuda')


if __name__ == '__main__':
    main()
