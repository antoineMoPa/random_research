"""Grow image-to-field training from the latest accepted experiment until the deadline."""
import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass, replace

import torch

from experiment import (COMPACT_FIELD_SIDE, DEFAULT_SOURCE_DEGRADATION_PROBABILITY, HERE, LARGE_CATALOG_DATASET,
                        MODEL_BYTES, ROOT, SOURCE_DATASET, distinct_training_rows)


@dataclass(frozen=True)
class GrowthTrial:
    render_weight: float
    learning_rate: float
    steps: int
    source_weight: float = 0.
    pose_probability: float = 0.
    offset: int = 0
    field_side: int = 16
    jittered_pose_probability: float = 0.
    freeze_parent: bool = False
    extra_objects: int = 0
    use_pixels: bool = False
    silhouette_weight: float = 0.
    soft_iou_weight: float = 0.
    silhouette_area_weight: float = 0.
    detach_render_opacity: bool = False
    ray_profile_weight: float = 0.
    average_tail: bool = False
    max_shift_fraction: float = 0.
    source_scale_fraction: float = 0.
    matte_probability: float = 0.
    patterned_background_probability: float = 0.
    color_variant_probability: float = 0.
    source_degradation_probability: float = DEFAULT_SOURCE_DEGRADATION_PROBABILITY
    mirror_probability: float = 0.
    replay_weight: float = 0.
    shape_margin_weight: float = 0.
    mask_weight: float = 0.
    mask_support: bool = False
    project_source_color: bool = False
    foreground_opacity: bool = False
    new_pair_probability: float = 0.
    widen_pixel: bool = False
    field_attention: bool = False
    ray_teacher_side: int = 0
    random_ray_probability: float = 0.
    pool_field_target: bool = False
    pool_opacity_fraction: float = 1.
    output_side: int = 0
    diverse_growth: bool = False
    parent_pixel_lr_scale: float = 0.

    def recorded_by(self, run, count, parent_pixel_blocks, parent_attention_blocks, parent_output_blocks):
        """Identify a completed recipe independently of its position in the sweep."""
        return (
            len(run['training_objects']) == count + self.extra_objects
            and run.get('new_object_offset', 0) == self.offset
            and run.get('diverse_growth', False) == self.diverse_growth
            and run.get('parent_pixel_lr_scale', 0.) == self.parent_pixel_lr_scale
            and run.get('freeze_parent', False) == self.freeze_parent
            and (len(run.get('pixel_widths', ())) > parent_pixel_blocks) == (self.use_pixels and not self.widen_pixel)
            and bool(run.get('widen_pixel', 0)) == self.widen_pixel
            and (len(run.get('attention_widths', ())) > parent_attention_blocks) == self.field_attention
            and (run.get('output_side', 0) if len(run.get('output_blocks', ())) > parent_output_blocks else 0)
            == self.output_side
            and run.get('field_side', 16) == self.field_side
            and run['steps'] == self.steps
            and run.get('learning_rate') == self.learning_rate
            and run.get('render_weight', 0.) == self.render_weight
            and run.get('source_weight', 0.) == self.source_weight
            and run.get('pose_probability', 0.) == self.pose_probability
            and run.get('jittered_pose_probability', 0.) == self.jittered_pose_probability
            and run.get('silhouette_weight', 0.) == self.silhouette_weight
            and run.get('soft_iou_weight', 0.) == self.soft_iou_weight
            and run.get('silhouette_area_weight', 0.) == self.silhouette_area_weight
            and run.get('detach_render_opacity', False) == self.detach_render_opacity
            and run.get('ray_profile_weight', 0.) == self.ray_profile_weight
            and run.get('ray_teacher_side', 0) == self.ray_teacher_side
            and run.get('random_ray_probability', 0.) == self.random_ray_probability
            and run.get('pool_field_target', False) == self.pool_field_target
            and run.get('pool_opacity_fraction', 1.) == self.pool_opacity_fraction
            and bool(run.get('averaged_updates', 0)) == self.average_tail
            and run.get('max_shift_fraction', 0.) == self.max_shift_fraction
            and run.get('source_scale_fraction', 0.) == self.source_scale_fraction
            and run.get('matte_probability', 0.) == self.matte_probability
            and run.get('patterned_background_probability', 0.) == self.patterned_background_probability
            and run.get('color_variant_probability', 0.) == self.color_variant_probability
            and run.get('source_degradation_probability', 0.) == self.source_degradation_probability
            and run.get('mirror_probability', 0.) == self.mirror_probability
            and run.get('replay_weight', 0.) == self.replay_weight
            and run.get('shape_margin_weight', 0.) == self.shape_margin_weight
            and run.get('mask_weight', 0.) == self.mask_weight
            and run.get('mask_support', False) == self.mask_support
            and run.get('project_mask_gain', False) == self.mask_support
            and run.get('project_source_color', False) == self.project_source_color
            and run.get('foreground_opacity', False) == self.foreground_opacity
            and run.get('new_pair_probability', 0.) == self.new_pair_probability
        )


def completed_runs():
    runs = []
    for directory in sorted((HERE / 'data').iterdir()):
        if (directory / 'scores.json').is_file() and (directory / 'recipe.json').is_file():
            recipe = json.loads((directory / 'recipe.json').read_text())
            scores = json.loads((directory / 'scores.json').read_text())
            runs.append((directory, recipe, scores))
    return runs


def prune_checkpoints(runs):
    latest = next(run for run in reversed(runs) if run[1]['quality_accepted'])
    best = max(runs, key=lambda run: run[2]['silhouette_iou'])
    for directory, _, _ in runs:
        if directory not in (latest[0], best[0]):
            (directory / 'checkpoint.pt').unlink(missing_ok=True)


def datasets():
    for source in (SOURCE_DATASET, SOURCE_DATASET.replace('/94/', '/95/'), LARGE_CATALOG_DATASET):
        if (ROOT / source).is_file():
            data = torch.load(ROOT / source, map_location='cpu', weights_only=False, mmap=True)
            yield source, [name for _, name in distinct_training_rows(data['specs'])]


def increment(runs, sources, *, prefer_width=False, prefer_attention=False, prefer_catalog=False,
              prefer_fine_teacher=False, prefer_output=False, prefer_support=False, prefer_mirror=False,
              prefer_random_rays=False, prefer_diverse=False, prefer_soft_iou=False,
              prefer_pool_field=False, prefer_partial_tune=False, prefer_detached_rgb=False,
              prefer_source_color=False, prefer_paired_replay=False, prefer_color_variants=False,
              prefer_patterned_backgrounds=False, prefer_jittered_pose=False, prefer_degradation=False,
              prefer_lower_rate=False, prefer_source_scale=False, prefer_shape_margin=False,
              prefer_foreground_opacity=False, prefer_silhouette_area=False):
    parent, recipe, _ = next(run for run in reversed(runs) if run[1]['quality_accepted'])
    names = recipe['training_objects']
    compatible = [(source, rows) for source, rows in sources if set(names).issubset(rows)]
    if not compatible:
        raise ValueError(f'No source preserves the training rows of {parent.name}')
    target_count = min(len(names) + max(1, round(len(names) * .08)), max(len(rows) for _, rows in compatible))
    attempts_since_parent = [child for directory, child, _ in runs if directory > parent]
    prior_trials = [child for child in attempts_since_parent if child.get('monochrome')]
    # A few predeclared retries vary optimization without using per-object validation results.
    parent_source_weight = recipe.get('source_weight', 0.)
    parent_pose_probability = recipe.get('pose_probability', 0.)
    parent_side = recipe.get('field_side', 16)
    candidates = [
        GrowthTrial(render_weight, learning_rate, steps, parent_source_weight,
                    parent_pose_probability, field_side=parent_side)
        for render_weight, learning_rate, steps in (
            (1.2, .00045, 2500), (2.5, .0003, 3200), (.5, .0006, 3800),
            (4., .00025, 4200), (1.5, .0002, 5500),
        )
    ]
    candidates.extend((
        GrowthTrial(1.2, .00035, 3200, 1.5, parent_pose_probability, field_side=parent_side),
        GrowthTrial(1.2, .00025, 4500, 3., parent_pose_probability, field_side=parent_side),
        GrowthTrial(1.2, .00035, 4200, 1.5, .25, field_side=parent_side),
        GrowthTrial(.8, .0003, 5000, 2., .50, field_side=parent_side),
    ))
    if target_count > len(names):
        for offset in (1, 2, 3):
            if any(len(rows) >= target_count + offset for _, rows in compatible):
                candidates.append(GrowthTrial(
                    recipe.get('render_weight', 1.2), recipe.get('learning_rate', .00045),
                    recipe['steps'], parent_source_weight, parent_pose_probability, offset, parent_side,
                ))
    if parent_side < 24:
        finer_side = parent_side + 4
        candidates.extend((
            GrowthTrial(.5, .00035, 4000, parent_source_weight, parent_pose_probability, field_side=finer_side),
            GrowthTrial(1.2, .0003, 4500, 1., .25, field_side=finer_side),
        ))
    candidates.extend((
        GrowthTrial(.5, .00035, 300, field_side=parent_side, freeze_parent=True),
        GrowthTrial(.8, .0004, 1200, .7, .25, field_side=parent_side, freeze_parent=True),
    ))
    if target_count > len(names):
        candidates.extend((
            GrowthTrial(.5, .0002, 32, offset=1, field_side=parent_side, freeze_parent=True, extra_objects=1),
            GrowthTrial(.5, .00035, 180, offset=1, field_side=parent_side, freeze_parent=True, extra_objects=1),
            GrowthTrial(.5, .0002, 96, offset=2, field_side=parent_side, freeze_parent=True, extra_objects=1),
        ))
    pixel_trials = [
        GrowthTrial(.5, .0005, 900, .8, field_side=parent_side, freeze_parent=True, use_pixels=True),
        GrowthTrial(.5, .0004, 1600, 1.5, .25, field_side=parent_side, freeze_parent=True, use_pixels=True),
        GrowthTrial(.8, .0004, 2000, .8, field_side=parent_side, use_pixels=True),
    ]
    candidates = pixel_trials + candidates if recipe.get('pixel_widths') else candidates + pixel_trials
    candidates.extend((
        GrowthTrial(.65, .0004, 600, .8, field_side=parent_side, freeze_parent=True,
                    use_pixels=True, silhouette_weight=.75),
        GrowthTrial(.75, .00035, 900, .5, .25, field_side=parent_side, freeze_parent=True,
                    use_pixels=True, silhouette_weight=1.2),
    ))
    parent_pixel_blocks = len(recipe.get('pixel_widths', ()))
    parent_attention_blocks = len(recipe.get('attention_widths', ()))
    parent_output_blocks = len(recipe.get('output_blocks', ()))
    parent_output_side = recipe.get('output_side', parent_side)
    lower_rate_trials = []
    area_sweep_trials = []
    preferred = None
    if target_count > len(names):
        candidates.append(GrowthTrial(
            .5, .00045, 2200, .65, .25, field_side=parent_side, freeze_parent=True, use_pixels=True,
            ray_profile_weight=.5, average_tail=True, matte_probability=.35, mask_weight=.8,
            mask_support=True, diverse_growth=True,
        ))
    if target_count - len(names) > 1:
        candidates.append(GrowthTrial(
            .5, .0004, 2000, .65, .25, field_side=parent_side, freeze_parent=True, use_pixels=True,
            ray_profile_weight=.8, average_tail=True, matte_probability=.35, mask_weight=.8,
            mask_support=True, diverse_growth=True, extra_objects=-((target_count - len(names)) // 2),
        ))
    if parent_pixel_blocks:
        candidates.extend((
            GrowthTrial(.5, .0004, 1000, .8, .25, offset=1, field_side=parent_side,
                        freeze_parent=True, use_pixels=True, silhouette_weight=.75),
            GrowthTrial(.5, .00035, 1200, .75, .25, offset=0, field_side=parent_side,
                        freeze_parent=True, extra_objects=1, use_pixels=True, silhouette_weight=.75),
            GrowthTrial(.5, .0004, 1000, .6, field_side=parent_side, freeze_parent=True,
                        use_pixels=True, ray_profile_weight=.8),
            GrowthTrial(.5, .00035, 1600, .8, .25, field_side=parent_side, freeze_parent=True,
                        use_pixels=True, ray_profile_weight=1.5),
            GrowthTrial(.5, .0004, 1000, .6, field_side=parent_side, freeze_parent=True,
                        use_pixels=True, ray_profile_weight=.8, average_tail=True),
            GrowthTrial(.5, .0004, 1200, .8, .25, offset=1, field_side=parent_side, freeze_parent=True,
                        use_pixels=True, ray_profile_weight=.5, average_tail=True),
            GrowthTrial(.5, .00035, 1200, .6, .25, field_side=parent_side, freeze_parent=True,
                        extra_objects=1, use_pixels=True, ray_profile_weight=.5, average_tail=True),
            GrowthTrial(.5, .0004, 1200, .8, field_side=parent_side, freeze_parent=True,
                        use_pixels=True, ray_profile_weight=.5, average_tail=True, max_shift_fraction=.06),
            GrowthTrial(.5, .00035, 1500, .8, .25, offset=1, field_side=parent_side,
                        freeze_parent=True, use_pixels=True, ray_profile_weight=.5,
                        average_tail=True, max_shift_fraction=.09),
            GrowthTrial(.5, .0004, 900, .65, .25, field_side=parent_side, freeze_parent=True,
                        use_pixels=True, ray_profile_weight=.5, average_tail=True, matte_probability=.4),
            GrowthTrial(.5, .00035, 1200, .65, .25, offset=1, field_side=parent_side,
                        freeze_parent=True, use_pixels=True, ray_profile_weight=.5,
                        average_tail=True, matte_probability=.65),
            GrowthTrial(.5, .0004, 1200, .7, .25, field_side=parent_side,
                        freeze_parent=True, use_pixels=True, ray_profile_weight=.5,
                        average_tail=True, replay_weight=4.),
            GrowthTrial(.5, .00035, 1500, .7, .25, offset=1, field_side=parent_side,
                        freeze_parent=True, use_pixels=True, ray_profile_weight=.5,
                        average_tail=True, replay_weight=8.),
            GrowthTrial(.5, .0004, 1500, .7, .25, field_side=parent_side, extra_objects=1,
                        freeze_parent=True, use_pixels=True, ray_profile_weight=.5,
                        average_tail=True, replay_weight=6.),
            GrowthTrial(.5, .0005, 1300, .65, .25, field_side=parent_side, freeze_parent=True,
                        use_pixels=True, ray_profile_weight=.5, average_tail=True,
                        matte_probability=.3, replay_weight=2., mask_weight=.4),
            GrowthTrial(.5, .00045, 1800, .65, .25, offset=1, field_side=parent_side,
                        freeze_parent=True, use_pixels=True, ray_profile_weight=.5, average_tail=True,
                        matte_probability=.3, replay_weight=2., mask_weight=.75),
            GrowthTrial(.5, .0003, 1000, .65, .25, field_side=parent_side, freeze_parent=True,
                        use_pixels=True, ray_profile_weight=.8, average_tail=True, widen_pixel=True),
            GrowthTrial(.5, .0004, 1200, .65, .25, field_side=parent_side, freeze_parent=True,
                        use_pixels=True, ray_profile_weight=1., average_tail=True, ray_teacher_side=32),
            GrowthTrial(.5, .00045, 1500, .65, .25, field_side=parent_side, freeze_parent=True,
                        use_pixels=True, ray_profile_weight=.8, average_tail=True,
                        matte_probability=.35, mask_weight=.5, mask_support=True),
            GrowthTrial(.5, .0004, 1600, .65, .25, field_side=parent_side, freeze_parent=True,
                        use_pixels=True, ray_profile_weight=.8, average_tail=True, mirror_probability=.5),
            GrowthTrial(.5, .00045, 2000, .65, .25, field_side=parent_side, freeze_parent=True,
                        use_pixels=True, ray_profile_weight=.8, average_tail=True, random_ray_probability=.5,
                        matte_probability=.35, mask_weight=.8, mask_support=True),
            GrowthTrial(.5, .00045, 2000, .65, .25, field_side=parent_side, freeze_parent=True,
                        use_pixels=True, ray_profile_weight=.5, average_tail=True, soft_iou_weight=.8,
                        matte_probability=.35, mask_weight=.8, mask_support=True),
            GrowthTrial(.5, .00045, 2100, .65, .25, field_side=parent_side, freeze_parent=True,
                        use_pixels=True, ray_profile_weight=.5, average_tail=True, pool_field_target=True,
                        matte_probability=.35, mask_weight=.8, mask_support=True),
            GrowthTrial(.5, .00045, 2100, .65, .25, field_side=parent_side, freeze_parent=True,
                        use_pixels=True, ray_profile_weight=.5, average_tail=True, pool_field_target=True,
                        pool_opacity_fraction=.25, matte_probability=.35, mask_weight=.8, mask_support=True),
            GrowthTrial(.5, .00045, 2200, .65, .25, field_side=parent_side, freeze_parent=True,
                        use_pixels=True, ray_profile_weight=.5, average_tail=True, parent_pixel_lr_scale=.2,
                        matte_probability=.35, mask_weight=.8, mask_support=True),
            GrowthTrial(.5, .0004, 2100, .65, .25, field_side=parent_side, freeze_parent=True,
                        use_pixels=True, ray_profile_weight=.5, average_tail=True, detach_render_opacity=True,
                        pool_field_target=True, pool_opacity_fraction=0., matte_probability=.35,
                        mask_weight=.8, mask_support=True),
            GrowthTrial(.5, .00045, 2000, .65, .25, field_side=parent_side, freeze_parent=True,
                        use_pixels=True, ray_profile_weight=.5, average_tail=True, project_source_color=True,
                        matte_probability=.35, mask_weight=.8, mask_support=True),
            GrowthTrial(.5, .00035, 1800, .65, .25, field_side=parent_side, freeze_parent=True,
                        use_pixels=True, ray_profile_weight=.5, average_tail=True, replay_weight=4.,
                        new_pair_probability=.65, matte_probability=.35, mask_weight=.8, mask_support=True),
            GrowthTrial(.5, .00045, 2200, .65, .25, field_side=parent_side, freeze_parent=True,
                        use_pixels=True, ray_profile_weight=.5, average_tail=True, color_variant_probability=.5,
                        matte_probability=.35, mask_weight=.8, mask_support=True),
            GrowthTrial(.5, .00045, 2200, .65, .25, field_side=parent_side, freeze_parent=True,
                        use_pixels=True, ray_profile_weight=.5, average_tail=True, replay_weight=2.,
                        new_pair_probability=.5, matte_probability=.35, patterned_background_probability=.4,
                        mask_weight=.8, mask_support=True),
            GrowthTrial(.5, .00045, 2200, .65, .15, field_side=parent_side, freeze_parent=True,
                        use_pixels=True, ray_profile_weight=.5, ray_teacher_side=32, average_tail=True,
                        jittered_pose_probability=.35, matte_probability=.35, mask_weight=.8, mask_support=True),
            GrowthTrial(.5, .00045, 2200, .65, .25, field_side=parent_side, freeze_parent=True,
                        use_pixels=True, ray_profile_weight=.5, average_tail=True, source_degradation_probability=.35,
                        matte_probability=.35, patterned_background_probability=.4, mask_weight=.8, mask_support=True),
        ))
        if target_count - len(names) > 1:
            candidates.append(GrowthTrial(
                .5, .00045, 2200, .65, .25, offset=24, field_side=parent_side, freeze_parent=True,
                use_pixels=True, ray_profile_weight=.5, average_tail=True, matte_probability=.35,
                mask_weight=.8, mask_support=True, extra_objects=-((target_count - len(names)) // 2),
            ))
            candidates.append(GrowthTrial(
                .5, .00035, 2400, .8, .25, offset=8, field_side=parent_side, freeze_parent=True,
                use_pixels=True, ray_profile_weight=.8, average_tail=True, mirror_probability=.35,
                extra_objects=-((target_count - len(names)) // 2),
            ))
            candidates.append(GrowthTrial(
                .5, .0004, 2300, .65, .25, offset=24, field_side=parent_side, freeze_parent=True,
                use_pixels=True, ray_profile_weight=.8, average_tail=True, random_ray_probability=.75,
                ray_teacher_side=32, matte_probability=.35, mask_weight=.8, mask_support=True,
                extra_objects=-((target_count - len(names)) // 2),
            ))
            candidates.append(GrowthTrial(
                .5, .0004, 2000, .65, .25, offset=24, field_side=parent_side, freeze_parent=True,
                use_pixels=True, ray_profile_weight=.5, average_tail=True, soft_iou_weight=1.5,
                matte_probability=.35, mask_weight=.8, mask_support=True,
                extra_objects=-((target_count - len(names)) // 2),
            ))
            candidates.append(GrowthTrial(
                .5, .0004, 2100, .65, .25, offset=8, field_side=parent_side, freeze_parent=True,
                use_pixels=True, ray_profile_weight=.5, average_tail=True, pool_field_target=True,
                matte_probability=.35, mask_weight=.8, mask_support=True,
                extra_objects=-((target_count - len(names)) // 2),
            ))
            candidates.append(GrowthTrial(
                .5, .0004, 2100, .65, .25, offset=8, field_side=parent_side, freeze_parent=True,
                use_pixels=True, ray_profile_weight=.5, average_tail=True, pool_field_target=True,
                pool_opacity_fraction=0., matte_probability=.35, mask_weight=.8, mask_support=True,
                extra_objects=-((target_count - len(names)) // 2),
            ))
            candidates.append(GrowthTrial(
                .5, .00035, 2400, .65, .25, field_side=parent_side, freeze_parent=True,
                use_pixels=True, ray_profile_weight=.5, average_tail=True, parent_pixel_lr_scale=.15,
                matte_probability=.35, mask_weight=.8, mask_support=True, pool_field_target=True,
                pool_opacity_fraction=0.,
                extra_objects=-((target_count - len(names)) // 2),
            ))
            candidates.append(GrowthTrial(
                .5, .0004, 2100, .65, .25, offset=1, field_side=parent_side, freeze_parent=True,
                use_pixels=True, ray_profile_weight=.5, average_tail=True, detach_render_opacity=True,
                matte_probability=.35, mask_weight=.8, mask_support=True,
                extra_objects=-((target_count - len(names)) // 2),
            ))
            candidates.append(GrowthTrial(
                .5, .0004, 2200, .65, .25, field_side=parent_side, freeze_parent=True,
                use_pixels=True, ray_profile_weight=.5, average_tail=True, project_source_color=True,
                matte_probability=.35, mask_weight=.8, mask_support=True, pool_field_target=True,
                pool_opacity_fraction=0., extra_objects=-((target_count - len(names)) // 2),
            ))
            candidates.append(GrowthTrial(
                .5, .0004, 1600, .65, .25, field_side=parent_side, freeze_parent=True,
                use_pixels=True, ray_profile_weight=.5, average_tail=True, replay_weight=6.,
                new_pair_probability=.45, matte_probability=.35, mask_weight=.8, mask_support=True,
                pool_field_target=True, pool_opacity_fraction=0.,
                extra_objects=-((target_count - len(names)) // 2),
            ))
            candidates.append(GrowthTrial(
                .5, .0004, 2200, .65, .25, offset=24, field_side=parent_side, freeze_parent=True,
                use_pixels=True, ray_profile_weight=.5, average_tail=True, color_variant_probability=.65,
                matte_probability=.35, mask_weight=.8, mask_support=True,
                extra_objects=-((target_count - len(names)) // 2),
            ))
            candidates.append(GrowthTrial(
                .5, .0004, 2200, .65, .25, offset=1, field_side=parent_side, freeze_parent=True,
                use_pixels=True, ray_profile_weight=.5, average_tail=True, replay_weight=2.,
                new_pair_probability=.5, matte_probability=.35, patterned_background_probability=.55,
                mask_weight=.8, mask_support=True, extra_objects=-((target_count - len(names)) // 2),
            ))
            candidates.append(GrowthTrial(
                .5, .0004, 2200, .65, .15, offset=1, field_side=parent_side, freeze_parent=True,
                use_pixels=True, ray_profile_weight=.5, ray_teacher_side=64, average_tail=True,
                jittered_pose_probability=.2, matte_probability=.35, mask_weight=.8, mask_support=True,
                extra_objects=-((target_count - len(names)) // 2),
            ))
            candidates.append(GrowthTrial(
                .5, .0004, 2200, .65, .25, offset=24, field_side=parent_side, freeze_parent=True,
                use_pixels=True, ray_profile_weight=.5, average_tail=True, source_degradation_probability=.5,
                matte_probability=.35, patterned_background_probability=.4, mask_weight=.8, mask_support=True,
                extra_objects=-((target_count - len(names)) // 2),
            ))
            candidates.append(GrowthTrial(
                .5, .0003, 1100, .65, .25, offset=1, field_side=parent_side, freeze_parent=True,
                use_pixels=True, ray_profile_weight=.8, average_tail=True, widen_pixel=True,
                extra_objects=-((target_count - len(names)) // 2),
            ))
            candidates.append(GrowthTrial(
                .5, .00035, 1400, .65, .25, offset=1, field_side=parent_side, freeze_parent=True,
                use_pixels=True, ray_profile_weight=1.2, average_tail=True, ray_teacher_side=64,
                extra_objects=-((target_count - len(names)) // 2),
            ))
        candidates.sort(key=lambda trial: (not trial.freeze_parent, not trial.use_pixels,
                                           not bool(trial.silhouette_weight or trial.ray_profile_weight)))
        if recipe.get('freeze_parent'):
            preferred = GrowthTrial(
                recipe['render_weight'], recipe['learning_rate'], recipe['steps'],
                recipe.get('source_weight', 0.), recipe.get('pose_probability', 0.),
                field_side=parent_side, freeze_parent=True, use_pixels=not parent_output_blocks,
                silhouette_weight=recipe.get('silhouette_weight', 0.),
                soft_iou_weight=recipe.get('soft_iou_weight', 0.),
                silhouette_area_weight=recipe.get('silhouette_area_weight', 0.),
                detach_render_opacity=False,
                ray_profile_weight=recipe.get('ray_profile_weight', 0.),
                ray_teacher_side=recipe.get('ray_teacher_side', 0),
                random_ray_probability=recipe.get('random_ray_probability', 0.),
                pool_field_target=recipe.get('pool_field_target', False),
                pool_opacity_fraction=recipe.get('pool_opacity_fraction', 1.),
                average_tail=bool(recipe.get('averaged_updates', 0)),
                max_shift_fraction=recipe.get('max_shift_fraction', 0.),
                source_scale_fraction=recipe.get('source_scale_fraction', 0.),
                matte_probability=recipe.get('matte_probability', 0.),
                jittered_pose_probability=recipe.get('jittered_pose_probability', 0.),
                patterned_background_probability=recipe.get('patterned_background_probability', 0.),
                color_variant_probability=recipe.get('color_variant_probability', 0.),
                source_degradation_probability=(recipe.get('source_degradation_probability')
                                                or DEFAULT_SOURCE_DEGRADATION_PROBABILITY),
                mirror_probability=recipe.get('mirror_probability', 0.),
                replay_weight=recipe.get('replay_weight', 0.),
                shape_margin_weight=recipe.get('shape_margin_weight', 0.),
                mask_weight=recipe.get('mask_weight', 0.),
                mask_support=recipe.get('mask_support', False),
                project_source_color=False,
                foreground_opacity=recipe.get('foreground_opacity', False),
                new_pair_probability=recipe.get('new_pair_probability', 0.) if target_count > len(names) else 0.,
                widen_pixel=bool(recipe.get('widen_pixel', 0)),
                output_side=parent_output_side if parent_output_blocks else 0,
                diverse_growth=recipe.get('diverse_growth', False) and target_count > len(names),
                parent_pixel_lr_scale=recipe.get('parent_pixel_lr_scale', 0.) if not parent_output_blocks else 0.,
            )
            next_trials = [preferred]
            increment_size = target_count - len(names)
            if not preferred.silhouette_area_weight:
                area = replace(preferred, silhouette_area_weight=.15, soft_iou_weight=.55)
                next_trials.append(area)
                if increment_size > 1:
                    next_trials.insert(0, replace(area, silhouette_area_weight=.3,
                                                 extra_objects=-(increment_size // 2)))
            elif recipe.get('monochrome') and increment_size:
                one_object = replace(preferred, extra_objects=1-increment_size)
                strength = preferred.silhouette_area_weight
                area_sweep_trials = [
                    replace(one_object, silhouette_area_weight=round(min(.65, strength * 1.35), 5)),
                    replace(one_object, silhouette_area_weight=round(max(.05, strength * .75), 5),
                            offset=1, diverse_growth=False),
                ]
                next_trials.extend(area_sweep_trials)
            if preferred.use_pixels and not preferred.widen_pixel and not preferred.foreground_opacity:
                foreground = replace(preferred, foreground_opacity=True, mask_support=True,
                                     mask_weight=max(.5, preferred.mask_weight))
                next_trials.append(foreground)
                if increment_size > 1:
                    next_trials.append(replace(foreground, extra_objects=-(increment_size // 2), offset=1,
                                               diverse_growth=False))
            if not preferred.shape_margin_weight:
                ranked_shapes = replace(preferred, shape_margin_weight=1.)
                next_trials.append(ranked_shapes)
                if increment_size > 1:
                    smaller_ranked = replace(ranked_shapes, shape_margin_weight=.6,
                                             extra_objects=-(increment_size // 2))
                    next_trials.extend((
                        smaller_ranked,
                        replace(smaller_ranked, offset=1, diverse_growth=False),
                        replace(smaller_ranked, offset=8, diverse_growth=False, shape_margin_weight=.85,
                                learning_rate=max(.0002, round(preferred.learning_rate * .8, 7))),
                    ))
            if not preferred.source_scale_fraction:
                scaled = replace(preferred, source_scale_fraction=.1)
                next_trials.append(scaled)
                if increment_size > 1:
                    next_trials.append(replace(scaled, extra_objects=-(increment_size // 2)))
            if preferred.learning_rate > .0002:
                lower_rate = replace(
                    preferred, learning_rate=max(.0002, round(preferred.learning_rate * .8, 7)),
                    steps=round(preferred.steps * 1.15),
                )
                lower_rate_trials.append(lower_rate)
                if increment_size > 1:
                    lower_rate_trials.append(replace(lower_rate, extra_objects=-(increment_size // 2)))
                next_trials.extend(lower_rate_trials)
            if increment_size > 1:
                smaller = replace(preferred, extra_objects=-(increment_size // 2))
                if recipe.get('monochrome'):
                    next_trials.append(smaller)
                else:
                    next_trials.insert(0, smaller)
                next_trials.append(replace(smaller, offset=1, mask_weight=.4,
                                           widen_pixel=False, output_side=0, use_pixels=True,
                                           diverse_growth=False))
            if increment_size > 0:
                can_replay = not (preferred.widen_pixel or preferred.output_side or preferred.parent_pixel_lr_scale)
                paired = replace(preferred, new_pair_probability=.5,
                                 replay_weight=max(2., preferred.replay_weight) if can_replay else 0.)
                next_trials.append(paired)
                if increment_size > 1:
                    next_trials.append(replace(paired, extra_objects=-(increment_size // 2), offset=1,
                                               diverse_growth=False))
                offsets = (8, 24, 48, 80)
                for index, offset in enumerate(offsets):
                    extra_objects = -(increment_size // 2) if index % 2 else 0
                    next_trials.append(replace(preferred, offset=offset, extra_objects=extra_objects,
                                               diverse_growth=False))
                if recipe.get('monochrome') and increment_size > 1:
                    next_trials.extend(
                        replace(preferred, offset=offset, extra_objects=1-increment_size, diverse_growth=False)
                        for offset in (8, 24, 48)
                    )
            candidates = next_trials + candidates
    def usable_sources(trial):
        required_rows = target_count + trial.extra_objects + trial.offset
        compact_supported = (max(trial.field_side, parent_output_side, trial.output_side, trial.ray_teacher_side)
                             <= COMPACT_FIELD_SIDE and not trial.color_variant_probability)
        return [(source, rows) for source, rows in compatible if len(rows) >= required_rows
                and (source != LARGE_CATALOG_DATASET or compact_supported)]

    candidates = [
        trial for trial in candidates
        if usable_sources(trial)
        and not (trial.project_source_color or trial.detach_render_opacity)
        and (not trial.pool_field_target or trial.pool_opacity_fraction > 0)
    ]
    attention_trials = [
        GrowthTrial(.5, .0004, 1200, .7, .25, field_side=parent_side, freeze_parent=True,
                    ray_profile_weight=.8, average_tail=True, field_attention=True),
    ]
    if target_count - len(names) > 1:
        attention_trials.append(GrowthTrial(
            .5, .00035, 1350, .7, .25, field_side=parent_side, freeze_parent=True,
            ray_profile_weight=.8, average_tail=True, field_attention=True,
            extra_objects=-((target_count - len(names)) // 2),
        ))
    candidates.extend(attention_trials)
    if parent_output_side < 24:
        side = parent_output_side + 4
        if preferred is not None and recipe.get('monochrome') and preferred.silhouette_area_weight:
            finer = replace(
                preferred, use_pixels=False, output_side=side, ray_teacher_side=32, widen_pixel=False,
                ray_profile_weight=max(.5, preferred.ray_profile_weight),
                replay_weight=0., mask_weight=0., mask_support=False, foreground_opacity=False,
                parent_pixel_lr_scale=0., source_scale_fraction=0., diverse_growth=False,
            )
            if target_count - len(names) > 1:
                candidates.append(replace(finer, extra_objects=1 - (target_count - len(names))))
            candidates.append(finer)
        candidates.extend((
            GrowthTrial(.5, .0004, 1300, .7, .25, field_side=parent_side, freeze_parent=True,
                        ray_profile_weight=.8, average_tail=True, output_side=side),
            GrowthTrial(.5, .00035, 1500, .7, .25, offset=24, field_side=parent_side,
                        freeze_parent=True, ray_profile_weight=.5, ray_teacher_side=32, average_tail=True,
                        extra_objects=-((target_count - len(names)) // 2), output_side=side),
        ))
    candidates = [
        trial for trial in candidates
        if any(len(rows) >= target_count + trial.extra_objects + trial.offset for _, rows in compatible)
        and not any(trial.recorded_by(previous, target_count, parent_pixel_blocks, parent_attention_blocks,
                                     parent_output_blocks)
                   for previous in prior_trials)
    ]
    if not candidates:
        return None
    if prefer_width:
        candidates.sort(key=lambda trial: not trial.widen_pixel)
    if prefer_attention:
        candidates.sort(key=lambda trial: not trial.field_attention)
    if prefer_catalog:
        one_object_increment = 1 - (target_count - len(names))
        candidates.sort(key=lambda trial: (trial.offset < 8, trial.extra_objects != one_object_increment))
    if prefer_fine_teacher:
        candidates.sort(key=lambda trial: not trial.ray_teacher_side)
    if prefer_output:
        candidates.sort(key=lambda trial: not trial.output_side)
    if prefer_support:
        candidates.sort(key=lambda trial: not trial.mask_support)
    if prefer_mirror:
        candidates.sort(key=lambda trial: not trial.mirror_probability)
    if prefer_random_rays:
        candidates.sort(key=lambda trial: not trial.random_ray_probability)
    if prefer_diverse:
        candidates.sort(key=lambda trial: not trial.diverse_growth)
    if prefer_soft_iou:
        candidates.sort(key=lambda trial: not trial.soft_iou_weight)
    if prefer_pool_field:
        candidates.sort(key=lambda trial: (not trial.pool_field_target, trial.pool_opacity_fraction))
    if prefer_partial_tune:
        candidates.sort(key=lambda trial: not trial.parent_pixel_lr_scale)
    if prefer_detached_rgb:
        candidates.sort(key=lambda trial: not trial.detach_render_opacity)
    if prefer_source_color:
        candidates.sort(key=lambda trial: not trial.project_source_color)
    if prefer_paired_replay:
        candidates.sort(key=lambda trial: (not trial.new_pair_probability, -trial.replay_weight))
    if prefer_color_variants:
        candidates.sort(key=lambda trial: not trial.color_variant_probability)
    if prefer_patterned_backgrounds:
        candidates.sort(key=lambda trial: not trial.patterned_background_probability)
    if prefer_jittered_pose:
        candidates.sort(key=lambda trial: not trial.jittered_pose_probability)
    if prefer_degradation:
        candidates.sort(key=lambda trial: -trial.source_degradation_probability)
    if prefer_lower_rate:
        candidates.sort(key=lambda trial: trial not in lower_rate_trials)
    if prefer_source_scale:
        candidates.sort(key=lambda trial: not trial.source_scale_fraction)
    if prefer_shape_margin:
        candidates.sort(key=lambda trial: not trial.shape_margin_weight)
    if prefer_foreground_opacity:
        candidates.sort(key=lambda trial: not trial.foreground_opacity)
    if prefer_silhouette_area:
        candidates.sort(key=lambda trial: (trial not in area_sweep_trials, not trial.silhouette_area_weight))
    trial = candidates[0]
    usable = usable_sources(trial)
    target_count += trial.extra_objects
    source = max(usable, key=lambda item: len(item[1]))[0] if trial.diverse_growth else usable[0][0]
    # A block adds 432 parameters per hidden channel, plus projection and biases.
    parameters = recipe['parameter_count']
    model_byte_limit = recipe.get('model_byte_limit', MODEL_BYTES)
    width = max(1, round((.08 * parameters - 268) / 433))
    if 4 * (parameters + 433 * width + 268) + 64_000 > model_byte_limit:
        width = max(0, (model_byte_limit - 64_000 - 4 * (parameters + 268)) // (4 * 433))
    if trial.field_attention:
        width = min(64, width // 4 * 4)
    if (target_count == len(names) or trial.freeze_parent) and not width:
        return None
    number = 1 + max(int(path.name) for path in (HERE / 'data').iterdir() if path.name.isdecimal())
    if trial.output_side:
        growth_flag = '--output-grow'
    elif trial.field_attention:
        growth_flag = '--attention-grow'
    elif trial.widen_pixel:
        growth_flag = '--widen-pixel'
    elif trial.use_pixels:
        growth_flag = '--pixel-grow'
    else:
        growth_flag = '--fine-grow' if trial.field_side > 16 else '--grow'
    return [
        '--number', str(number), '--count', str(target_count), growth_flag, str(width),
        '--field-side', str(trial.field_side),
        '--steps', str(trial.steps), '--render-weight', str(trial.render_weight),
        '--source-weight', str(trial.source_weight), '--learning-rate', str(trial.learning_rate),
        '--silhouette-weight', str(trial.silhouette_weight),
        '--soft-iou-weight', str(trial.soft_iou_weight),
        '--silhouette-area-weight', str(trial.silhouette_area_weight),
        '--ray-profile-weight', str(trial.ray_profile_weight),
        '--ray-teacher-side', str(trial.ray_teacher_side),
        '--random-ray-probability', str(trial.random_ray_probability),
        '--pool-opacity-fraction', str(trial.pool_opacity_fraction),
        '--replay-weight', str(trial.replay_weight),
        '--shape-margin-weight', str(trial.shape_margin_weight),
        '--mask-weight', str(trial.mask_weight),
        '--pose-probability', str(trial.pose_probability),
        '--jittered-pose-probability', str(trial.jittered_pose_probability),
        '--max-shift-fraction', str(trial.max_shift_fraction),
        '--source-scale-fraction', str(trial.source_scale_fraction),
        '--matte-probability', str(trial.matte_probability),
        '--patterned-background-probability', str(trial.patterned_background_probability),
        '--color-variant-probability', str(trial.color_variant_probability),
        '--source-degradation-probability', str(trial.source_degradation_probability),
        '--mirror-probability', str(trial.mirror_probability),
        '--new-pair-probability', str(trial.new_pair_probability),
        '--parent-pixel-lr-scale', str(trial.parent_pixel_lr_scale),
        '--seed', str(42 + len(attempts_since_parent)), '--source-dataset', source, '--new-object-offset', str(trial.offset),
        '--parent', str((parent / 'checkpoint.pt').relative_to(ROOT)),
        *(['--freeze-parent'] if trial.freeze_parent else []),
        *(['--average-tail'] if trial.average_tail else []),
        *(['--mask-support'] if trial.mask_support else []),
        *(['--project-source-color'] if trial.project_source_color else []),
        *(['--foreground-opacity'] if trial.foreground_opacity else []),
        *(['--diverse-growth'] if trial.diverse_growth else []),
        *(['--pool-field-target'] if trial.pool_field_target else []),
        *(['--detach-render-opacity'] if trial.detach_render_opacity else []),
        *(['--output-side', str(trial.output_side)] if trial.output_side else []),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deadline', type=int, required=True, help='Absolute Unix time for the hard stop')
    priority = parser.add_mutually_exclusive_group()
    priority.add_argument('--prefer-width', action='store_true', help='Try widening before appending blocks')
    priority.add_argument('--prefer-attention', action='store_true', help='Try field queries before other growth blocks')
    priority.add_argument('--prefer-catalog', action='store_true', help='Try additions from farther through the catalog first')
    priority.add_argument('--prefer-fine-teacher', action='store_true', help='Try finer training ray targets first')
    priority.add_argument('--prefer-output', action='store_true', help='Try appended finer output blocks first')
    priority.add_argument('--prefer-support', action='store_true', help='Try learned foreground support first')
    priority.add_argument('--prefer-mirror', action='store_true', help='Try paired source and field reflection first')
    priority.add_argument('--prefer-random-rays', action='store_true', help='Try random-camera ray supervision first')
    priority.add_argument('--prefer-diverse', action='store_true', help='Try diverse catalog additions first')
    priority.add_argument('--prefer-soft-iou', action='store_true', help='Try silhouette overlap supervision first')
    priority.add_argument('--prefer-pool-field', action='store_true', help='Try opacity-aware pooled field targets first')
    priority.add_argument('--prefer-partial-tune', action='store_true', help='Try tuning the last inherited pixel block')
    priority.add_argument('--prefer-detached-rgb', action='store_true', help='Try separate RGB and opacity render gradients')
    priority.add_argument('--prefer-source-color', action='store_true', help='Try explicit source color projection first')
    priority.add_argument('--prefer-paired-replay', action='store_true', help='Pair new examples with retained-object replay')
    priority.add_argument('--prefer-color-variants', action='store_true', help='Try rendered color variants first')
    priority.add_argument('--prefer-patterned-backgrounds', action='store_true', help='Try varied background styles first')
    priority.add_argument('--prefer-jittered-pose', action='store_true', help='Try continuously jittered source angles first')
    priority.add_argument('--prefer-degradation', action='store_true', help='Try clean targets with degraded sources first')
    priority.add_argument('--prefer-lower-rate', action='store_true', help='Try lower learning rates with frozen continuations first')
    priority.add_argument('--prefer-source-scale', action='store_true', help='Try input-only scale variation first')
    priority.add_argument('--prefer-shape-margin', action='store_true', help='Try requiring a match to the correct training mesh')
    priority.add_argument('--prefer-foreground-opacity', action='store_true', help='Try foreground-conditioned opacity first')
    priority.add_argument('--prefer-silhouette-area', action='store_true', help='Try penalizing excess silhouette area first')
    args = parser.parse_args()
    sources = list(datasets())
    while (remaining := args.deadline - time.time()) >= 60:
        runs = completed_runs()
        command = increment(runs, sources, prefer_width=args.prefer_width, prefer_attention=args.prefer_attention,
                            prefer_catalog=args.prefer_catalog, prefer_fine_teacher=args.prefer_fine_teacher,
                            prefer_output=args.prefer_output, prefer_support=args.prefer_support,
                            prefer_mirror=args.prefer_mirror, prefer_random_rays=args.prefer_random_rays,
                            prefer_diverse=args.prefer_diverse, prefer_soft_iou=args.prefer_soft_iou,
                            prefer_pool_field=args.prefer_pool_field, prefer_partial_tune=args.prefer_partial_tune,
                            prefer_detached_rgb=args.prefer_detached_rgb, prefer_source_color=args.prefer_source_color,
                            prefer_paired_replay=args.prefer_paired_replay, prefer_color_variants=args.prefer_color_variants,
                            prefer_patterned_backgrounds=args.prefer_patterned_backgrounds,
                            prefer_jittered_pose=args.prefer_jittered_pose, prefer_degradation=args.prefer_degradation,
                            prefer_lower_rate=args.prefer_lower_rate, prefer_source_scale=args.prefer_source_scale,
                            prefer_shape_margin=args.prefer_shape_margin,
                            prefer_foreground_opacity=args.prefer_foreground_opacity,
                            prefer_silhouette_area=args.prefer_silhouette_area)
        if command is None:
            print('No further increment under the current recipes and limits.', flush=True)
            return
        print('Starting:', ' '.join(command), flush=True)
        try:
            subprocess.run([sys.executable, '-u', str(HERE / 'experiment.py'), *command],
                           cwd=ROOT, check=True, timeout=max(1, args.deadline - time.time()))
        except subprocess.TimeoutExpired:
            print('Training reached its hard deadline.', flush=True)
            return
        prune_checkpoints(completed_runs())


if __name__ == '__main__':
    main()
