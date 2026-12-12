"""Compare image-conditioned six views and 3D renders against held-out mesh views."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
import torch
import trimesh

from .backgrounds import PATTERNED_RECIPE, backdrop, source_objects
from .core import BACKGROUND, FACES, ISO, Config, Cycle, render_field, six_views
from .data import embed_prompt_variations, surface_field
from .dataset_storage import restore_dataset
from .deformation import Deformation, FAMILIES, RECIPE as DEFORMATION_RECIPE, draw_deformations, forward_points
from .framing import CONDITIONS as FRAMING_CONDITIONS, RECIPE as FRAMING_RECIPE, draw_framing, scale_source
from .image_pose import RECIPE, camera_transform, render_source, rotate_fields, translate
from .mesh import load_object, normalized_object, render_mesh
from .multiview_corruption import MODES, corrupt_atlases, pack_views, recipe as corruption_recipe
from .orbit_sources import orbit_bank
from .reporting import write_json
from .source_degradation import MODES as SOURCE_DEGRADATIONS, degrade_sources

NOVEL = ((31, 17), (211, -23), (77, 52))
SEEN = ('Car', 'Bench', 'Apple', 'Espresso machine', 'City bus', 'Fox', 'Sailboat', 'Wheelchair')
UNSEEN = ('cathedral', 'jet', 'lift-chair', 'orange-sign', 'runabout', 'spruce', 'tram')
CONDITIONS = ('canonical', 'shift', 'angles', 'shift_angles', 'shift_angles_background')
TRIALS = 3
PATTERN_CONDITIONS = ('white_noise', 'stripes')
ANGLE_BANDS = (('moderate_angles', 20, 35), ('wide_angles', 40, 70))
ANGLE_EVALUATION_SEED = 59027
SURFACE_OPACITY_THRESHOLD = 0.1


def tomato():
    """Build a held-out tomato proxy with a lobed body and green calyx."""
    body = trimesh.creation.icosphere(subdivisions=4)
    x, y, z = body.vertices.T.copy()
    azimuth = np.arctan2(z, x)
    lobe = 1 + 0.07 * np.cos(6 * azimuth) * (1 - y * y)
    body.vertices = np.column_stack((x * lobe, y * 0.73, z * lobe))
    body.visual.vertex_colors = [211, 43, 32, 255]
    leaves = []
    for angle in np.linspace(0, 2 * np.pi, 5, endpoint=False):
        leaf = trimesh.creation.icosphere(subdivisions=1)
        leaf.apply_scale((0.23, 0.04, 0.085))
        leaf.apply_transform(trimesh.transformations.rotation_matrix(angle, [0, 1, 0]))
        leaf.apply_translation((0.20 * np.cos(angle), 0.71, -0.20 * np.sin(angle)))
        leaf.visual.vertex_colors = [64, 104, 30, 255]
        leaves.append(leaf)
    mesh = trimesh.util.concatenate([body, *leaves])
    return normalized_object({'name': 'Synthetic tomato'}, mesh, mesh.visual.vertex_colors / 255)


def cohorts(root, data, *, road_van_cohort=None):
    seen = dict(data, specs=[spec for spec in data['specs'] if spec['name'] in SEEN])
    assert len(seen['specs']) == len(SEEN)
    for spec, obj in zip(seen['specs'], source_objects(root, seen)):
        yield 'seen', spec['name'], obj
    folder = root / 'pages/3d_games_and_rendering_research/neural-lod/jobines'
    used = {spec.get('source_object', spec['name']).lower().replace(' ', '-') for spec in data['specs']}
    if used.intersection(UNSEEN):
        raise ValueError('Evaluation meshes overlap training objects')
    for name in UNSEEN:
        yield 'unseen', name, load_object(dict(name=name, path=folder / f'{name}.glb', upright=None))
    yield 'unseen', 'Synthetic tomato', tomato()
    if road_van_cohort:
        road_van = dict(data, specs=[spec for spec in data['specs'] if spec['name'] == 'Road van'])
        yield road_van_cohort, 'Road van', next(source_objects(root, road_van))


def target_images(obj, side, cameras, transform=None):
    rgba = torch.stack([torch.from_numpy(render_mesh(obj, yaw, pitch, side, camera_transform=transform))
                        for yaw, pitch in cameras])
    alpha = rgba[..., 3:]
    return rgba[..., :3] * alpha + (1 - alpha) * rgba.new_tensor(BACKGROUND), alpha[..., 0]


def target_batch(obj, side, cameras, transforms, reference_rows):
    rgb, alpha = zip(*(target_images(obj, side, cameras, transform) for transform in transforms))
    return torch.stack(rgb)[reference_rows], torch.stack(alpha)[reference_rows]


def image_cases(obj, side, generator, pattern_generator=None):
    canonical = render_source(obj, side, (0, 0, 0))
    background = canonical.new_tensor([17, 19, 26]) / 255  # Viewer canvas matte.
    angles = (torch.rand(TRIALS, 3, generator=generator) * 2 - 1) * RECIPE['max_angle_degrees']
    shifts = (torch.rand(TRIALS, 2, generator=generator) * 2 - 1) * RECIPE['max_shift_fraction']
    posed = torch.stack([render_source(obj, side, degrees) for degrees in angles.tolist()])
    shifted = translate(canonical.expand_as(posed), shifts)
    both = translate(posed, shifts)
    draws = torch.rand(TRIALS, 11, generator=generator)
    draws[:, 6] = (torch.arange(TRIALS) + 0.5) / TRIALS
    backdrops = backdrop(draws, side)

    inputs = (prompt_rgb(canonical[None], background), prompt_rgb(shifted, background),
              prompt_rgb(posed, background), prompt_rgb(both, background), prompt_rgb(both, backdrops))
    if pattern_generator is not None:
        styles = PATTERNED_RECIPE['styles']
        draws = torch.rand(len(PATTERN_CONDITIONS), TRIALS, 11, generator=pattern_generator)
        for pattern, sample in zip(PATTERN_CONDITIONS, draws):
            sample[:, 6] = (styles.index(pattern) + 0.5) / len(styles)
        backgrounds = backdrop(draws.flatten(0, 1), side, recipe=PATTERNED_RECIPE, generator=pattern_generator)
        inputs += tuple(prompt_rgb(both, batch) for batch in backgrounds.split(TRIALS))
    return torch.cat(inputs), angles


def prompt_rgb(premultiplied, background):
    rgb = premultiplied[..., :3] + (1 - premultiplied[..., 3:]) * background
    return (rgb.clamp(0, 1) * 255).round() / 255


def varied_angle_cases(obj, side, generator):
    """Independent offsets with yaw, pitch, and roll as the dominant axis in turn."""
    offsets = []
    for _, low, high in ANGLE_BANDS:
        other = (torch.rand(3, 3, generator=generator) * 2 - 1) * (low / 3)
        magnitude = low + torch.rand(3, generator=generator) * (high - low)
        sign = torch.randint(0, 2, (3,), generator=generator) * 2 - 1
        if high > 90 - ISO[1]:
            sign[1] = -1
        other.diagonal().copy_(magnitude * sign)
        offsets.append(other)
    angles = torch.cat(offsets)
    all_angles = [(0, 0, 0), *angles.tolist()]
    rgba = torch.stack([render_source(obj, side, orientation) for orientation in all_angles])
    inputs = prompt_rgb(rgba, rgba.new_tensor([17, 19, 26]) / 255)
    return inputs, angles


def framed_cases(obj, side, generator, recipe):
    canonical = render_source(obj, side, (0, 0, 0))
    scales, fovs = draw_framing(TRIALS, generator, recipe=recipe)
    perspective = torch.stack([torch.from_numpy(render_mesh(obj, *ISO, side, fov=float(fov)))
                               for fov in fovs])
    perspective[..., :3] *= perspective[..., 3:]
    inputs = torch.cat((canonical[None], scale_source(canonical.expand(TRIALS, -1, -1, -1), scales),
                        perspective, scale_source(perspective, scales)))
    return prompt_rgb(inputs, canonical.new_tensor([17, 19, 26]) / 255)


def deformed_cases(obj, side, generator, trials, *, recipe=DEFORMATION_RECIPE, wave_sweep=False):
    wave_indices = None
    if wave_sweep:
        wave_indices = torch.arange(len(recipe['wave_periods'])).repeat_interleave(trials)
        families = torch.full_like(wave_indices, FAMILIES.index('sine_scale'))
    else:
        families = torch.arange(len(FAMILIES)).repeat_interleave(trials)
    height = float(obj['mesh'].extents[1])
    heights = torch.full_like(families, max(height, 0.1), dtype=torch.float32)
    transforms = draw_deformations(len(families), generator, 'cpu', families, recipe=recipe,
                                    object_heights=heights, wave_indices=wave_indices)
    original = torch.as_tensor(np.asarray(obj['mesh'].vertices), dtype=torch.float32)[None]
    objects = [obj]
    for index in range(len(families)):
        part = Deformation(*(value[index:index+1] for value in transforms))
        mesh = obj['mesh'].copy()
        mesh.vertices = forward_points(original, part)[0].numpy()
        objects.append(dict(obj, mesh=mesh, rays=type(obj['rays'])(mesh)))
    sources = torch.stack([render_source(mesh, side, (0, 0, 0)) for mesh in objects])
    matte = sources.new_tensor([17, 19, 26]) / 255
    targets = [tuple(torch.stack(values) for values in zip(*(target_images(mesh, side, cameras)
                                                            for mesh in objects)))
               for cameras in ([camera[1:] for camera in FACES], NOVEL, [ISO])]
    return prompt_rgb(sources, matte), targets


def foreground_error(rgb, target, alpha):
    foreground = alpha > 0.05
    squared = (rgb - target).square().mean(-1)
    error = (squared * foreground).flatten(1).sum(1)
    return (error / foreground.flatten(1).sum(1).clamp_min(1)).sqrt()


@torch.no_grad()
def score(model, inputs, multi, novel, iso, *, collect_opacity=False, from_multiview=False, voxel_target=None):
    side = model.config.image_side
    if model.config.image_field == 'direct':
        if from_multiview:
            raise ValueError('The direct field model accepts one image')
        fields = model.infer_field(inputs)
        atlas = six_views(fields, side)
    else:
        atlas = inputs if from_multiview else model.run(inputs, start='image_to_multiview', end='image_to_multiview')
        source = None if from_multiview else inputs
        fields = model.run(atlas, start='multiview_to_field', end='multiview_to_field', source=source)
    # Undo the two-row atlas layout for per-view foreground scores.
    views = atlas.reshape(len(atlas), 2, side, 3, side, 3).transpose(2, 3).reshape(-1, 6, side, side, 3)
    learned = model.run(fields, start='field_to_image', end='field_to_image')
    scores = dict(six_view_rgb_rmse=foreground_error(views, *multi),
                  learned_iso_rgb_rmse=foreground_error(learned, *iso))
    if voxel_target is not None:
        predicted = fields[..., 3] >= SURFACE_OPACITY_THRESHOLD
        truth = voxel_target >= SURFACE_OPACITY_THRESHOLD
        intersection = (predicted & truth).flatten(1).sum(1)
        scores['surface_voxel_iou'] = intersection / (predicted | truth).flatten(1).sum(1).clamp_min(1)
    renders, rgb_errors, ious, spill, opacities = [], [], [], [], []
    for index, (yaw, pitch) in enumerate(NOVEL):
        rgb, alpha = render_field(fields, yaw, pitch, side, return_alpha=True)
        renders.append(rgb.cpu())
        if collect_opacity:
            opacities.append(alpha.cpu())
        rgb_errors.append(foreground_error(rgb, novel[0][:, index], novel[1][:, index]))
        predicted, truth = alpha >= 0.5, novel[1][:, index] >= 0.5
        ious.append((predicted & truth).sum((1, 2)) / (predicted | truth).sum((1, 2)).clamp_min(1))
        background = novel[1][:, index] < 0.05
        spill.append((alpha * background).sum((1, 2)) / background.sum((1, 2)).clamp_min(1))
    scores['novel_rgb_rmse'] = torch.stack(rgb_errors).mean(0)
    scores['novel_silhouette_iou'] = torch.stack(ious).mean(0)
    scores['background_opacity'] = torch.stack(spill).mean(0)
    result = {metric: values.tolist() for metric, values in scores.items()}, torch.stack(renders, dim=1), atlas.cpu()
    return (*result, torch.stack(opacities, dim=1)) if collect_opacity else result


def preview(path, examples, headings):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(len(examples), len(headings), figsize=(12, 1.65 * len(examples)), squeeze=False)
    for axis, label in zip(axes[0], headings):
        axis.set_title(label, fontsize=10)
    for row, (label, images) in zip(axes, examples):
        for axis, image in zip(row, images):
            axis.imshow(image, origin='lower')
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
        row[0].set_ylabel(label, rotation=0, ha='right', va='center', fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=115)
    plt.close(figure)


def evaluate(root, number, *, device='cpu', canonical_targets=False, deformations=False, wave_sweep=False,
             patterned_backgrounds=False, framing=False, varied_angles=False, source_degradation=False,
             model_orbits=False):
    data_root = root / 'radiance-fields-experiments/data'
    out = data_root / str(number)
    current = json.loads((out / 'provenance.json').read_text())
    matched = bool(current.get('pose_matched_targets')) and not (canonical_targets or framing or source_degradation)
    prefix = 'canonical-' if canonical_targets and current.get('pose_matched_targets') else ''
    conditions, trials, seed = CONDITIONS, TRIALS, RECIPE['evaluation_seed']
    reference_frame = 'input_rotation' if matched else 'canonical'
    deformation_recipe = DEFORMATION_RECIPE
    if patterned_backgrounds:
        prefix, conditions = 'patterned-background-', (*CONDITIONS, *PATTERN_CONDITIONS)
    if varied_angles:
        prefix = 'varied-angles-'
        conditions = ('canonical', *(name for name, _, _ in ANGLE_BANDS))
        seed = ANGLE_EVALUATION_SEED
    if source_degradation:
        source_recipe = current['source_degradation']
        prefix, conditions = 'degraded-source-', ('clean', *SOURCE_DEGRADATIONS)
        reference_frame, seed = 'reference_view', source_recipe['evaluation_seed']
    if model_orbits:
        orbit_recipe = current['orbit_sources']
        offsets = orbit_recipe['evaluation_offsets']
        prefix, conditions, trials = 'model-orbit-', ('reference_orbit', 'other_orbit_angles'), len(offsets) - 1
        seed = None  # Fixed cameras and held-out prompt wording.
    if framing:
        framing_recipe = current.get('image_framing', FRAMING_RECIPE)
        prefix, conditions, seed = 'framing-', ('canonical', *FRAMING_CONDITIONS), framing_recipe['evaluation_seed']
    deformations = deformations or wave_sweep
    if deformations:
        prefix, reference_frame = 'deformed-', 'deformed_mesh'
        conditions, trials, seed = ('canonical', *FAMILIES), 2, DEFORMATION_RECIPE['evaluation_seed']
    if wave_sweep:
        deformation_recipe = current['image_deformations']
        if 'broad_wave_height_factors' not in deformation_recipe:
            raise ValueError('The broad-wave sweep requires an object-relative wave recipe')
        prefix, conditions = 'broad-wave-', ('canonical', 'ripple', 'broad_short', 'broad_long')
    parent = current['parent_experiment']
    previous = json.loads((data_root / str(parent) / 'provenance.json').read_text())
    road_van_cohort = None
    if 'road_van' in current.get('extra_objects', []):
        road_van_cohort = 'road_van' if 'road_van' in previous.get('extra_objects', []) else 'added'
    def load_model(n):
        directory = data_root / str(n)
        record = json.loads((directory / 'provenance.json').read_text())
        model = Cycle(Config.from_dict(record['config']))
        state = torch.load(directory / record['checkpoint'], map_location='cpu', weights_only=True, mmap=True)
        model.load_state_dict(state['state'])
        return model.eval().to(device)

    models = {str(n): load_model(n) for n in (parent, number)}
    config = models[str(number)].config
    architecture_variants = dict(denoiser_width=0, image_field='', decoder_attention_width=0)
    if replace(models[str(parent)].config, **architecture_variants) != replace(config, **architecture_variants):
        raise ValueError('Parent and candidate must have compatible camera and field configurations')
    data = torch.load(restore_dataset(out / 'runs' / f'width{config.width}' / 'dataset.pt', current['dataset_sha256']),
                      map_location='cpu', weights_only=True, mmap=True)
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    pattern_seed = PATTERNED_RECIPE['pattern_evaluation_seed']
    pattern_generator = torch.Generator().manual_seed(pattern_seed) if patterned_backgrounds else None
    cases, examples, view_examples, unseen_fields = {}, {}, {}, {}
    blocks = [slice(0, 1), *(slice(start, start + trials)
                             for start in range(1, 1 + (len(conditions) - 1) * trials, trials))]
    example_families = {'Apple': 'lattice', 'Synthetic tomato': 'sine_scale', 'spruce': 'box', 'runabout': 'linear'}
    if wave_sweep:
        example_families = {'Apple': 'ripple', 'Synthetic tomato': 'broad_short',
                            'spruce': 'broad_long', 'runabout': 'broad_long'}
    if road_van_cohort:
        example_families['Road van'] = 'broad_long' if wave_sweep else 'lattice'
    if patterned_backgrounds:
        example_families = {name: PATTERN_CONDITIONS[row % 2] for row, name in enumerate(example_families)}
    if framing:
        example_families = {name: FRAMING_CONDITIONS[row % 3] for row, name in enumerate(example_families)}
    if varied_angles:
        example_families = dict.fromkeys(example_families, 'wide_angles')
    evaluation_objects = cohorts(root, data, road_van_cohort=road_van_cohort)
    if source_degradation:
        example_families.update(Apple='rough_edge', spruce='compression', runabout='occlusion')
        example_families['Synthetic tomato'] = 'overlay_noise'
        if road_van_cohort:
            example_families['Road van'] = 'blur'
        evaluation_objects = list(evaluation_objects)
        donor_rgba = torch.stack([render_source(obj, config.image_side, (0, 0, 0))
                                  for _, _, obj in evaluation_objects])
    if model_orbits:
        evaluation_objects = list(evaluation_objects)
        frozen = orbit_recipe.get('evaluation_source_experiment', orbit_recipe.get('source_experiment', parent))
        generator_record = json.loads((data_root / str(frozen) / 'provenance.json').read_text())
        expected_digest = orbit_recipe.get('evaluation_source_checkpoint_sha256', orbit_recipe.get('source_checkpoint_sha256'))
        if frozen != parent and generator_record['checkpoint_sha256'] != expected_digest:
            raise ValueError('The orbit evaluation generator differs from the recorded source')
        unknown = [entry for entry in evaluation_objects if entry[0] == 'unseen']
        known = [entry for entry in evaluation_objects if entry[0] != 'unseen']
        prompts = json.loads((data_root / generator_record['prompt_set']).read_text())
        by_name = dict(zip(prompts['objects'], prompts['short_held_out']['short_alias']))
        phrases = {name: 'A van' if name == 'Road van' else by_name[name] for _, name, _ in known}
        evaluation_objects = known
        example_families = dict.fromkeys(phrases, 'reference_orbit')
        fixed = 'source_experiment' in orbit_recipe or 'evaluation_source_experiment' in orbit_recipe
        if fixed:
            evaluation_objects = known + unknown
            example_families.update(dict.fromkeys((name for _, name, _ in unknown), 'reference_orbit'))
        path = data_root / 'orbit-mix-sweep' / f'frozen-{frozen}-inputs.npz'
        expected = dict(version=1, experiment=frozen, checkpoint=generator_record['checkpoint_sha256'],
                        cameras=offsets, side=config.image_side, supersampling=orbit_recipe['render_supersampling'],
                        objects=[name for _, name, _ in evaluation_objects], prompts=phrases)
        if fixed and path.is_file():
            with np.load(path, allow_pickle=False) as cache:
                if json.loads(cache['metadata'].item()) != expected:
                    raise ValueError('Stored orbit benchmark inputs do not match this experiment')
                pixels = torch.from_numpy(cache['pixels'])
        else:
            generator_model = models[str(parent)] if frozen == parent else load_model(frozen)
            embeddings = embed_prompt_variations([list(phrases.values())], root)
            supersampling = orbit_recipe['render_supersampling']
            generated = orbit_bank(generator_model, embeddings, offsets, supersampling=supersampling)[:, 0]
            if fixed:
                rgba = torch.stack([render_source(obj, config.image_side, (0, 0, 0)) for _, _, obj in unknown])
                images = prompt_rgb(rgba, rgba.new_tensor(BACKGROUND))
                unseen = orbit_bank(generator_model, images[None], offsets, start='image_to_multiview',
                                    supersampling=supersampling)[:, 0]
                generated = torch.cat((generated, unseen), dim=1)
            del generator_model
            pixels = (prompt_rgb(generated, generated.new_tensor(BACKGROUND)) * 255).round().to(torch.uint8)
            if fixed:
                path.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=path.parent) as temporary:
                    staged = Path(temporary) / path.name
                    np.savez_compressed(staged, pixels=pixels.numpy(), metadata=json.dumps(expected))
                    staged.replace(path)
        if pixels.shape != (len(offsets), len(evaluation_objects), config.image_side, config.image_side, 3):
            raise ValueError('Unexpected orbit benchmark image size')
        generated = pixels.float() / 255
    for row, (cohort, name, obj) in enumerate(evaluation_objects):
        side = config.image_side
        voxel_target = None
        if deformations:
            inputs, (multi, novel, iso) = deformed_cases(obj, side, generator, trials,
                                                       recipe=deformation_recipe, wave_sweep=wave_sweep)
        else:
            if framing:
                inputs = framed_cases(obj, side, generator, framing_recipe)
            elif varied_angles:
                inputs, angles = varied_angle_cases(obj, side, generator)
            elif model_orbits:
                inputs = generated[:, row]
                angles = torch.tensor([(*offset, 0) for offset in offsets[1:]])
            elif source_degradation:
                rgba = donor_rgba[row:row + 1]
                image = prompt_rgb(rgba, rgba.new_tensor([17, 19, 26]) / 255)
                allowed = [other != row and (cohort != 'unseen' or donor_cohort == 'unseen')
                           for other, (donor_cohort, _, _) in enumerate(evaluation_objects)]
                weights = torch.tensor(allowed, dtype=image.dtype).expand(trials, -1)
                inputs = torch.cat([image, *(degrade_sources(image.expand(trials, -1, -1, -1),
                    rgba[..., 3:].expand(trials, -1, -1, -1), donor_rgba, weights, generator,
                    recipe=source_recipe, mode=mode)[0] for mode in SOURCE_DEGRADATIONS)])
            else:
                inputs, angles = image_cases(obj, side, generator, pattern_generator)
            transforms = [None]
            reference_rows = torch.zeros(len(inputs), dtype=torch.long)
            if matched:
                transforms.extend(camera_transform(degrees) for degrees in angles.tolist())
                if varied_angles or model_orbits:
                    reference_rows = torch.arange(len(inputs))
                else:
                    reference_rows[1 + TRIALS:] = torch.arange(1, TRIALS + 1).repeat(len(conditions) - 2)
            multi, novel, iso = [target_batch(obj, side, cameras, transforms, reference_rows)
                                 for cameras in ([camera[1:] for camera in FACES], NOVEL, [ISO])]
            if varied_angles and cohort == 'unseen':
                field = surface_field(obj, config.field_side, seed=ANGLE_EVALUATION_SEED + row).to(device)
                if matched:
                    transforms = torch.from_numpy(np.stack(transforms[1:])).to(field)
                    poses = rotate_fields(field[None].expand(len(transforms), -1, -1, -1, -1), transforms)
                    voxel_target = torch.cat((field[None, ..., 3], poses[..., 3]))
                else:
                    voxel_target = field[None, ..., 3].expand(len(inputs), -1, -1, -1)
        iso = tuple(value[:, 0] for value in iso)
        family = example_families.get(name, conditions[-1])
        example_index = (blocks[conditions.index(family)].start if deformations or patterned_backgrounds or framing or varied_angles or source_degradation or model_orbits
                         else len(inputs) - trials)
        by_model, preview_renders, preview_views, reference_renders = {}, {}, {}, {}
        for label, model in models.items():
            values, opacities = {}, []
            for offset in range(0, len(inputs), 4):
                block = slice(offset, offset + 4)
                chunk = inputs[block].to(device)
                targets = [tuple(value[block].to(device) for value in pair) for pair in (multi, novel, iso)]
                occupancy = voxel_target[block] if voxel_target is not None else None
                metrics, renders, atlases, *alpha = score(model, chunk, *targets, collect_opacity=deformations,
                                                        voxel_target=occupancy)
                if varied_angles and cohort == 'unseen' and offset == 0:
                    reference_renders[label] = renders[0]
                opacities.extend(alpha)
                for metric, results in metrics.items():
                    values.setdefault(metric, []).extend(results)
                representative = example_index - offset
                if 0 <= representative < len(chunk):
                    preview_renders[label] = renders[representative]
                    preview_views[label] = atlases[representative]
            if deformations:
                generated = torch.cat(opacities)
                expected = novel[1]
                response = torch.nn.functional.cosine_similarity(
                    (generated - generated[:1]).flatten(2), (expected - expected[:1]).flatten(2), dim=-1)
                values['novel_alpha_response_cosine'] = response.mean(1).tolist()
            by_model[label] = {
                condition: {metric: mean(scores[block]) for metric, scores in values.items()}
                for condition, block in zip(conditions, blocks)
            }
        cases.setdefault(cohort, {})[name] = by_model
        if reference_renders:
            before, after = reference_renders[str(parent)], reference_renders[str(number)]
            unseen_fields[name] = (inputs[0], novel[0][0, 0], before[0], after[0], novel[0][0, 1], before[1], after[1])
        if name in example_families:
            before, after = preview_renders[str(parent)], preview_renders[str(number)]
            examples[name] = (inputs[example_index], novel[0][example_index, 0], before[0], after[0],
                              novel[0][example_index, 1], before[1], after[1])
            target_atlas = multi[0][example_index].reshape(2, 3, side, side, 3).transpose(1, 2).reshape(2*side, 3*side, 3)
            view_examples[name] = (inputs[example_index], target_atlas,
                                   preview_views[str(parent)], preview_views[str(number)])
        print(f'Image-to-3D evaluation · {cohort} · {name}', flush=True)
    summary = {}
    for cohort, objects in cases.items():
        summary[cohort] = {}
        for label in models:
            summary[cohort][label] = {}
            for condition in conditions:
                metrics = [rows[label][condition] for rows in objects.values()]
                summary[cohort][label][condition] = {
                    metric: mean(row[metric] for row in metrics) for metric in metrics[0]
                }
    metadata = {'wave_recipe': deformation_recipe} if wave_sweep else {}
    if patterned_backgrounds:
        metadata.update(pattern_evaluation_seed=pattern_seed, background_recipe=PATTERNED_RECIPE)
    if framing:
        metadata['framing_recipe'] = framing_recipe
    if varied_angles:
        metadata['angle_bands_degrees'] = ANGLE_BANDS
        metadata['surface_voxel_opacity_threshold'] = SURFACE_OPACITY_THRESHOLD
    if source_degradation:
        metadata['source_degradation'] = source_recipe
    if model_orbits:
        metadata.update(source_experiment=frozen, source_checkpoint_sha256=generator_record['checkpoint_sha256'],
                        camera_offsets=offsets, prompts=phrases,
                        input_sha256=hashlib.sha256(pixels.numpy().tobytes()).hexdigest(),
                        unseen_source='image_to_field' if fixed else None)
    write_json(out / f'{prefix}image-to-3d-scores.json', dict(parent=parent, experiment=number,
        reference_frame=reference_frame, evaluation_seed=seed, trials_per_perturbed_condition=trials,
        cameras=NOVEL, summary=summary, objects=cases, **metadata))
    labels = {name: f"{name}\n{family.replace('_', ' ')}" if deformations or patterned_backgrounds or framing or varied_angles or source_degradation else name
              for name, family in example_families.items()}
    preview(out / f'{prefix}image-to-3d-preview.webp', [(labels[name], examples[name]) for name in labels],
            ('Image prompt', 'Mesh · view 1', f'Exp. {parent}', f'Exp. {number}',
             'Mesh · view 2', f'Exp. {parent}', f'Exp. {number}'))
    preview(out / f'{prefix}image-to-multiview-preview.webp', [(labels[name], view_examples[name]) for name in labels],
            ('Image prompt', 'Mesh views', f'Exp. {parent} · six views', f'Exp. {number} · six views'))
    if unseen_fields:
        preview(out / 'unseen-field-reconstruction.webp', list(unseen_fields.items()),
                ('Image prompt', 'Mesh · view 1', f'Exp. {parent}', f'Exp. {number}',
                 'Mesh · view 2', f'Exp. {parent}', f'Exp. {number}'))


def evaluate_corrupted_multiview(root, number, device):
    data_root = root / 'radiance-fields-experiments/data'
    out = data_root / str(number)
    record = json.loads((out / 'provenance.json').read_text())
    parent = record['parent_experiment']
    config = Config.from_dict(record['config'])
    side = config.image_side
    data = torch.load(restore_dataset(out / 'runs' / f'width{config.width}' / 'dataset.pt', record['dataset_sha256']), weights_only=True, mmap=True)
    objects = [(name, obj) for cohort, name, obj in cohorts(root, data) if cohort == 'unseen']
    multi, novel, iso = (
        tuple(torch.stack(values) for values in zip(*(target_images(obj, side, cameras) for _, obj in objects)))
        for cameras in ([camera[1:] for camera in FACES], NOVEL, [ISO])
    )
    iso = tuple(value[:, 0] for value in iso)
    atlas = pack_views(multi[0])
    settings = corruption_recipe(100)
    seed = 63027
    generator = torch.Generator().manual_seed(seed)
    inputs = {'clean': [atlas]}
    for mode in MODES:
        inputs[mode] = [corrupt_atlases(atlas, settings, generator=generator, mode=mode)
                        for _ in range(TRIALS)]
    cases, summary = {}, {}
    metrics = ('novel_rgb_rmse', 'novel_silhouette_iou')
    targets = [tuple(value.to(device) for value in pair) for pair in (multi, novel, iso)]
    for n in (parent, number):
        directory = data_root / str(n)
        checkpoint = json.loads((directory / 'provenance.json').read_text())['checkpoint']
        model = Cycle(config)
        state = torch.load(directory / checkpoint, weights_only=True, map_location='cpu', mmap=True)
        model.load_state_dict(state['state'])
        model.eval().to(device)
        cases[str(n)], summary[str(n)] = {}, {}
        for condition, draws in inputs.items():
            values = [score(model, draw.to(device), *targets, from_multiview=True)[0] for draw in draws]
            rows = {name: {metric: mean(draw[metric][i] for draw in values) for metric in metrics}
                    for i, (name, _) in enumerate(objects)}
            cases[str(n)][condition] = rows
            summary[str(n)][condition] = {metric: mean(row[metric] for row in rows.values()) for metric in metrics}
        del model, state
    write_json(out / 'corrupted-multiview-scores.json', dict(parent=parent, experiment=number, seed=seed,
        trials_per_corruption=TRIALS, cameras=NOVEL, corruption=settings, summary=summary, objects=cases))


def evaluate_denoisers(root, number, device):
    data_root = root / 'radiance-fields-experiments/data'
    out = data_root / str(number)
    record = json.loads((out / 'provenance.json').read_text())
    config = Config.from_dict(record['config'])
    checkpoint = torch.load(out / record['checkpoint'], weights_only=True, mmap=True, map_location='cpu')
    model = Cycle(config)
    model.load_state_dict(checkpoint['state'])
    model.eval().to(device)
    data = torch.load(restore_dataset(out / 'runs' / f'width{config.width}' / 'dataset.pt', record['dataset_sha256']), weights_only=True, mmap=True)
    frozen = record['orbit_sources']['evaluation_source_experiment']
    with np.load(data_root / 'orbit-mix-sweep' / f'frozen-{frozen}-inputs.npz', allow_pickle=False) as cache:
        names = json.loads(cache['metadata'].item())['objects']
        orbit = {name: torch.from_numpy(pixels.copy()).float() / 255 for name, pixels in zip(names, cache['pixels'][0])}
    modules = model.denoisers
    modes = {'base': (), 'multiview': ('image_to_multiview',), 'voxel': ('multiview_to_field',),
             'both': ('image_to_multiview', 'multiview_to_field')}
    conditions = ('clean', 'orbit')
    cases, examples = {}, []
    side = config.image_side
    for row, (cohort, name, obj) in enumerate(cohorts(root, data)):
        rgba = render_source(obj, side, (0, 0, 0))
        source = prompt_rgb(rgba, rgba.new_tensor([17, 19, 26]) / 255)
        inputs = torch.stack((source, orbit[name])).to(device)
        multi, novel, iso = [tuple(value.to(device).unsqueeze(0).expand(2, *value.shape)
                                  for value in target_images(obj, side, cameras))
                             for cameras in ([face[1:] for face in FACES], NOVEL, [ISO])]
        iso = tuple(value[:, 0] for value in iso)
        shape = surface_field(obj, config.field_side, seed=ANGLE_EVALUATION_SEED + row)[..., 3].to(device)
        target = shape[None].expand(2, -1, -1, -1)
        scores, pictures = {}, []
        for variant, enabled in modes.items():
            model.denoisers = torch.nn.ModuleDict({key: modules[key] for key in enabled})
            metrics, render, _ = score(model, inputs, multi, novel, iso, voxel_target=target)
            scores[variant] = {condition: {key: values[i] for key, values in metrics.items()}
                               for i, condition in enumerate(conditions)}
            pictures.append(render[1, 0])
        cases.setdefault(cohort, {})[name] = scores
        if cohort == 'unseen':
            examples.append((name, (orbit[name], novel[0][1, 0].cpu(), *pictures)))
        print(f'Denoiser ablation · {cohort} · {name}', flush=True)
    model.denoisers = modules
    summary = {}
    for cohort, objects in cases.items():
        reference = next(iter(objects.values()))
        summary[cohort] = {variant: {condition: {
            key: mean(obj[variant][condition][key] for obj in objects.values()) for key in reference[variant][condition]
        } for condition in conditions} for variant in modes}
    write_json(out / 'denoiser-ablation-scores.json', dict(experiment=number, orbit_source_experiment=frozen,
        surface_voxel_opacity_threshold=SURFACE_OPACITY_THRESHOLD, summary=summary, objects=cases))
    preview(out / 'denoiser-ablation-preview.webp', examples,
            ('Recycled input', 'Mesh reference', 'Frozen base', 'Multiview only', 'Voxel only', 'Both'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', type=int)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cpu')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--canonical-targets', action='store_true', help='Measure against the original object orientation even for rotation-matched models')
    mode.add_argument('--deformations', action='store_true', help='Evaluate matched mesh deformations with unseen draws')
    mode.add_argument('--wave-sweep', action='store_true', help='Evaluate the three sine-wave bands of an object-relative recipe')
    mode.add_argument('--patterned-backgrounds', action='store_true', help='Also evaluate white-noise and striped source backgrounds')
    mode.add_argument('--framing', action='store_true', help='Evaluate source scale and perspective changes against original objects')
    mode.add_argument('--varied-angles', action='store_true', help='Evaluate independent moderate and wide camera angles')
    mode.add_argument('--corrupted-multiview', action='store_true', help='Compare field reconstruction from clean and corrupted six-view tiles')
    mode.add_argument('--degraded-source', action='store_true', help='Evaluate single-image reconstruction under source degradation')
    mode.add_argument('--model-orbits', action='store_true', help='Compare image-to-3D on the same frozen-parent orbit renders')
    mode.add_argument('--denoiser-ablation', action='store_true', help='Compare combining and bypassing each trained denoiser')
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = Path(__file__).resolve().parents[3]
    if args.corrupted_multiview:
        evaluate_corrupted_multiview(root, args.experiment, args.device)
        return
    if args.denoiser_ablation:
        evaluate_denoisers(root, args.experiment, args.device)
        return
    evaluate(root, args.experiment, device=args.device,
             canonical_targets=args.canonical_targets, deformations=args.deformations, wave_sweep=args.wave_sweep,
             patterned_backgrounds=args.patterned_backgrounds, framing=args.framing,
             varied_angles=args.varied_angles, source_degradation=args.degraded_source, model_orbits=args.model_orbits)


if __name__ == '__main__':
    main()
