"""Continue the accepted radiance model with color variants and test recombination."""
import hashlib
import json
import os
import time
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .backgrounds import (PATTERNED_RECIPE, RECIPE as BACKGROUND_RECIPE, evaluate_backgrounds,
                          source_objects, source_transmittance)
from .color_variants import PALETTES, append_color_variants, default_color_variants, variant_names
from .core import BACKGROUND, Config, Cycle, render_field
from .data import embed_prompt_variations, expanded_prompt_variations, object_specs
from .dataset_storage import restore_dataset
from .experiment import CheckpointPolicy, continue_joint, noise_diagnostics
from .deformation import LARGE_WAVE_RECIPE, RECIPE as DEFORMATION_RECIPE, field_heights
from .framing import RECIPE as FRAMING_RECIPE
from .image_field_training import RECIPE as IMAGE_FIELD_RECIPE, fit_image_field
from .image_pose import (EXPANDED_RECIPE, MATCHED_TARGETS, RECIPE as POSE_RECIPE, angle_growth_recipe, matched_atlases,
                         pose_angles, pose_bank, pose_transforms, render_source)
from .object_series import ERROR_KEY, physical_quality_gate
from .orientation import (SOURCE_FRONTS, VAN_FRONT, add_aligned_objects, aligned_experiment_dataset,
                          finer_field_dataset)
from .orbit_sources import RECIPE as ORBIT_RECIPE, orbit_bank, orbit_transforms
from .reporting import save_prompt_set, write_json
from .refiner_training import RECIPE as DENOISER_RECIPE, fit_denoisers
from .short_prompts import short_prompt_groups
from .silhouette import RECIPE as SILHOUETTE_RECIPE
from .source_degradation import RECIPE as SOURCE_DEGRADATION_RECIPE

CAMERAS = ((31, 17), (211, -23), (77, 52))
TARGETS = ('text', 'image', 'multiview', 'field', 'heldout')
ROAD_VAN_FIRST_EXPERIMENT = 49
CONTINUATION_VARIANTS = {
    51: ['road-van:red', 'road-van:blue', 'road-van:purple', 'road-van:teal'],
    58: ['snow-groomer:red', 'snow-groomer:blue', 'ski-chalet:red-roofed', 'ski-chalet:green-roofed',
         'fuel-station:red-trimmed', 'bike-share-bicycle:blue-guarded', 'traffic-cone:yellow', 'paint-bucket:red'],
}
CONTINUATION_OBJECTS = {
    54: ('bridge', 'broad-tree', 'fuel-station', 'lift-pylon', 'ski-chalet', 'snow-groomer'),
    55: ('bicycle', 'house-garden', 'officer', 'pedestrian', 'traffic-cone', 'hex-dumbbell', 'paint-bucket'),
}
PARAPHRASES = {
    'Road van': ['An orange delivery van with an ivory top, blue glass, and four black tires on steel rims.',
                 'A four-wheeled road van with steel rims, an orange body, and an ivory roof over blue windows.'],
    'Stove top': ['A cooktop with burner grates and a row of control knobs.',
                  'A cooking hob with a set of front-mounted dials.'],
    'Sailboat': ['A small boat carrying triangular sails on a single tall mast.',
                 'A little sailing boat with a tall mast and triangular canvas.'],
    'Red van': ['A hovering delivery vehicle painted red, with cream accents and blue glass.',
                'A red delivery van that hovers, with blue windows and cream trim.'],
    'Blue van': ['A delivery van with a blue body, cream trim and blue glass, hovering above the ground.',
                 'A hovering van in blue paint, with cream accents around its blue windows.'],
}
REPAIR_PHRASES = {
    'Pedal trash bin': (
        'Foot-operated wastebasket with a hinged cover.',
        'A foot pedal lifts the lid of this kitchen waste bin.',
        'A pedal-operated waste container with a flip-up cover.',
    ),
    'Blue espresso machine': (
        'A one-group coffee machine with a deep blue casing and matching fascia.',
        'Deep blue panels on a countertop espresso maker with a single brew head.',
        'An espresso maker in blue, including its matching front panel.',
    ),
    'Copper espresso machine': (
        'A single-group espresso maker clad in copper with a matching control panel.',
        'Copper panels on a countertop coffee machine with one brew head.',
        'An espresso machine with a copper housing and a copper front.',
    ),
    'Cream food processor': (
        'Warm cream housing beneath the clear bowl and feed tube of a food processor.',
        'A countertop food processor in cream, with a transparent bowl and feed pusher.',
        'A food processor with a cream base, clear mixing bowl and ingredient chute.',
    ),
    'Food processor': (
        'Kitchen food processor with a see-through work bowl and a feed chute.',
        'A countertop food preparation appliance with a clear bowl and a pusher.',
        'A clear mixing chamber and a vertical feed tube on this food processor.',
    ),
    'Blue van with silver trim': (
        'Hovering delivery van with navy-blue body panels, silver trim, and blue glass.',
        'Blue bodywork on the levitating van, framed by silver trim.',
        'A blue delivery van that floats, with silver accents and blue windows.',
    ),
}
RECIPES = {
    32: (['car:blue'], [], 5500),
    33: (['car:purple', 'espresso-machine:red', 'city-bus:red', 'city-bus:blue'],
         ['espresso-machine:blue', 'city-bus:purple'], 5500),
    34: (['espresso-machine:blue', 'city-bus:purple', 'espresso-machine:copper',
          'car:teal', 'city-bus:teal'],
         ['espresso-machine:teal'], 5500),
    35: (['espresso-machine:teal', 'kick-scooter:red', 'kick-scooter:teal',
          'vacuum-cleaner:teal', 'bench-vise:red', 'bench-vise:blue'],
         ['vacuum-cleaner:navy', 'kick-scooter:purple'], 5500),
    36: (['vacuum-cleaner:navy', 'kick-scooter:purple', 'food-processor:red',
          'food-processor:cream', 'car:red+charcoal-trim', 'car:blue+silver-trim'],
         ['cash-register:cream', 'laptop:navy', 'car:red+silver-trim',
          'car:blue+charcoal-trim'], 5500),
    37: (['cash-register:cream', 'laptop:navy', 'cash-register:navy', 'microscope:gray',
          'control-tower:cream', 'car:red+silver-trim', 'car:blue+charcoal-trim'],
         ['microscope:white', 'internet-router:charcoal', 'car:purple+silver-trim'], 5500),
    38: (['car:purple+silver-trim', 'car:teal+charcoal-trim', 'internet-router:white',
          'wheelchair:red-framed', 'streetlamp:charcoal', 'espresso-machine:cream'],
         ['car:purple+charcoal-trim', 'car:teal+silver-trim', 'internet-router:charcoal'], 5500),
    39: ([], ['car:purple+charcoal-trim', 'car:teal+silver-trim'], 6500),
    40: (['espresso-machine:cream', 'wheelchair:blue-framed', 'drawer-cabinet:honey-stained'],
         ['car:purple+charcoal-trim', 'car:teal+silver-trim'], 5500),
}
FALLBACK_38 = (
    ['car:red+silver-trim', 'car:blue+charcoal-trim',
     'car:purple+silver-trim', 'car:teal+charcoal-trim'],
    ['car:purple+charcoal-trim', 'car:teal+silver-trim'],
    4250,
)


def read_json(path):
    return json.loads(path.read_text())


def hash_file(path):
    with path.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
        if hasattr(os, 'posix_fadvise'):
            os.posix_fadvise(source.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        return digest


def extend_dataset(root, config, parent_data, variants, path, *, new_objects=()):
    if not path.exists():
        data = parent_data
        if new_objects:
            data = add_aligned_objects(root, config, data, new_objects)
        if variants:
            data = append_color_variants(root, config, data, variants)
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temporary:
            staging = Path(temporary) / path.name
            torch.save(data, staging)
            staging.replace(path)
        del data
    data = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    count = len(parent_data['specs'])
    if (data['extra_objects'] != [*parent_data['extra_objects'], *new_objects]
            or data['color_variants'] != [*parent_data['color_variants'], *variants]
            or len(data['specs']) != count + len(new_objects) + len(variants)
            or data['specs'][:count] != parent_data['specs']
            or not all(torch.equal(data[key][start:min(start + 4, count)],
                                   parent_data[key][start:min(start + 4, count)])
                       for key in TARGETS for start in range(0, count, 4))):
        raise ValueError(f'{path} does not preserve the parent dataset and requested variants')
    return data


def prompt_groups(root, data, paraphrases, *, compact_version=0, evaluation_only=False, short_prompts=False,
                  encode_groups=embed_prompt_variations, inherited_prompts=None):
    names = variant_names()
    paraphrases = dict(paraphrases)
    for spec in data['specs']:
        variant = spec.get('color_variant')
        if variant and spec['name'] not in paraphrases:
            object_name, finish = names[variant]
            trim = spec.get('trim_finish')
            if trim:
                paraphrases[spec['name']] = [
                    f'Use a {finish} body and {trim} trim on the hovering delivery van with blue windows.',
                    f'Hovering van with blue glass. Its panels are {finish}, and its trim is {trim}.',
                ]
            else:
                description = PALETTES[object_name][1]
                paraphrases[spec['name']] = [
                    f'Use a {finish} finish for this {description}.',
                    f'The visible finish should be {finish} on the {description}.',
                ]
    prompts = expanded_prompt_variations(data['specs'], paraphrases)
    if compact_version:
        compact = [[], []]
        for spec in data['specs']:
            variant = spec.get('color_variant')
            name = spec['name']
            if name in REPAIR_PHRASES and (compact_version >= 3 or (
                    compact_version >= 2 and name == 'Pedal trash bin')):
                for group, wording in zip(compact, REPAIR_PHRASES[name]):
                    group.append(wording)
            elif variant:
                object_name, finish = names[variant]
                noun = 'van' if object_name == 'Car' else object_name.lower()
                trim = spec.get('trim_finish')
                if trim:
                    compact[0].append(f'{finish.capitalize()} body and {trim} trim on a van.')
                    compact[1].append(f'Show the {noun} in {finish} with {trim} trim.')
                else:
                    compact[0].append(f'A {noun} in {finish}.')
                    if compact_version >= 2:
                        label = 'delivery van' if object_name == 'Car' else f'{noun} model'
                        compact[1].append(f'{finish.capitalize()} {label}.')
                    else:
                        compact[1].append(f'Show the {noun} with a {finish} finish.')
            else:
                for group in compact:
                    group.append(spec['description'])
        prompts['training'].extend(compact)
    if inherited_prompts is not None:
        retained = inherited_prompts['objects']
        size = len(retained)
        if retained != [spec['name'] for spec in data['specs'][:size]]:
            raise ValueError('Inherited prompts must match the retained object order')
        retained_training = inherited_prompts['training'][:-4] if short_prompts else inherited_prompts['training']
        prompts['training'] = [prior + current[size:] for prior, current in
                              zip(retained_training, prompts['training'], strict=True)]
        prompts['held_out'] = [prior + current[size:] for prior, current in
                              zip(inherited_prompts['held_out'], prompts['held_out'], strict=True)]
    if short_prompts:
        extra_training, short_held_out = short_prompt_groups(
            data['specs'], [*prompts['training'], *prompts['held_out']], inherited=inherited_prompts)
        prompts['training'].extend(extra_training)
        prompts['short_held_out'] = short_held_out
    training = None
    if not evaluation_only:
        training = encode_groups(prompts['training'] + [prompts['training'][3]], root)
    held_out = encode_groups(prompts['held_out'], root)
    return prompts, training, [
        ('canonical', data['text']),
        *((f'held_out_{i + 1}', group) for i, group in enumerate(held_out)),
    ]


def short_color_prompts(root, data):
    names = [spec['name'].lower() for spec in data['specs']]
    aliases = [name.replace('espresso machine', 'coffee machine') for name in names]
    vectors = embed_prompt_variations([names, [f'a {name}' for name in aliases]], root)
    return [('short_label', vectors[0]), ('short_request', vectors[1])]


def composed_embeddings(root, evaluation, donors, *, use_trained_anchor=False):
    """Move neutral prompts in color directions measured on other objects."""
    catalog = variant_names()
    contexts = sorted({variant for spec in (*evaluation['specs'], *donors['specs'])
                       if (variant := spec.get('color_variant')) and not spec.get('trim_finish')})
    if not contexts:
        return evaluation['text'].clone(), []
    plain = []
    colored_prompts = {}
    for variant in contexts:
        object_name, finish = catalog[variant]
        description = PALETTES[object_name][1]
        plain.append(f'Render this {description}.')
        if variant in donors['color_variants']:
            colored_prompts[variant] = f'Render this {description}. Use a {finish} finish.'
    neutral = embed_prompt_variations([plain], root)[0]
    colored = embed_prompt_variations([list(colored_prompts.values())], root)[0]
    index = {variant: row for row, variant in enumerate(contexts)}
    references = {}
    for variant, embedding in zip(colored_prompts, colored):
        object_name, finish = catalog[variant]
        references.setdefault(finish, {})[object_name] = embedding - neutral[index[variant]]
    donor_indices = {spec.get('color_variant'): row for row, spec in enumerate(donors['specs'])}

    composed = evaluation['text'].clone()
    transferred = []
    for row, spec in enumerate(evaluation['specs']):
        variant = spec.get('color_variant')
        if variant not in index:
            continue
        object_name, finish = catalog[variant]
        if use_trained_anchor:
            for anchor in donors['color_variants']:
                if anchor not in index:
                    continue
                anchor_object, anchor_finish = catalog[anchor]
                if anchor_object != object_name or anchor_finish == finish:
                    continue
                origin = references[anchor_finish]
                destination = references.get(finish, {})
                shared = sorted((origin.keys() & destination.keys()) - {object_name})
                if shared:
                    directions = [destination[other] - origin[other] for other in shared]
                    composed[row] = donors['text'][donor_indices[anchor]] + torch.stack(directions).mean(0)
                    transferred.append(variant)
                    break
            continue
        directions = [delta for other, delta in references.get(finish, {}).items()
                      if other != object_name]
        if directions:
            composed[row] = neutral[index[variant]] + torch.stack(directions).mean(0)
            transferred.append(variant)
    return composed, transferred


def composed_trim_embeddings(evaluation, donors):
    """Transfer a trim change in text-embedding space while retaining the body prompt."""
    indices = {spec['color_variant']: row for row, spec in enumerate(donors['specs'])
               if 'color_variant' in spec}
    directions = {}
    for variant, row in indices.items():
        body, _, trim = variant.partition('+')
        if trim and body in indices:
            directions.setdefault(trim, {})[body] = donors['text'][row] - donors['text'][indices[body]]
    result = evaluation['text'].clone()
    transferred = []
    for row, spec in enumerate(evaluation['specs']):
        variant = spec.get('color_variant', '')
        body, _, trim = variant.partition('+')
        shifts = [shift for other, shift in directions.get(trim, {}).items() if other != body]
        if shifts and body in indices:
            result[row] = donors['text'][indices[body]] + torch.stack(shifts).mean(0)
            transferred.append(variant)
    return result, transferred


@torch.no_grad()
def color_diagnostics(model, library, groups, variants, preview=None, field_override=None):
    """Compare predictions to same-object alternatives on pixels the paint affects."""
    names = variant_names()
    by_name = {spec['name']: index for index, spec in enumerate(library['specs'])}
    by_variant = {spec['color_variant']: index for index, spec in enumerate(library['specs'])
                  if 'color_variant' in spec}
    rows = {}
    for group, embedding in groups:
        indices = [by_variant[variant] for variant in variants]
        predictions = (torch.cat([model(batch)[model.field_key] for batch in embedding[indices].split(8)])
                       if field_override is None else field_override)
        renders = torch.stack([render_field(predictions, yaw, pitch, model.config.image_side)
                               for yaw, pitch in CAMERAS], dim=1)
        if preview is not None:
            preview[group] = {
                variant: (library['heldout'][index, 0], render[0])
                for variant, index, render in zip(variants, indices, renders)
            }
        rows[group] = {}
        for variant, index, render in zip(variants, indices, renders):
            object_name, _ = names[variant]
            alternatives = [by_name[object_name], *(i for other, i in by_variant.items()
                            if other != variant and names[other][0] == object_name)]
            target = library['heldout'][index]
            background = target.new_tensor(BACKGROUND)
            foreground = (target - background).abs().amax(-1) > 1 / 255
            foreground_rmse = (render - target)[foreground].square().mean().sqrt()
            comparisons = {}
            for alternative in alternatives:
                other = library['heldout'][alternative]
                mask = (target - other).abs().amax(-1) > 1 / 255
                if not bool(mask.any()):
                    continue
                delta = (target - other)[mask]
                correct = (render - target)[mask].square().mean().sqrt()
                wrong = (render - other)[mask].square().mean().sqrt()
                relative = ((render - other)[mask] * delta).sum() / delta.square().sum()
                comparisons[library['specs'][alternative]['name']] = {
                    'target_rmse': float(correct), 'alternative_rmse': float(wrong),
                    'target_color_projection': float(relative),
                    'prefers_requested': bool(correct < wrong),
                }
            rows[group][variant] = {
                'prefers_requested': bool(comparisons) and all(
                    comparison['prefers_requested'] for comparison in comparisons.values()),
                'foreground_rmse': float(foreground_rmse),
                'comparisons': comparisons,
            }
            body, _, trim = variant.partition('+')
            if trim:
                alternatives_by_color = {
                    library['specs'][other].get('color_variant', ''):
                    comparisons[library['specs'][other]['name']]['prefers_requested']
                    for other in alternatives if library['specs'][other]['name'] in comparisons
                }
                wrong_body = [match for color, match in alternatives_by_color.items()
                              if color.endswith('+' + trim) and color.partition('+')[0] != body]
                wrong_trim = [match for color, match in alternatives_by_color.items()
                              if color.partition('+')[0] == body and color != variant]
                rows[group][variant]['prefers_body_color'] = all(wrong_body) if wrong_body else None
                rows[group][variant]['prefers_trim_color'] = all(wrong_trim) if wrong_trim else None
    return rows


@torch.no_grad()
def transfer_paint_fields(model, training, variants):
    """Keep learned opacity and transfer paint using only seen geometry and swatches."""
    catalog = variant_names()
    by_name = {spec['name']: i for i, spec in enumerate(training['specs'])}
    trained_variants = {spec['color_variant']: i for i, spec in enumerate(training['specs'])
                        if 'color_variant' in spec}
    seen = [(i, spec) for i, spec in enumerate(training['specs'])
            if 'color_variant' in spec and not spec.get('trim_finish')]
    selected = []
    fields = []
    for variant in variants:
        body, _, trim = variant.partition('+')
        if trim:
            donor_pairs = []
            for known, index in trained_variants.items():
                known_body, _, known_trim = known.partition('+')
                if known_trim == trim and known_body in trained_variants:
                    donor_pairs.append((index, trained_variants[known_body]))
            if body not in trained_variants or not donor_pairs:
                continue
            color_changes = [training['field'][painted, ..., :3] - training['field'][base, ..., :3]
                             for painted, base in donor_pairs]
            anchor = trained_variants[body]
            decoded = model(training['text'][anchor:anchor + 1])[model.field_key][0].clone()
            decoded[..., :3] = (decoded[..., :3] + torch.stack(color_changes).mean(0)).clamp(0, 1)
            fields.append(decoded)
            selected.append(variant)
            continue
        object_name, finish = catalog[variant]
        same_object = [(i, spec) for i, spec in seen if spec['source_object'] == object_name]
        donors = [spec['target_swatch'] for _, spec in seen
                  if spec['source_object'] != object_name and catalog[spec['color_variant']][1] == finish]
        if not same_object or not donors:
            continue
        anchor, spec = same_object[0]
        source = by_name[object_name]
        field = training['field'][anchor]

        def swatch(hex_color):
            return field.new_tensor(list(bytes.fromhex(hex_color))) / 255

        source_color, anchor_color = swatch(spec['source_swatch']), swatch(spec['target_swatch'])
        trained_change = anchor_color - source_color
        color_delta = field[..., :3] - training['field'][source, ..., :3]
        strength = ((color_delta * trained_change).sum(-1) / trained_change.square().sum()).clamp(0, 1)
        target_color = torch.stack([swatch(color) for color in donors]).mean(0)
        decoded = model(training['text'][anchor:anchor + 1])[model.field_key][0].clone()
        decoded[..., :3] = (decoded[..., :3] + strength[..., None] * (target_color - anchor_color)).clamp(0, 1)
        fields.append(decoded)
        selected.append(variant)
    return selected, fields


def train_repair(root, data, candidate_checkpoint, directory, failures, config, steps, device, dropout):
    """Reweight the objects that failed while keeping the evaluation wording held out."""
    names = [spec['name'] for spec in data['specs']]
    indices = torch.tensor(list(range(len(names))) + [names.index(name) for name in failures] * 2)
    training = dict(data, **{key: data[key][indices] for key in TARGETS})
    training['specs'] = [data['specs'][i] for i in indices]
    changed = [name for name in failures if name in REPAIR_PHRASES]
    extra = data['text_variants'][[0, 3, 6]].clone()
    if changed:
        wordings = [[REPAIR_PHRASES[name][i] for name in changed] for i in range(3)]
        extra[:, [names.index(name) for name in changed]] = embed_prompt_variations(wordings, root)
    training['text_variants'] = torch.cat((data['text_variants'], extra))[:, indices]
    return continue_joint(training, config, candidate_checkpoint.parent, directory, steps=steps,
        report_every=250, device=device,
        deadline=float(os.environ.get('RADIANCE_TRAINING_DEADLINE', 'inf')),
        checkpoint_policy=CheckpointPolicy.PHASE_ENDS, text_dropout=dropout, resume=True)[0]


def run_experiment(root, number, *, parent=None, steps=None, repair_steps=0, prior_repair_steps=0,
                   preserve_dataset=False, field_width=None, field_side=None, learning_rate=None, trial=None,
                   image_backgrounds=False, image_pose=False, match_image_rotation=False,
                   expand_image_poses=False, deform_images=False, broad_deformation_waves=False,
                   deformation_replay_steps=None, patterned_backgrounds=False, short_prompts=False,
                   normalize_framing=False, angle_growth_round=None, multiview_mix=None,
                   degrade_source_images=False, train_orbit_sources=False, orbit_source_percent=None,
                   orbit_source_experiment=None, denoiser_only=False, denoiser_width=None,
                   silhouette_cameras=None, strip_denoisers=False, image_field_mode=None,
                   added_objects=(), batch_size=None, focus_new_meshes=False):
    parent = number - 1 if parent is None else parent
    reuse_parent_recipe = preserve_dataset or (number >= ROAD_VAN_FIRST_EXPERIMENT and number not in RECIPES)
    support = root / 'radiance-fields-experiments/data'
    out = support / str(number)
    if trial is not None:
        if not preserve_dataset or not trial or Path(trial).name != trial or trial in ('.', '..'):
            raise ValueError('Expected a trial name in a fixed-dataset continuation')
        out = out / 'runs' / 'tuning' / trial
    if expand_image_poses and not match_image_rotation:
        raise ValueError('Expanded image poses require rotation-matched targets')
    if angle_growth_round is not None and (angle_growth_round < 1 or not deform_images):
        raise ValueError('Angle growth requires a positive round and matched deformation training')
    if deform_images and not match_image_rotation:
        raise ValueError('Image deformations require rotation-matched targets')
    if broad_deformation_waves and not deform_images:
        raise ValueError('Broad deformation waves require image deformations')
    if degrade_source_images and (not deform_images or repair_steps):
        raise ValueError('Source degradation requires a continuation with matched image deformations')
    if train_orbit_sources and not (degrade_source_images and short_prompts):
        raise ValueError('Orbit training requires source degradation and short prompts')
    if (orbit_source_percent is not None or orbit_source_experiment is not None) and not train_orbit_sources:
        raise ValueError('Orbit source options require orbit training')
    if orbit_source_percent is not None and not 0 < orbit_source_percent < 100:
        raise ValueError('Orbit source percentage must be between 1 and 99')
    if denoiser_only and (not train_orbit_sources or not preserve_dataset or field_width is not None
                          or field_side is not None or learning_rate is None):
        raise ValueError('Denoiser fitting requires a fixed-dataset orbit run and explicit learning rate')
    if denoiser_width is not None and (not denoiser_only or denoiser_width < 1):
        raise ValueError('An explicit denoiser width must be positive and used with denoiser-only training')
    if silhouette_cameras is not None and (silhouette_cameras < 0 or not deform_images or denoiser_only):
        raise ValueError('Silhouette supervision requires a nonnegative camera count and matched deformation targets')
    if strip_denoisers and (denoiser_only or field_width is not None or field_side is not None or learning_rate is None):
        raise ValueError('Dropping denoisers requires fixed base dimensions and explicit learning rate')
    silhouette = None if silhouette_cameras is None else dict(SILHOUETTE_RECIPE, cameras=silhouette_cameras)
    if image_field_mode is not None and (image_field_mode not in ('skip', 'direct') or not train_orbit_sources
            or not silhouette_cameras or not preserve_dataset or denoiser_only or strip_denoisers
            or field_width is not None or field_side is not None or learning_rate is None):
        raise ValueError('Image-field fitting requires matched orbit targets, silhouette supervision, and a fixed dataset')
    deformation_recipe = LARGE_WAVE_RECIPE if broad_deformation_waves else DEFORMATION_RECIPE
    if deformation_replay_steps is not None:
        if not deform_images or steps is None or not 0 < deformation_replay_steps < steps:
            raise ValueError('Deformation replay requires a positive period shorter than the deformation run')
        deformation_recipe = dict(deformation_recipe, replay_steps=deformation_replay_steps)
    pose_recipe = EXPANDED_RECIPE if expand_image_poses else POSE_RECIPE
    if angle_growth_round is not None:
        pose_recipe = angle_growth_recipe(angle_growth_round)
    image_pose = image_pose or match_image_rotation
    image_backgrounds = image_backgrounds or image_pose or patterned_backgrounds or normalize_framing
    corruption = None
    if multiview_mix is not None:
        from .multiview_corruption import recipe as corruption_recipe

        if not image_backgrounds or repair_steps:
            raise ValueError('Multiview corruption requires an image-augmented continuation')
        corruption = corruption_recipe(multiview_mix)
    background_recipe = PATTERNED_RECIPE if patterned_backgrounds else BACKGROUND_RECIPE
    if image_backgrounds and (not reuse_parent_recipe or field_side is not None or field_width is not None):
        raise ValueError('Image augmentation requires a continuation with the parent architecture')
    base = support / str(parent)
    parent_record = read_json(base / 'provenance.json')
    orbit_recipe = dict(ORBIT_RECIPE)
    if orbit_source_percent is not None:
        orbit_recipe.pop('every_unframed_steps')
        orbit_recipe['training_percent'] = orbit_source_percent
    if orbit_source_experiment is not None:
        orbit_record = read_json(support / str(orbit_source_experiment) / 'provenance.json')
        orbit_config = Config.from_dict(orbit_record['config'])
        origin_config = Config.from_dict(parent_record['config'])
        compatible = orbit_config == origin_config or (image_field_mode is not None
            and replace(orbit_config, denoiser_width=0, image_field='') == replace(origin_config, denoiser_width=0, image_field=''))
        if (not orbit_record['quality_accepted'] or not compatible
                or orbit_record['dataset_sha256'] != parent_record['dataset_sha256']):
            raise ValueError('Frozen orbit generator must share the accepted parent architecture and dataset')
        orbit_recipe.update(source_experiment=orbit_source_experiment, source_checkpoint_sha256=orbit_record['checkpoint_sha256'])
    background_step_offset = 0
    if patterned_backgrounds and parent_record.get('image_backgrounds') == background_recipe:
        background_step_offset = (parent_record.get('image_background_step_offset', 0)
                                  + parent_record['continuation_steps'])
    if reuse_parent_recipe:
        if steps is None or steps < 1 or repair_steps or prior_repair_steps:
            raise ValueError('This continuation requires an explicit step count')
        variants = [] if preserve_dataset else CONTINUATION_VARIANTS.get(number, [])
        held_out_variants = parent_record['held_out_color_variants']
    else:
        variants, held_out_variants, default_steps = (
            FALLBACK_38 if number == 38 and parent == 36 else RECIPES[number])
        steps = default_steps if steps is None else steps
    if not parent_record['quality_accepted']:
        raise ValueError(f'Experiment {parent} has no accepted model')
    source = base / parent_record['checkpoint']
    if hash_file(source) != parent_record['checkpoint_sha256']:
        raise ValueError(f'Parent checkpoint hash mismatch for {source}')
    parent_config = Config.from_dict(parent_record['config'])
    config = parent_config if field_width is None else parent_config.with_field_width(field_width)
    if image_field_mode is not None:
        if parent_config.denoiser_width or (image_field_mode == 'skip' and parent_config.image_field):
            raise ValueError('Image-field fitting requires a parent with the compatible frozen stages')
        config = replace(parent_config, image_field=image_field_mode)
        orbit_recipe['source_base_only'] = True
    if strip_denoisers:
        if not config.denoiser_width:
            raise ValueError('The parent has no denoisers to remove')
        config = replace(config, denoiser_width=0)
        orbit_recipe['source_base_only'] = True
    if denoiser_only:
        width = denoiser_width or config.denoiser_width or DENOISER_RECIPE['width']
        if width < config.denoiser_width:
            raise ValueError('Denoiser-only training cannot shrink the parent denoisers')
        denoiser_recipe = dict(DENOISER_RECIPE, width=width)
        if config.denoiser_width:
            denoiser_recipe['inherited_width'] = config.denoiser_width
            orbit_recipe['source_base_only'] = True
        config = replace(config, denoiser_width=width)
    if train_orbit_sources and (denoiser_only or silhouette is not None):
        benchmark = parent_record.get('orbit_sources', {})
        orbit_recipe.update(
            evaluation_source_experiment=benchmark.get('evaluation_source_experiment', benchmark.get('source_experiment', parent)),
            evaluation_source_checkpoint_sha256=benchmark.get('evaluation_source_checkpoint_sha256',
                benchmark.get('source_checkpoint_sha256', parent_record['checkpoint_sha256'])))
    if field_side is not None:
        if not preserve_dataset or field_width is not None or field_side != 2 * parent_config.field_side:
            raise ValueError('Voxel refinement requires preserving the dataset and doubling the field side')
        config = replace(config, field_side=field_side)
    source_dataset = base / 'runs' / f'width{parent_config.width}' / 'dataset.pt'
    restore_dataset(source_dataset, parent_record.get('dataset_sha256'))
    if reuse_parent_recipe and hash_file(source_dataset) != parent_record['dataset_sha256']:
        raise ValueError(f'Parent dataset hash mismatch for {source_dataset}')
    parent_data = torch.load(source_dataset, weights_only=True, map_location='cpu', mmap=True)
    new_objects = ('road_van',) if (number >= ROAD_VAN_FIRST_EXPERIMENT and not preserve_dataset
                                    and 'road_van' not in parent_data['extra_objects']) else ()
    if added_objects and preserve_dataset:
        raise ValueError('New objects require an expanded dataset')
    if focus_new_meshes and (not added_objects or not batch_size or not train_orbit_sources):
        raise ValueError('New-object mesh sampling requires added objects, a batch size, and recycled inputs')
    if not preserve_dataset:
        new_objects += (*CONTINUATION_OBJECTS.get(number, ()), *added_objects)
    if number >= 58 and new_objects:
        new_specs = object_specs(root, new_objects)[-len(new_objects):]
        variants = list(dict.fromkeys([*variants, *default_color_variants(new_specs)]))
        missing_palettes = [spec['name'] for spec in new_specs if spec['name'] not in PALETTES]
        if missing_palettes:
            print(f"Color palettes still needed for {', '.join(missing_palettes)}.", flush=True)
    if set(variants).intersection(held_out_variants):
        raise ValueError('Training and held-out color combinations must be disjoint')
    run = out / 'runs' / f'width{config.width}'
    dataset_path = run / 'dataset.pt'
    torch.set_num_threads(4)
    torch.manual_seed(731566)
    if field_side is not None:
        data = finer_field_dataset(root, config, parent_data, dataset_path)
    elif reuse_parent_recipe and not (new_objects or variants):
        run.mkdir(parents=True, exist_ok=True)
        if not dataset_path.exists():
            os.link(source_dataset, dataset_path)
        if not dataset_path.samefile(source_dataset) and hash_file(dataset_path) != hash_file(source_dataset):
            raise ValueError('Fixed-dataset continuation differs from the parent dataset')
        data = parent_data
    elif number in (39, 40):
        data = aligned_experiment_dataset(root, config, parent_data, dataset_path, number, variants)
    else:
        data = extend_dataset(root, config, parent_data, variants, dataset_path, new_objects=new_objects)
    if number == 39:
        write_json(out / 'orientation.json', {
            'reference': 'Car', 'front_camera_yaw': VAN_FRONT,
            'objects': {spec['name']: {
                'source_front_yaw': SOURCE_FRONTS[spec['name']][0],
                'landmark': SOURCE_FRONTS[spec['name']][1],
                'rotation_degrees': spec['yaw_degrees'],
            } for spec in data['specs'] if 'color_variant' not in spec},
        })
    paraphrases = read_json(support / '30/regularized/paraphrases.json') | PARAPHRASES
    compact_version = 3 if number >= 38 else 2 if number == 37 else int(number >= 34)
    prompts, data['text_variants'], groups = prompt_groups(
        root, data, paraphrases, compact_version=compact_version, short_prompts=short_prompts)
    transfers = []
    if number >= 33:
        composed, transfers = composed_embeddings(root, data, data)
        if transfers:
            data['text_variants'] = torch.cat((data['text_variants'], composed.unsqueeze(0)))
    anchor_transfers = []
    if number >= 35:
        anchored, anchor_transfers = composed_embeddings(root, data, data, use_trained_anchor=True)
        if anchor_transfers:
            data['text_variants'] = torch.cat((data['text_variants'], anchored.unsqueeze(0)))
    trim_transfers = []
    if number >= 37:
        with_trim, trim_transfers = composed_trim_embeddings(data, data)
        if trim_transfers:
            data['text_variants'] = torch.cat((data['text_variants'], with_trim.unsqueeze(0)))
    prompt_set = save_prompt_set(support, {
        'objects': [spec['name'] for spec in data['specs']], **prompts,
        'cross_object_color_augmentation': transfers,
        'anchored_color_augmentation': anchor_transfers,
        'trim_color_augmentation': trim_transfers,
    })
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    launch_deadline = float(os.environ.get('RADIANCE_LAUNCH_DEADLINE', 'inf'))
    print(f'Experiment {number} from {parent}: {len(data["specs"])} objects on {device}', flush=True)
    checkpoint = run / f'post_joint-{steps:05d}' / 'training.pt'
    dropout = parent_record['dropout']
    repair = {}
    if repair_steps:
        candidate_checkpoint = checkpoint
        repair_run = run.with_name(f'{run.name}-quality-repair')
        previous_failures = []
        if prior_repair_steps:
            early_rejection = read_json(repair_run / 'initial-quality-gate.json')
            previous_failures = [name for gate in early_rejection['prompts'].values()
                                 for name in gate['failed_objects']]
            candidate_checkpoint = repair_run / f'post_joint-{prior_repair_steps:05d}' / 'training.pt'
            repair_run = run.with_name(f'{run.name}-quality-refinement')
        if not candidate_checkpoint.is_file():
            raise ValueError('Repair requires a completed candidate checkpoint')
        repair_run.mkdir(exist_ok=True)
        rejection_path = repair_run / 'initial-quality-gate.json'
        rejection = read_json(rejection_path if rejection_path.exists() else out / 'quality-gate.json')
        failures = sorted({name for gate in rejection['prompts'].values() for name in gate['failed_objects']})
        if not failures or rejection['passed']:
            raise ValueError('Repair requires a candidate that failed the per-object quality gate')
        write_json(rejection_path, rejection)
        checkpoint = repair_run / f'post_joint-{repair_steps:05d}' / 'training.pt'
        print(f'Repairing quality for {", ".join(failures)}. Evaluation prompts are unchanged.', flush=True)
        repair = dict(repair_steps=repair_steps + prior_repair_steps,
                      repair_objects=sorted(set(failures + previous_failures)),
                      repair_source_sha256=hash_file(candidate_checkpoint))
    training_data = data
    if focus_new_meshes:
        training_data = dict(data, growth_new_start=len(parent_data['specs']))
    parent_entry_count = len(parent_data['specs'])
    if image_backgrounds:
        recipe_path = run / 'image-background-recipe.json'
        recipe = dict(background_recipe, pose=pose_recipe) if image_pose else background_recipe
        if match_image_rotation:
            recipe['pose_matched_targets'] = MATCHED_TARGETS
        if deform_images:
            recipe['image_deformations'] = deformation_recipe
        if background_step_offset:
            recipe['background_step_offset'] = background_step_offset
        if short_prompts:
            recipe['short_prompt_set'] = prompt_set
        if normalize_framing:
            recipe['framing'] = FRAMING_RECIPE
        if corruption is not None:
            recipe['multiview_corruption'] = corruption
        if degrade_source_images:
            recipe['source_degradation'] = SOURCE_DEGRADATION_RECIPE
        if train_orbit_sources:
            recipe['orbit_sources'] = orbit_recipe
        if focus_new_meshes:
            recipe['growth_sampling'] = dict(new_start=len(parent_data['specs']),
                recycled_sources='previous_entries', mesh_batch_new_fraction=0.5)
        if denoiser_only:
            recipe['denoiser_training'] = denoiser_recipe
        if silhouette is not None:
            recipe['silhouette_training'] = silhouette
        if strip_denoisers:
            recipe['strip_denoisers'] = True
        if image_field_mode is not None:
            recipe['image_field_training'] = dict(IMAGE_FIELD_RECIPE, mode=image_field_mode)
        if recipe_path.exists() and read_json(recipe_path) != recipe:
            raise ValueError(f'Image augmentation recipe differs at {recipe_path}')
        if checkpoint.exists() and not recipe_path.exists():
            raise ValueError(f'Existing checkpoint has no image background recipe at {checkpoint}')
        write_json(recipe_path, recipe)
        if checkpoint.is_file() and image_pose:
            pass  # The finished checkpoint does not need a training image bank.
        elif deform_images:
            transforms = pose_transforms(pose_angles(len(data['specs']), pose_recipe))
            training_data = dict(training_data, deformation_pose_transforms=transforms,
                                 pose_shift_fraction=pose_recipe['max_shift_fraction'],
                                 deformation_recipe=deformation_recipe)
            if broad_deformation_waves:
                training_data['deformation_object_heights'] = field_heights(data['field'])
        elif image_pose:
            bank_path = run / 'source-poses.pt'
            parent_bank = source_dataset.with_name(bank_path.name)
            parent_pose = parent_record.get('image_pose')
            if not new_objects and not bank_path.exists() and parent_bank.is_file() and parent_pose == pose_recipe:
                os.link(parent_bank, bank_path)
            extend_cache = not new_objects and expand_image_poses and parent_pose == POSE_RECIPE
            dataset_hash = hash_file(dataset_path) if new_objects else parent_record['dataset_sha256']
            bank = pose_bank(root, data, bank_path, dataset_hash, pose_recipe,
                             prior_path=parent_bank if extend_cache else None)
            training_data = dict(data, source_pose_bank=bank)
            if match_image_rotation and not checkpoint.is_file():
                atlas_path = run / 'pose-target-atlases'
                prior_atlas = source_dataset.parent / atlas_path.name if extend_cache else None
                atlases, transforms = matched_atlases(root, data, atlas_path, pose_recipe, prior_atlas)
                training_data.update(pose_target_atlases=atlases, pose_target_transforms=transforms,
                                     pose_shift_fraction=pose_recipe['max_shift_fraction'])
        else:
            training_data = dict(data, source_transmittance=source_transmittance(root, data))
        training_data['background_recipe'] = dict(
            background_recipe, seed=background_recipe['seed'] + background_step_offset)
        if normalize_framing:
            training_data['framing_recipe'] = FRAMING_RECIPE
        if corruption is not None:
            training_data['multiview_corruption'] = corruption
        if silhouette is not None:
            training_data['silhouette_training'] = silhouette
        if degrade_source_images:
            training_data['source_degradation'] = SOURCE_DEGRADATION_RECIPE
            if not checkpoint.is_file():
                training_data['source_overlay_rgba'] = torch.stack([
                    render_source(obj, config.image_side, (0, 0, 0)) for obj in source_objects(root, data)])
                subjects = [spec.get('source_object', spec['name']) for spec in data['specs']]
                training_data['source_overlay_weights'] = torch.tensor(
                    [[left != right for right in subjects] for left in subjects], dtype=data['image'].dtype)
        if train_orbit_sources and not checkpoint.is_file():
            orbit_source = source
            generator_config = parent_config
            if orbit_source_experiment is not None:
                orbit_source = support / str(orbit_source_experiment) / orbit_record['checkpoint']
                generator_config = orbit_config
                if orbit_source != source and hash_file(orbit_source) != orbit_record['checkpoint_sha256']:
                    raise ValueError('Frozen orbit generator checkpoint hash mismatch')
            state = torch.load(orbit_source, weights_only=True, mmap=True, map_location='cpu')
            if orbit_recipe.get('source_base_only'):
                generator_config = replace(generator_config, denoiser_width=0, image_field='')
            model = Cycle(generator_config)
            weights = state['state']
            if orbit_recipe.get('source_base_only'):
                weights = {key: value for key, value in weights.items() if key.startswith('stages.')}
            model.load_state_dict(weights)
            model.to(device).eval()
            short = embed_prompt_variations([prompts['training'][-3], prompts['training'][-1]], root)
            embeddings = torch.cat((data['text'][None], short), dim=0)
            training_data['orbit_sources'] = orbit_recipe
            training_data['orbit_source_bank'] = orbit_bank(model, embeddings, orbit_recipe['camera_offsets'],
                supersampling=orbit_recipe['render_supersampling'])
            training_data['orbit_source_transforms'] = orbit_transforms(orbit_recipe['camera_offsets'])
            del model, state, weights
            print('Rendered three camera angles and three prompt groups per entry from the frozen parent.', flush=True)
    elif (run / 'image-background-recipe.json').exists():
        raise ValueError('Existing run uses image background augmentation')
    if checkpoint.exists():
        model = Cycle(config)
        saved = torch.load(checkpoint, weights_only=True, map_location='cpu', mmap=True)
        if Config.from_dict(saved['config']) != config or (
                learning_rate is not None
                and any(group['lr'] != learning_rate for group in saved['optimizer']['param_groups'])):
            raise ValueError(f'Existing checkpoint recipe differs at {checkpoint}')
        model.load_state_dict(saved['state'])
        del saved
    elif time.time() >= launch_deadline:
        raise TimeoutError('The experiment launch window has closed')
    elif device != 'cuda':
        raise RuntimeError('CUDA is required for new numbered color experiment training')
    elif image_field_mode is not None:
        model = fit_image_field(training_data, config, source, run, steps, learning_rate, device,
            deadline=float(os.environ.get('RADIANCE_TRAINING_DEADLINE', 'inf')), launch_deadline=launch_deadline)
    elif denoiser_only:
        model = fit_denoisers(training_data, config, source, run, steps, learning_rate, device,
            deadline=float(os.environ.get('RADIANCE_TRAINING_DEADLINE', 'inf')), launch_deadline=launch_deadline)
    elif repair_steps:
        model = train_repair(root, data, candidate_checkpoint, repair_run, failures,
                             config, repair_steps, device, dropout)
    else:
        model, _ = continue_joint(training_data, config, source.parent, run, steps=steps,
            report_every=250, device=device,
            deadline=float(os.environ.get('RADIANCE_TRAINING_DEADLINE', 'inf')),
            checkpoint_policy=(CheckpointPolicy.TRAINING_ONLY if image_backgrounds
                               else CheckpointPolicy.PHASE_ENDS), text_dropout=dropout,
            learning_rate=learning_rate, launch_deadline=launch_deadline, resume=image_pose or normalize_framing,
            strip_denoisers=strip_denoisers, batch_size=batch_size)
    model.cpu().eval()
    if image_pose:
        del training_data
    if data is not parent_data:
        del parent_data

    baseline = read_json(support / 'object-sweep-5/30/baseline.json')
    original_gate = read_json(support / '30/quality-gate.json')
    for name, row in original_gate['objects'].items():
        baseline['anchors'].setdefault(name, row['rmse'])
    previous_gates = read_json(base / 'quality-gate.json')['prompts']
    previous_gate = previous_gates['canonical']
    for name, row in previous_gate['objects'].items():
        baseline['anchors'].setdefault(name, row['rmse'])
    gates, relative_gates = {}, {}
    require_per_object = number < 39
    model.to(device)
    for label, embedding in groups:
        noise = noise_diagnostics(model, dict(data, text=embedding))
        gate = physical_quality_gate(
            baseline['noise'], noise, baseline['anchors'], require_per_object=require_per_object)
        gates[label] = gate
        if number == 40 or reuse_parent_recipe:
            reference = {name: {ERROR_KEY: row['rmse']}
                         for name, row in previous_gates[label]['objects'].items()}
            retained_noise = {name: noise[name] for name in reference}
            relative_gates[label] = physical_quality_gate(reference, retained_noise, require_per_object=False)
        print(f"{label}: {'PASS' if gate['passed'] else 'FAIL'} at {gate['mean_rmse']:.4f} mean RMSE. "
              f"Individual entries above their reference band: {', '.join(gate['failed_objects']) or 'none'}.")
    model.cpu()
    accepted = all(gate['passed'] for gate in gates.values())
    write_json(out / 'quality-gate.json', dict(passed=accepted, prompts=gates))
    if relative_gates:
        passed = all(gate['passed'] for gate in relative_gates.values())
        write_json(out / 'relative-quality-gate.json',
                   dict(parent=parent, passed=passed, prompts=relative_gates,
                        mean_rmse_delta={label: gate['mean_rmse'] - gate['baseline_mean_rmse']
                                         for label, gate in relative_gates.items()}))
    if short_prompts:
        reference = Cycle(parent_config)
        reference.load_state_dict(torch.load(source, weights_only=True, map_location='cpu', mmap=True)['state'])
        short_embeddings = embed_prompt_variations(list(prompts['short_held_out'].values()), root)
        short_data = dict(specs=data['specs'], image=data['image'].to(device), heldout=data['heldout'].to(device))
        short_scores = {}
        for label, candidate in ((str(parent), reference), (str(number), model)):
            candidate.to(device)
            scores = {}
            for group, text in zip(prompts['short_held_out'], short_embeddings):
                report = noise_diagnostics(candidate, dict(short_data, text=text.to(device)))
                objects = {name: score[ERROR_KEY] for name, score in report.items()}
                scores[group] = dict(objects=objects, mean_rmse=sum(objects.values()) / len(objects))
            short_scores[label] = scores
            candidate.cpu()
        write_json(out / 'short-prompt-scores.json', dict(prompt_set=prompt_set, scores=short_scores))
        del reference, candidate, short_data, short_embeddings

    preview = {}
    color = {'seen': color_diagnostics(model, data, groups, data['color_variants'],
                                     preview.setdefault('seen', {}))}
    color['seen_short'] = color_diagnostics(
        model, data, short_color_prompts(root, data), data['color_variants'])
    if held_out_variants:
        composition = run / 'composition-targets.pt'
        parent_composition = source_dataset.with_name(composition.name)
        if (image_backgrounds and not (new_objects or variants)
                and parent_composition.is_file() and not composition.exists()):
            os.link(parent_composition, composition)
        library = extend_dataset(root, config, data, held_out_variants, composition)
        keys = [spec.get('color_variant') for spec in library['specs']]
        if not all(keys.index(variant) >= len(data['specs']) for variant in held_out_variants):
            raise ValueError('A composition target leaked into training')
        _, _, evaluation = prompt_groups(root, library, paraphrases, evaluation_only=True)
        parent_model = Cycle(parent_config)
        parent_model.load_state_dict(torch.load(source, weights_only=True, map_location='cpu', mmap=True)['state'])
        if reuse_parent_recipe and variants:
            color['added_parent'] = color_diagnostics(parent_model.eval(), data, groups, variants)
            color['added_parent_short'] = color_diagnostics(
                parent_model, data, short_color_prompts(root, data), variants)
        color['unseen_parent'] = color_diagnostics(parent_model.eval(), library, evaluation, held_out_variants)
        color['unseen'] = color_diagnostics(model, library, evaluation, held_out_variants,
                                           preview.setdefault('unseen', {}))
        color['unseen_short'] = color_diagnostics(
            model, library, short_color_prompts(root, library), held_out_variants)
        composed, available = composed_embeddings(root, library, data)
        transfers = [variant for variant in held_out_variants if variant in available]
        if transfers:
            color['unseen_cross_object'] = color_diagnostics(
                model, library, [('cross_object_color', composed)], transfers,
                preview.setdefault('unseen_cross_object', {}))
        anchored, available = composed_embeddings(root, library, data, use_trained_anchor=True)
        anchor_checks = [variant for variant in held_out_variants if variant in available]
        if anchor_checks:
            color['unseen_anchored'] = color_diagnostics(
                model, library, [('anchored_color', anchored)], anchor_checks,
                preview.setdefault('unseen_anchored', {}))
        with_trim, available = composed_trim_embeddings(library, data)
        trim_checks = [variant for variant in held_out_variants if variant in available]
        if trim_checks:
            color['unseen_trim_embedding'] = color_diagnostics(
                model, library, [('trim_embedding', with_trim)], trim_checks,
                preview.setdefault('unseen_trim_embedding', {}))
        painted, fields = transfer_paint_fields(model, data, held_out_variants)
        if painted:
            color['unseen_paint_transfer'] = color_diagnostics(
                model, library, [('paint_transfer', None)], painted,
                preview.setdefault('unseen_paint_transfer', {}), field_override=torch.stack(fields))
    if image_backgrounds and not image_pose:
        if not held_out_variants:
            parent_model = Cycle(parent_config)
            parent_model.load_state_dict(torch.load(source, weights_only=True, map_location='cpu')['state'])
        background_scores = evaluate_backgrounds(
            {str(parent): parent_model.eval(), str(number): model}, data,
            training_data['source_transmittance'], recipe=background_recipe)
        write_json(out / 'image-background-scores.json', background_scores)
    write_json(out / 'color-composition.json', color)
    for kind, results in color.items():
        votes = [row['prefers_requested'] for group in results.values() for row in group.values()]
        print(f'{kind.capitalize()} color combinations closest to the requested color: {sum(votes)}/{len(votes)}.')
    draw_preview(out, preview)

    provenance = dict(experiment=number, parent_experiment=parent,
        config=parent_record['config'] if config == parent_config else asdict(config),
        dropout=dropout, extra_objects=data['extra_objects'],
        color_variants=data['color_variants'], held_out_color_variants=held_out_variants,
        continuation_steps=steps + repair_steps + prior_repair_steps,
        source_checkpoint_sha256=parent_record['checkpoint_sha256'],
        dataset_sha256=hash_file(dataset_path), checkpoint=str(checkpoint.relative_to(out)),
        object_count=len(data['specs']), checkpoint_sha256=hash_file(checkpoint),
        quality_accepted=accepted, prompt_set=prompt_set, **repair)
    if reuse_parent_recipe:
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        parent_parameter_count = (parameter_count if config == parent_config else
                                  sum(value.numel() for value in torch.load(
                                      source, weights_only=True, map_location='cpu')['state'].values()))
        provenance.update(learning_rate=learning_rate, parameters=parameter_count,
                          parent_parameters=parent_parameter_count)
    if batch_size is not None:
        provenance['training_batch_size'] = batch_size
    if focus_new_meshes:
        provenance['growth_sampling'] = dict(new_start=parent_entry_count,
            recycled_sources='previous_entries', mesh_batch_new_fraction=0.5)
    if field_side is not None:
        provenance.update(source_field_side=parent_config.field_side, voxels=field_side ** 3,
                          source_dataset_sha256=parent_record['dataset_sha256'])
    if number in (39, 40):
        provenance.update(van_front_camera_yaw=VAN_FRONT, parent_quality_accepted=parent_record['quality_accepted'],
                          base_object_count=len(data['specs']) - len(data['color_variants']))
    if image_backgrounds:
        provenance['image_backgrounds'] = background_recipe
        if background_step_offset:
            provenance['image_background_step_offset'] = background_step_offset
    if image_pose:
        provenance['image_pose'] = pose_recipe
    if match_image_rotation:
        provenance['pose_matched_targets'] = MATCHED_TARGETS
    if deform_images:
        provenance['image_deformations'] = deformation_recipe
    if short_prompts:
        provenance['short_prompt_variations'] = True
    if normalize_framing:
        provenance['image_framing'] = FRAMING_RECIPE
    if corruption is not None:
        provenance['multiview_corruption'] = corruption
    if degrade_source_images:
        provenance['source_degradation'] = SOURCE_DEGRADATION_RECIPE
    if train_orbit_sources:
        provenance['orbit_sources'] = orbit_recipe
    if denoiser_only:
        provenance['denoiser_training'] = dict(denoiser_recipe,
            trained_parameters=sum(parameter.numel() for parameter in model.denoisers.parameters()))
    if silhouette is not None:
        provenance['silhouette_training'] = silhouette
    if strip_denoisers:
        provenance['strip_denoisers'] = True
    if image_field_mode is not None:
        provenance['image_field_training'] = dict(IMAGE_FIELD_RECIPE, mode=image_field_mode,
            trained_parameters=sum(parameter.numel() for parameter in model.image_field.parameters()))
    if not require_per_object:
        provenance['quality_criterion'] = 'mean'
    with TemporaryDirectory(dir=out) as temporary:
        staged = Path(temporary) / 'provenance.json'
        write_json(staged, provenance)
        staged.replace(out / staged.name)
    return model, data, gates, color


def draw_preview(out, preview):
    """Show one of the physical evaluation cameras for each finish."""
    import matplotlib.pyplot as plt
    rows = [(label, variant, target, render)
            for label, groups in preview.items()
            for group in ('held_out_3', 'cross_object_color', 'anchored_color', 'trim_embedding', 'paint_transfer')
            if group in groups
            for variant, (target, render) in groups[group].items()]
    if not rows:
        return
    figure, axes = plt.subplots(len(rows), 2, figsize=(5, 2.2 * len(rows)), squeeze=False)
    for (group, variant, target, prediction), (left, right) in zip(rows, axes):
        for axis, image in ((left, target), (right, prediction)):
            axis.imshow(image, origin='lower')
            axis.axis('off')
        left.set_title(f'{variant} · mesh', fontsize=9)
        wording = {'seen': 'trained color', 'unseen': 'unseen color',
                   'unseen_cross_object': 'embedded color', 'unseen_anchored': 'anchored color',
                   'unseen_trim_embedding': 'embedded trim',
                   'unseen_paint_transfer': 'paint transfer'}
        right.set_title(f'{wording[group]} · physical render', fontsize=9)
    figure.tight_layout()
    figure.savefig(out / 'color-preview.webp', dpi=110)
    plt.close(figure)
