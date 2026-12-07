"""Rerender targets with the front of each object aligned to the delivery van."""
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .color_variants import append_color_variants, recolored_object, variant_names
from .data import embed, mesh_targets, object_specs, surface_field
from .mesh import load_object

# Azimuths of the source fronts, located using the listed physical landmarks.
# The van's windscreen and headlights are on the +Z side (camera yaw 180°).
SOURCE_FRONTS = {
    'Car': (180, 'windscreen and headlights'),
    'Bench': (0, 'seating side of the backrest'),
    'Streetlamp': (90, 'direction of cantilever arm'),
    'Apple': (None, 'no directional front'),
    'Bench vise': (270, 'adjustment screw and handle'),
    'Espresso machine': (180, 'brew group and control panel'),
    'Kick scooter': (90, 'front wheels and handlebar'),
    'Cash register': (90, 'operator keypad and till drawer'),
    'Microscope': (90, 'open specimen stage'),
    'Metronome': (0, 'pendulum and scale'),
    'Pedal trash bin': (180, 'foot pedal'),
    'Food processor': (0, 'control buttons'),
    'Drawer cabinet': (180, 'drawer pulls'),
    'Wheelchair': (90, 'footrests and seat opening'),
    'Vacuum cleaner': (90, 'hose and floor nozzle'),
    'Binoculars': (90, 'objective lenses'),
    'Internet router': (0, 'status lights'),
    'Laptop': (180, 'trackpad and unhinged edge'),
    'Traffic signal': (0, 'traffic light lenses'),
    'City bus': (90, 'windscreen and headlights'),
    'Crow': (90, 'beak'),
    'Control tower': (0, 'entrance facade'),
    'Fox': (90, 'snout'),
    'Stove top': (0, 'control knobs'),
    'Sailboat': (90, 'bow'),
}
VAN_FRONT = SOURCE_FRONTS['Car'][0]
YAW_DEGREES = {
    name: (0 if front is None else (VAN_FRONT - front + 180) % 360 - 180)
    for name, (front, _) in SOURCE_FRONTS.items()
}
VISUAL_TARGETS = ('image', 'multiview', 'field', 'heldout')
EXPANSION_OBJECTS = ('stove_top', 'sailboat')


def finer_field_dataset(root, config, parent, path, samples=640_000):
    """Revoxelize the original and recolored meshes, preserving all 2D targets."""
    if not path.exists():
        specs = object_specs(root, parent['extra_objects'], parent.get('yaw_degrees'))
        by_name = {spec['name']: (index, spec) for index, spec in enumerate(specs)}
        variants = variant_names()
        field = torch.empty((len(parent['specs']), config.field_side, config.field_side,
                             config.field_side, 4), dtype=parent['field'].dtype)
        for row, entry in enumerate(parent['specs']):
            variant = entry.get('color_variant')
            if variant:
                name, finish = variants[variant]
                index, spec = by_name[name]
                obj, *_ = recolored_object(spec, name, finish, variant)
            else:
                index, spec = by_name[entry['name']]
                obj = load_object(spec)
            if row % 10 == 0:
                print(f'Voxelizing mesh {row + 1}/{len(field)} at {config.field_side}³', flush=True)
            field[row] = surface_field(obj, config.field_side, samples, seed=731565 + index)
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temporary:
            staged = Path(temporary) / path.name
            torch.save(dict(parent, config=asdict(config), field=field), staged)
            staged.replace(path)
    dataset = torch.load(path, weights_only=True, map_location='cpu')
    if (dataset['config'] != asdict(config) or dataset['specs'] != parent['specs']
            or dataset['field'].shape != (len(parent['specs']), *(config.field_side,) * 3, 4)
            or any(not torch.equal(dataset[key], parent[key])
                   for key in ('text', 'image', 'multiview', 'heldout'))):
        raise ValueError(f'{path} does not preserve the parent dataset and requested voxel shape')
    return dataset


def align_dataset(root, config, parent, samples=640_000):
    """Preserve text and row order while regenerating the rotated geometry and views."""
    specs = object_specs(root, parent['extra_objects'], YAW_DEGREES)
    by_name = {spec['name']: (i, spec) for i, spec in enumerate(specs)}
    data = dict(parent, yaw_degrees=YAW_DEGREES,
                **{key: parent[key].clone() for key in VISUAL_TARGETS})
    data['specs'] = [
        dict(spec, yaw_degrees=YAW_DEGREES[spec.get('source_object', spec['name'])])
        for spec in parent['specs']
    ]
    rotated_variants = []
    for row, spec in enumerate(data['specs']):
        if not spec['yaw_degrees']:
            continue
        if 'color_variant' in spec:
            rotated_variants.append((row, spec['color_variant']))
            continue
        index, original = by_name[spec['name']]
        targets = mesh_targets(load_object(original), config, samples, seed=731565 + index)
        for key, value in targets.items():
            data[key][row] = value
    if rotated_variants:
        rows, variants = zip(*rotated_variants)
        rerendered = append_color_variants(root, config, dict(data, color_variants=[]), variants, samples)
        for key in VISUAL_TARGETS:
            data[key][list(rows)] = rerendered[key][-len(variants):]
    return data


def add_aligned_objects(root, config, parent, extra_objects, samples=640_000):
    """Append base meshes while preserving the existing aligned dataset prefix."""
    if not extra_objects or set(extra_objects).intersection(parent['extra_objects']):
        raise ValueError('Select new base objects for the aligned dataset')
    keys = [*parent['extra_objects'], *extra_objects]
    yaw_degrees = parent.get('yaw_degrees')
    specs = object_specs(root, keys, yaw_degrees)
    start = len(specs) - len(extra_objects)
    new_specs = specs[start:]
    targets = [
        mesh_targets(load_object(spec), config, samples, seed=731565 + index)
        for index, spec in enumerate(new_specs, start=start)
    ]
    data = dict(parent, extra_objects=keys)
    if yaw_degrees is not None:
        data['yaw_degrees'] = yaw_degrees | {spec['name']: spec['yaw_degrees'] for spec in new_specs}
    data['specs'] = [*parent['specs'], *[{key: value for key, value in spec.items() if key != 'path'}
                                     for spec in new_specs]]
    data['text'] = torch.cat((parent['text'], embed(new_specs, root)))
    for key in VISUAL_TARGETS:
        data[key] = torch.cat((parent[key], torch.stack([row[key] for row in targets])))
    return data


def aligned_experiment_dataset(root, config, parent, path, number, variants):
    if not path.exists():
        if number == 39:
            dataset = align_dataset(root, config, parent)
        else:
            dataset = add_aligned_objects(root, config, parent, EXPANSION_OBJECTS)
            dataset = append_color_variants(root, config, dataset, variants)
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temporary:
            staged = Path(temporary) / path.name
            torch.save(dataset, staged)
            staged.replace(path)
    dataset = torch.load(path, weights_only=True, map_location='cpu')
    count = len(parent['specs'])
    if (dataset['yaw_degrees'] != YAW_DEGREES
            or dataset['color_variants'] != [*parent['color_variants'], *variants]
            or not torch.equal(dataset['text'][:count], parent['text'])
            or [spec['name'] for spec in dataset['specs'][:count]] != [spec['name'] for spec in parent['specs']]):
        raise ValueError(f'{path} does not match the aligned experiment recipe')
    if number == 39:
        unchanged = [i for i, spec in enumerate(dataset['specs']) if not spec['yaw_degrees']]
        if any(not torch.equal(dataset[key][unchanged], parent[key][unchanged]) for key in VISUAL_TARGETS):
            raise ValueError('Orientation changed targets with a zero-degree rotation')
    elif (dataset['extra_objects'] != [*parent['extra_objects'], *EXPANSION_OBJECTS]
          or dataset['specs'][:count] != parent['specs']
          or any(not torch.equal(dataset[key][:count], parent[key]) for key in VISUAL_TARGETS)):
        raise ValueError('Expansion changed inherited aligned targets')
    return dataset
