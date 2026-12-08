"""Build local radiance targets for plausible finishes on existing mesh regions."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .core import Config
from .data import embed, mesh_targets, object_specs
from .mesh import load_object

# Source swatches select the body, casing, or natural surface. Glass, lamps,
# tires, hardware, and other differently colored parts keep their source RGBA.
PALETTES = {
    'Car': ('ea5f2a', 'hovering delivery van with cream trim and blue windows',
            {'red': 'b92d38', 'blue': '265ba7', 'purple': '663987', 'teal': '287f80'}),
    'Road van': ('ea5f2a', 'road van with an ivory roof, blue windows, and four rubber tires with steel rims',
                 {'red': 'b92d38', 'blue': '265ba7', 'purple': '663987', 'teal': '287f80'}),
    'Snow groomer': ('f5b300', 'snow groomer with a glazed cab, black tracks, and a front snow blade',
                     {'red': 'b92d38', 'blue': '265ba7'}),
    'Ski chalet': ('6c7982', 'ski chalet with a timber upper floor, stone base, and front balcony',
                   {'red-roofed': 'a2483e', 'green-roofed': '416e57'}),
    'Fuel station': ('2a9a9a', 'fuel station with a flat cream canopy, pumps, and a roadside sign',
                     {'red-trimmed': 'aa343d'}),
    'Bike-share bicycle': ('f93b78', 'bike-share bicycle with a silver step-through frame and black tires',
                           {'blue-guarded': '315eb1'}),
    'Traffic cone': ('e55c22', 'traffic cone with two white reflective bands and a square charcoal base',
                     {'yellow': 'e4b32b'}),
    'Paint bucket': ('3569b3', 'paint bucket with a tapered body, silver wire handle, and black hand grip',
                     {'red': 'b4363f'}),
    'Bench': ('b79067', 'wooden park bench with dark metal legs',
              {'honey-stained': 'b98b50', 'walnut-stained': '795538'}),
    'Streetlamp': ('80a18c', 'metal streetlamp with a curved arm',
                   {'dark green': '36583f', 'charcoal': '454a50'}),
    'Apple': ('b52c20', 'apple', {'green': '82a63d', 'golden': 'e1bd53'}),
    'Bench vise': ('363d47', 'painted bench vise with a sliding steel jaw',
                   {'red': 'a83833', 'blue': '31558b'}),
    'Espresso machine': ('ccd1d6', 'single-group espresso machine with a matching front panel',
                         {'copper': 'b87349', 'cream': 'e4d8be', 'red': 'a93139',
                          'blue': '265ba7', 'teal': '287f80'}),
    'Kick scooter': ('0a59c7', 'kick scooter with two wheels',
                   {'red': 'b44442', 'teal': '287f80', 'purple': '663987'}),
    'Cash register': ('4a4d54', 'cash register with a till drawer',
                      {'cream': 'd9ccad', 'navy': '333d58'}),
    'Microscope': ('dbd6c7', 'monocular bench microscope',
                   {'white': 'e9e9e3', 'gray': 'a4a8ac'}),
    'Metronome': ('783f1a', 'wooden pendulum metronome',
                  {'walnut-stained': '503627', 'honey-stained': 'ae7541'}),
    'Pedal trash bin': ('edeff2', 'pedal trash bin with a hinged lid',
                        {'brushed steel': 'a6abb0', 'dark gray': '565a60'}),
    'Food processor': ('9ea3a6', 'food processor with a clear bowl and a feed pusher',
                       {'cream': 'e4d7b9', 'red': 'ae3e42'}),
    'Drawer cabinet': ('66331a', 'wooden cabinet with sliding drawers',
                       {'walnut-stained': '684e3d', 'honey-stained': 'b07e49'}),
    'Wheelchair': ('babfc8', 'wheelchair with large rear wheels and armrests',
                   {'red-framed': 'a33d38', 'blue-framed': '36598f'}),
    'Vacuum cleaner': ('750f0b', 'vacuum cleaner with an articulated wand',
                       {'navy': '2d426d', 'teal': '267571'}),
    'Binoculars': ('1a1a1c', 'pair of binoculars',
                   {'olive': '4b5438', 'charcoal': '35383d'}),
    'Internet router': ('08090a', 'internet router',
                        {'white': 'd9dbe0', 'charcoal': '3a3b3e'}),
    'Laptop': ('303337', 'open clamshell laptop',
               {'silver': 'b7bcc4', 'navy': '323b58'}),
    'Traffic signal': ('81a28d', 'traffic signal housing with red, yellow, and green lamps',
                       {'black': '28292d', 'dark green': '426044'}),
    'City bus': ('e7ecea', 'painted city bus with rows of passenger windows',
                 {'blue': '265ba7', 'red': 'b92d38', 'purple': '663987', 'teal': '287f80'}),
    'Crow': ('323c49', 'crow with folded wings and a pointed beak',
             {'blue-black': '263142', 'brown-black': '3b3430'}),
    'Control tower': ('c6c6b9', 'airport control tower with a broad observation room',
                      {'cream': 'd5c4a5', 'light gray': 'b1b6bd'}),
    'Fox': ('da6e28', 'fox with pointed ears and a bushy tail',
            {'pale russet': 'c68a60', 'deep russet': 'a9522b'}),
}

VAN_TRIM_SOURCE = 'f0ebde'
ROAD_VAN_BODY_DETAIL = 'ca4d22'
ROAD_VAN_BODY_DETAIL_PAINT = {'red': '98232d', 'blue': '1e4a89', 'purple': '532e6e', 'teal': '206767'}
BODY_DETAIL_PAINT = {
    'Road van': (ROAD_VAN_BODY_DETAIL, ROAD_VAN_BODY_DETAIL_PAINT),
    'Ski chalet': ('516069', {'red-roofed': '7c352e', 'green-roofed': '315540'}),
}
VAN_TRIMS = {
    'silver-trim': ('silver', 'b6bec8'),
    'charcoal-trim': ('charcoal', '424750'),
    'navy-trim': ('navy', '35476a'),
}


def variant_names():
    variants = {f'{name.lower().replace(" ", "-")}:{finish.replace(" ", "-")}': (name, finish)
                for name, (_, _, finishes) in PALETTES.items() for finish in finishes}
    variants.update({f'car:{color}+{trim}': ('Car', color)
                     for color in PALETTES['Car'][2] for trim in VAN_TRIMS})
    return variants


def default_color_variants(specs):
    """Choose the first configured alternate finish for each eligible new object."""
    defaults = {}
    for key, (name, _) in variant_names().items():
        defaults.setdefault(name, key)
    return [defaults[spec['name']] for spec in specs if spec['name'] in defaults]


def recolor_region(rgba, original_rgba, swatch, replacement, tolerance):
    source = np.frombuffer(bytes.fromhex(swatch), dtype=np.uint8)
    target = np.frombuffer(bytes.fromhex(replacement), dtype=np.uint8)
    delta = original_rgba[:, :3] * 255 - source
    mask = (original_rgba[:, 3] >= 0.99) & (np.abs(delta).max(axis=1) <= tolerance)
    if not mask.any():
        raise ValueError(f'Source swatch #{swatch} not found for the recolor')
    rgba[mask, :3] = np.clip((target + delta[mask]) / 255, 0, 1)
    return int(mask.sum())


def recolored_object(spec, name, finish, variant):
    swatch, description, finishes = PALETTES[name]
    obj = load_object(spec)
    original_rgba = obj['rgba']
    rgba = original_rgba.copy()
    tolerance = 24 if name in ('Bench', 'Streetlamp', 'Traffic signal', 'Crow') else 3
    changed = recolor_region(rgba, original_rgba, swatch, finishes[finish], tolerance)
    if name in BODY_DETAIL_PAINT:
        detail_source, detail_paints = BODY_DETAIL_PAINT[name]
        changed += recolor_region(rgba, original_rgba, detail_source, detail_paints[finish], tolerance)
    _, _, trim = variant.partition('+')
    trim_metadata = {}
    if trim:
        trim_finish, trim_swatch = VAN_TRIMS[trim]
        trim_changed = recolor_region(rgba, original_rgba, VAN_TRIM_SOURCE, trim_swatch, 3)
        description = description.replace('cream trim', f'{trim_finish} trim')
        trim_metadata = dict(trim_finish=trim_finish, trim_source_swatch=VAN_TRIM_SOURCE,
                             trim_swatch=trim_swatch, recolored_trim_vertices=trim_changed)
    obj['rgba'] = rgba
    return obj, swatch, description, finishes[finish], changed, trim_metadata


def append_color_variants(root, config, data, variants, samples=640_000):
    """Append deterministic recolors, reusing the original surface sample seeds."""
    existing = data.get('color_variants', [])
    if not variants or len(set(variants)) != len(variants) or set(variants).intersection(existing):
        raise ValueError('Select a nonempty set of distinct color variants')
    specs = object_specs(root, data['extra_objects'], data.get('yaw_degrees'))
    by_name = {spec['name']: (index, spec) for index, spec in enumerate(specs)}
    catalog = variant_names()
    additions = []
    tensors = {key: [] for key in ('field', 'image', 'multiview', 'heldout')}
    for variant in variants:
        name, finish = catalog[variant]
        index, spec = by_name[name]
        obj, swatch, description, target_swatch, changed, trim_metadata = recolored_object(
            spec, name, finish, variant)
        for key, value in mesh_targets(obj, config, samples, seed=731565 + index).items():
            tensors[key].append(value)
        object_name = 'van' if name == 'Car' else name.lower()
        display_name = f'{finish.capitalize()} {object_name}'
        if trim_metadata:
            display_name += f" with {trim_metadata['trim_finish']} trim"
        article = 'An' if finish[0].lower() in 'aeiou' else 'A'
        with spec['path'].open('rb') as source_file:
            source_hash = hashlib.file_digest(source_file, 'sha256').hexdigest()
        if 'yaw_degrees' in spec:
            trim_metadata['yaw_degrees'] = spec['yaw_degrees']
        additions.append(dict(name=display_name, description=f'{article} {finish} {description}.',
                              color_variant=variant, source_object=name, source_swatch=swatch,
                              source_sha256=source_hash, target_swatch=target_swatch,
                              recolored_vertices=changed, **trim_metadata))
    result = dict(data, specs=[*data['specs'], *additions], color_variants=[*existing, *variants])
    for key, values in tensors.items():
        result[key] = torch.cat((data[key], torch.stack(values)))
    result['text'] = torch.cat((data['text'], embed(additions, root)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base_dataset', type=Path)
    parser.add_argument('output', type=Path)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--variant', action='append', choices=variant_names())
    selection.add_argument('--all', action='store_true')
    args = parser.parse_args()
    if args.output.resolve() == args.base_dataset.resolve():
        parser.error('The output must be separate from the base dataset.')
    root = Path(__file__).resolve().parents[3]
    data = torch.load(args.base_dataset, map_location='cpu', weights_only=True)
    base_names = {spec['name'] for spec in data['specs']}
    variants = ([variant for variant, (name, _) in variant_names().items() if name in base_names]
                if args.all else args.variant)
    result = append_color_variants(root, Config.from_dict(data['config']), data, variants)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        staged = Path(temporary) / 'dataset.pt'
        torch.save(result, staged)
        staged.replace(args.output)
    print(f'Wrote {len(variants)} variants to {args.output}')


if __name__ == '__main__':
    main()
