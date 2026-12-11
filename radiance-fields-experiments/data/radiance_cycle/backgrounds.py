"""Vary the backdrop of mesh image prompts while retaining color and geometry."""
import math

import torch
from torch.nn.functional import normalize

from .core import BACKGROUND, ISO

RECIPE = dict(version=1, seed=49201, clean_probability=0.25,
              styles=['solid', 'linear', 'radial'], evaluation_seed=49202)
PATTERNED_RECIPE = dict(RECIPE, version=2, styles=[*RECIPE['styles'], 'white_noise', 'stripes'],
                        pattern_evaluation_seed=52026, stripe_width_fraction=[2 / 64, 12 / 64])


def source_objects(root, data, *, rows=None):
    """Load meshes in the dataset's row order, including recolors."""
    from .color_variants import recolored_object, variant_names
    from .data import object_specs
    from .mesh import load_object

    specs = object_specs(root, data['extra_objects'], data.get('yaw_degrees'))
    by_name = {spec['name']: spec for spec in specs}
    variants = variant_names()
    entries = data['specs'] if rows is None else (data['specs'][index] for index in rows)
    for entry in entries:
        variant = entry.get('color_variant')
        if variant:
            name, finish = variants[variant]
            obj, *_ = recolored_object(by_name[name], name, finish, variant)
        else:
            obj = load_object(by_name[entry['name']])
        yield obj


def source_transmittance(root, data):
    """Recover the true isometric alpha, including translucent surfaces."""
    from .mesh import render_mesh

    transmittance = []
    for entry, image, obj in zip(data['specs'], data['image'], source_objects(root, data)):
        rgba = torch.from_numpy(render_mesh(obj, *ISO, image.shape[0]))
        clear = 1 - rgba[..., 3:]
        reference = rgba[..., :3] * rgba[..., 3:] + clear * image.new_tensor(BACKGROUND)
        torch.testing.assert_close(reference, image, atol=2e-6, rtol=0,
                                   msg=f"Source render differs for {entry['name']}")
        transmittance.append(clear)
    return torch.stack(transmittance)


def backdrop(draws, side, *, recipe=RECIPE, generator=None):
    """Create one RGB backdrop per row using uniform random draws in [0, 1]."""
    colors = draws[:, :6].reshape(-1, 2, 3)
    kind = (draws[:, 6] * len(recipe['styles'])).long()[:, None, None]
    x = torch.linspace(0, 1, side, device=draws.device, dtype=draws.dtype)[None, None, :]
    y = x.transpose(1, 2)
    center_x, center_y = (0.1 + 0.8 * draws[:, 7:9, None, None]).unbind(1)
    angle = 2 * math.pi * draws[:, 9, None, None]
    spread = 0.25 + 0.65 * draws[:, 10, None, None]
    linear = 0.5 + ((x - center_x) * angle.cos() + (y - center_y) * angle.sin()) / spread
    radial = ((x - center_x).square() + (y - center_y).square()).sqrt() / spread
    weight = torch.where(kind == 0, 0, torch.where(kind == 1, linear, radial))
    if 'stripes' in recipe['styles']:
        narrow, wide = recipe['stripe_width_fraction']
        widths = torch.rand((len(draws), math.ceil(2 / narrow)), generator=generator,
                            device=draws.device, dtype=draws.dtype)
        edges = (narrow + (wide - narrow) * widths).cumsum(1)
        phase = 0.8 + wide * draws[:, 10, None, None]
        distance = (x - 0.5) * angle.cos() + (y - 0.5) * angle.sin() + phase
        band = torch.searchsorted(edges, distance.flatten(1).contiguous()).reshape_as(distance)
        weight = torch.where(kind == recipe['styles'].index('stripes'), band % 2, weight)
    color = torch.lerp(colors[:, 0, None, None], colors[:, 1, None, None],
                       weight.clamp(0, 1)[..., None])
    if 'white_noise' in recipe['styles']:
        noise = torch.rand((len(draws), side, side, 1), generator=generator,
                           device=draws.device, dtype=draws.dtype)
        color = torch.where((kind == recipe['styles'].index('white_noise'))[..., None], noise, color)
    return color


def composite(images, transmittance, background):
    """Replace the old backdrop contribution in the existing composite."""
    return (images + transmittance * (background - images.new_tensor(BACKGROUND))).clamp(0, 1)


def training_images(images, transmittance, step, *, recipe=RECIPE):
    # A dedicated generator keeps prompt sampling stable and the recipe reproducible by step.
    generator = torch.Generator(device=images.device).manual_seed(recipe['seed'] + step)
    draws = torch.rand(len(images), 12, generator=generator, device=images.device)
    augmented = composite(images, transmittance, backdrop(draws, images.shape[1], recipe=recipe, generator=generator))
    return torch.where(draws[:, 11, None, None, None] < recipe['clean_probability'],
                       images, augmented)


@torch.no_grad()
def evaluate_backgrounds(models, data, transmittance, *, recipe=RECIPE):
    """Compare image-prompt retrieval against canonical subject embeddings."""
    images = data['image']
    texts = normalize(data['text'])
    rows = torch.arange(len(images))
    subjects = [spec.get('source_object', spec['name']) for spec in data['specs']]
    subject_match = torch.tensor([[a == b for b in subjects] for a in subjects])
    generator = torch.Generator().manual_seed(recipe['evaluation_seed'])
    results = {label: {} for label in models}
    for kind, name in enumerate(['canonical', *recipe['styles']], start=-1):
        scores = {label: [] for label in models}
        for _ in range(1 if kind < 0 else 8):
            inputs = images
            if kind >= 0:
                draws = torch.rand(len(images), 11, generator=generator)
                draws[:, 6] = (kind + 0.5) / len(recipe['styles'])
                inputs = composite(images, transmittance,
                                   backdrop(draws, images.shape[1], recipe=recipe, generator=generator))
            for label, model in models.items():
                embedding = model.run(inputs, start='image_to_multiview')
                similarities = normalize(embedding) @ texts.T
                nearest = similarities.argmax(dim=1)
                scores[label].append((nearest == rows, subject_match[rows, nearest],
                                      similarities[rows, rows]))
        for label, values in scores.items():
            exact, subject, similarity = (torch.cat(group) for group in zip(*values))
            results[label][name] = dict(exact_top1=int(exact.sum()), subject_top1=int(subject.sum()),
                                        total=len(exact), mean_cosine=float(similarity.mean()))
    return results
