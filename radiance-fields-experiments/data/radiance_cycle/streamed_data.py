"""Build and sample bounded batches for the original text/image/multiview field cycle."""
from functools import lru_cache
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .backgrounds import PATTERNED_RECIPE
from .core import BACKGROUND, ISO, Config
from .data import mesh_targets
from .mesh import load_object, render_mesh
from .multiview_corruption import recipe as corruption_recipe
from .silhouette import RECIPE as SILHOUETTE_RECIPE
from .source_degradation import RECIPE as SOURCE_RECIPE

TARGETS = ('image', 'multiview', 'field', 'heldout')


def file_digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def unique_objects(specs):
    return {spec.get('source_object', spec['name']).casefold() for spec in specs}


def catalog_growth(parent, candidates, count):
    """Retain inherited variants while counting underlying mesh subjects once."""
    groups = unique_objects(parent)
    hashes = {spec.get('source_sha256') for spec in parent}
    assets = {spec.get('id') for spec in parent}
    labels = {spec['name'].casefold() for spec in parent}
    new = []
    for spec in candidates:
        if len(groups) == count:
            break
        name = spec.get('source_object', spec['name'])
        if name.casefold() in groups or spec['source_sha256'] in hashes or spec.get('id') in assets:
            continue
        label = spec['name']
        if label.casefold() in labels:
            label = f'{label} {spec["id"].removeprefix("trellis-")[:8]}'
        new.append(dict(spec, name=label, source_object=name))
        groups.add(name.casefold())
        labels.add(label.casefold())
        hashes.add(spec['source_sha256'])
        assets.add(spec.get('id'))
    if len(groups) != count:
        raise ValueError(f'Only {len(groups)} distinct subjects available for a {count}-object experiment')
    return new


def build_row(root, config_values, folder, spec):
    destination = folder / f'{spec["source_sha256"]}.npz'
    if destination.is_file():
        return destination
    config = Config.from_dict(config_values)
    path = root / spec['path']
    if file_digest(path) != spec['source_sha256']:
        raise ValueError(f'Source hash mismatch for {spec["name"]}')
    obj = load_object(dict(spec, path=path))
    targets = mesh_targets(obj, config, samples=640_000, seed=731565)
    alpha = render_mesh(obj, *ISO, config.image_side)[..., 3:]
    if not np.isfinite(alpha).all() or not (alpha >= .5).any():
        raise ValueError(f'Invalid isometric mesh render for {spec["name"]}')
    if not targets['field'][..., 3].any():
        raise ValueError(f'Empty surface field for {spec["name"]}')
    arrays = {key: value.mul(255).round_().clamp_(0, 255).byte().numpy() for key, value in targets.items()}
    arrays['alpha'] = np.uint8(np.clip(alpha * 255 + .5, 0, 255))
    with NamedTemporaryFile(dir=folder, prefix=f'{destination.stem}-', suffix='.pending', delete=False) as output:
        pending = Path(output.name)
        try:
            np.savez_compressed(output, **arrays)
            output.close()
            pending.replace(destination)
        finally:
            pending.unlink(missing_ok=True)
    return destination


@lru_cache(maxsize=8)
def read_row(path):
    with np.load(path, allow_pickle=False) as bundle:
        return {key: torch.from_numpy(bundle[key]) for key in bundle.files}


class CycleRows:
    def __init__(self, base, additions, paths):
        self.base = base
        self.specs = [*base['specs'], *additions]
        self.paths = paths
        self.inherited = len(base['specs'])

    def __len__(self):
        return len(self.specs)

    def target(self, key, index):
        if index < self.inherited:
            if key == 'alpha':
                image = self.base['image'][index]
                return ((image - image.new_tensor(BACKGROUND)).abs().amax(-1, keepdim=True) > .02).float()
            return self.base[key][index]
        encoded = read_row(self.paths[index - self.inherited])[key]
        decoded = encoded.float().div_(255)
        if key in ('image', 'multiview', 'heldout'):
            background = decoded.new_tensor(BACKGROUND)
            matte = (encoded == (background * 255).round().byte()).all(dim=-1, keepdim=True)
            decoded = torch.where(matte, background, decoded)
        return decoded

    def batch(self, indices, keys=(*TARGETS, 'alpha')):
        return {key: torch.stack([self.target(key, index) for index in indices]) for key in keys}

    def training_data(self, text, variants):
        subjects = [spec.get('source_object', spec['name']).casefold() for spec in self.specs]
        subject_index = {name: index for index, name in enumerate(dict.fromkeys(subjects))}
        subject_ids = torch.tensor([subject_index[name] for name in subjects])

        @lru_cache(maxsize=2)
        def donor_subjects(device):
            return subject_ids.to(device)

        def stream_rows(rows):
            batch = {key: value.to(rows.device) for key, value in self.batch(rows.tolist()).items()}
            batch['source_transmittance'] = 1 - batch.pop('alpha')
            donor_ids = donor_subjects(rows.device)
            batch['source_overlay_weights'] = (donor_ids[rows, None] != donor_ids).float()
            return batch

        def donors(rows):
            batch = self.batch(rows.tolist(), ('image', 'alpha'))
            background = batch['image'].new_tensor(BACKGROUND)
            premultiplied = (batch['image'] - (1 - batch['alpha']) * background).clamp_min(0)
            return torch.cat((premultiplied, batch['alpha']), dim=-1).to(rows.device)

        return dict(text=text, text_variants=variants, stream_rows=stream_rows,
                    background_recipe=PATTERNED_RECIPE, source_degradation=SOURCE_RECIPE,
                    source_overlay_rgba=donors, multiview_corruption=corruption_recipe(15),
                    silhouette_training=dict(SILHOUETTE_RECIPE, cameras=4))
