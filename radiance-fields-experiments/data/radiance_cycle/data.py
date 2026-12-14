"""Deterministic local mesh teachers and the existing frozen text embedding."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
import trimesh
from .core import BACKGROUND, FACES, ISO
from .mesh import load_object, render_mesh, surface_colors

UPRIGHT = (-0.07358083873987198,0.08095066249370575,-0.20533037185668945,0.9725596308708192)


def asset_catalog(root):
    folder = Path(root) / 'radiance-fields-experiments/data/radiance_cycle'
    assets = json.loads(Path(__file__).with_name('assets.json').read_text())['assets']
    trellis = folder / 'trellis-assets.json'
    if trellis.is_file():
        additions = json.loads(trellis.read_text())['assets']
        if assets.keys() & additions.keys():
            raise ValueError('Duplicate object IDs in the TRELLIS catalog')
        assets.update(additions)
    return assets


def object_specs(root, extra_objects=(), yaw_degrees=None):
    specs = [
        dict(name='Car',path=root/'pages/3d_games_and_rendering_research/models/flying-cars/hover-van.glb',
             description='An orange and cream hovering delivery van with blue windows.',upright=UPRIGHT),
        dict(name='Bench',path=root/'pages/3d_games_and_rendering_research/neural-lod/jobines/bench.glb',
             description='A wooden park bench with a slatted seat, backrest, and dark metal legs.',upright=None),
        dict(name='Streetlamp',path=root/'pages/3d_games_and_rendering_research/neural-lod/jobines/lamp.glb',
             description='A tall green metal streetlamp with a curved arm and a glowing lamp.',upright=None),
    ]

    if len(set(extra_objects)) != len(extra_objects):
        raise ValueError('Extra objects must be unique')
    assets = asset_catalog(root)
    for key in extra_objects:
        if key not in assets:
            raise ValueError(f'Unknown extra object: {key}. Available: {tuple(assets)}')
        asset = assets[key]
        path = root / asset['path']
        if not path.exists():
            if 'trellis' in asset:
                raise FileNotFoundError(f'Missing {key}: {path}. Run python scripts/fetch_radiance_trellis.py --restore {key}')
            if 'source_url' not in asset:
                raise FileNotFoundError(f'Missing {key}: {path}. This asset is stored in the repository.')
            raise FileNotFoundError(f'Missing {key}: {path}. Run PYTHONPATH=radiance-fields-experiments/data python -m radiance_cycle.fetch_assets')
        if hashlib.sha256(path.read_bytes()).hexdigest() != asset['source_sha256']:
            raise ValueError(f'Selected asset hash differs: {key}')
        specs.append(dict(asset, path=path, upright=None))
    if yaw_degrees is not None:
        for spec in specs:
            if spec['name'] in yaw_degrees:
                spec['yaw_degrees'] = yaw_degrees[spec['name']]
            elif 'yaw_degrees' not in spec:
                raise KeyError(f"No yaw specified for {spec['name']}")
    return specs


def surface_field(obj, side, samples=300_000, seed=731565, *, opacity_only=False, shaded=True):
    """Rasterize a one-cell-thick surface shell. Not a watertight solid inference.

    Mean material opacity per occupied node is opacity over reference spacing h.
    This preserves windows as partial opacity. Thin geometry and overlaps are
    approximations to measure against mesh renders before training the network.
    """
    mesh = obj['mesh']
    points,face = trimesh.sample.sample_surface(mesh,samples,seed=seed)
    bary = trimesh.triangles.points_to_barycentric(mesh.triangles[face],points)
    rgba = surface_colors(obj, face, bary)
    cells = np.rint((points+1)*(side-1)/2).astype(int).clip(0,side-1)
    index = np.ravel_multi_index(cells.T,(side,side,side))
    counts = np.maximum(np.bincount(index,minlength=side**3),1)
    if opacity_only:
        opacity = np.bincount(index, weights=rgba[:, 3], minlength=side**3) / counts
        return torch.from_numpy(opacity.reshape(side, side, side).astype('float32'))
    if shaded:
        normals = (mesh.vertex_normals[mesh.faces[face]]*bary[...,None]).sum(1)
        lengths = np.sqrt((normals*normals).sum(1,keepdims=True))
        unit = normals/np.maximum(lengths,1e-8)
        light = np.array([-0.4,0.8,0.6])/np.sqrt(1.16)
        rgba[:,:3] *= (0.42+0.58*np.maximum(0,unit@light))[:,None]
    channels = [np.bincount(index,weights=rgba[:,i],minlength=side**3)/counts for i in range(4)]
    return torch.from_numpy(np.stack(channels,-1).reshape(side,side,side,4).astype('float32'))


@lru_cache(maxsize=1)
def _text_encoder(root, offline):
    from transformers import AutoTokenizer, AutoModel
    kwargs = dict(cache_dir=root/'.venv/model-cache',local_files_only=offline)
    tokenizer = AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2',**kwargs)
    encoder = AutoModel.from_pretrained('sentence-transformers/all-MiniLM-L6-v2',use_safetensors=True,**kwargs).eval()
    return tokenizer, encoder


def embed(specs, root, offline=True, *, device='cpu'):
    tokenizer, encoder = _text_encoder(root, offline)
    device = torch.device(device)
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    if next(encoder.parameters()).device != device:
        encoder.to(device)
    tokens = tokenizer([s['description'] for s in specs],padding=True,truncation=True,max_length=128,return_tensors='pt')
    tokens = {name: value.to(device) for name, value in tokens.items()}
    with torch.no_grad():
        hidden = encoder(**tokens).last_hidden_state
        mask = tokens['attention_mask'][...,None]
        vectors = (hidden*mask).sum(1)/mask.sum(1).clamp_min(1)
    return vectors.cpu().clone()


def prompt_variations(specs):
    """Return training and evaluation wording that describes the same object."""
    def wording(template):
        return [template.format(name=spec['name'].lower(),
                                description=spec['description'].rstrip('.'))
                for spec in specs]

    return {
        'training': [
            wording('Show me this object: {description}.'),
            wording('{description}. The object is a {name}.'),
            wording('Render this {name}: {description}.'),
        ],
        'held_out': [
            wording('A 3D view of this object. {description}.'),
            wording('{description}. Please reconstruct the {name}.'),
        ],
    }


def expanded_prompt_variations(specs, paraphrases):
    prompts = prompt_variations(specs)
    original = [spec['description'] for spec in specs]
    rewritten = [paraphrases.get(spec['name'], (spec['description'],))[0] for spec in specs]
    withheld = [paraphrases.get(spec['name'], (None, f"Recreate this object. {spec['description']}"))[1]
                for spec in specs]
    prompts['training'].append(rewritten)
    for template in ('Create a 3D model of this object: {}',
                     'The geometry should match this description: {}',
                     'Depict the following object in three dimensions. {}'):
        prompts['training'].append([template.format(description) for description in original])
    prompts['training'].extend([
        [f'Make a 3D asset from this description. {prompt}' for prompt in rewritten],
        [f'{prompt} Show its shape and colors.' for prompt in rewritten],
    ])
    prompts['held_out'].append(withheld)
    return prompts


def embed_prompt_variations(groups, root):
    """Return [wording, object, embedding dimension] for a list of prompt groups."""
    return torch.stack([embed([{'description': prompt} for prompt in group], root) for group in groups])


def mesh_targets(obj, config, samples, seed):
    def rgb(yaw, pitch):
        image = render_mesh(obj, yaw, pitch, config.image_side)
        return torch.from_numpy((image[...,:3]*image[...,3:]+np.array(BACKGROUND)*(1-image[...,3:])).astype('float32'))

    views = [rgb(yaw, pitch) for _, yaw, pitch in FACES]
    return {
        'field': surface_field(obj, config.field_side, samples, seed),
        'image': rgb(*ISO),
        'multiview': torch.cat((torch.cat(views[:3], 1), torch.cat(views[3:], 1)), 0),
        'heldout': torch.stack([rgb(yaw, pitch) for yaw, pitch in ((31, 17), (211, -23), (77, 52))]),
    }


def build_dataset(root, config, samples=300_000, offline=True, extra_objects=()):
    specs = object_specs(Path(root), extra_objects=extra_objects)
    fields,images,multiview,heldout = [],[],[],[]
    def rgb(image):
        return torch.from_numpy((image[...,:3]*image[...,3:]+np.array(BACKGROUND)*(1-image[...,3:])).astype('float32'))
    for i,spec in enumerate(specs):
        obj = load_object(spec)
        fields.append(surface_field(obj,config.field_side,samples,731565+i))
        images.append(rgb(render_mesh(obj,*ISO,config.image_side)))
        views = [rgb(render_mesh(obj,yaw,pitch,config.image_side)) for _,yaw,pitch in FACES]
        multiview.append(torch.cat((torch.cat(views[:3],1),torch.cat(views[3:],1)),0))
        heldout.append(torch.stack([rgb(render_mesh(obj,yaw,pitch,config.image_side))
                                   for yaw,pitch in ((31,17),(211,-23),(77,52))]))
    vectors = embed(specs,Path(root),offline)
    if vectors.shape[1]!=config.text_dim:
        raise ValueError('Embedding size and config.text_dim differ')
    return dict(text=vectors,image=torch.stack(images),multiview=torch.stack(multiview),
                field=torch.stack(fields),heldout=torch.stack(heldout),specs=[{k:v for k,v in s.items() if k!='path'} for s in specs])
