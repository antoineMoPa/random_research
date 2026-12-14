"""Render both decoded fields with the same camera and lighting as the source mesh."""
from html import escape

import numpy as np
from PIL import Image
from skimage.measure import marching_cubes
import torch
import trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector

from blocks import ISO
from radiance_cycle.core import BACKGROUND
from radiance_cycle.mesh import render_mesh

LEVEL = .05
SIDE = 128
VIEWS = [('Input angle', ISO), ('Opposite angle', (ISO[0] + 180, ISO[1]))]


@torch.no_grad()
def decoded_mesh(field, code):
    axis = torch.linspace(-1, 1, SIDE, device=code.device)
    xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), -1).reshape(-1, 3)
    distances = torch.cat([field.decode(code[None], chunk[None])[0, :, 0].contiguous()
                           for chunk in xyz.split(65536)]).reshape(SIDE, SIDE, SIDE).cpu().numpy()
    if not distances.min() < LEVEL < distances.max():
        return None
    vertices, faces, _, _ = marching_cubes(distances, level=LEVEL, allow_degenerate=False)
    vertices = vertices * (2 / (SIDE - 1)) - 1
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    points = torch.as_tensor(vertices.copy(), device=code.device)
    rgba = torch.cat([field.decode(code[None], chunk[None])[0, :, 1:]
                      for chunk in points.split(65536)]).cpu().numpy()
    return dict(mesh=mesh, rays=RayMeshIntersector(mesh), rgba=rgba)


def view_cell(obj, camera, output, name, title):
    if obj is None:
        return '<td>No surface at this threshold</td>'
    rgba = render_mesh(obj, *camera, 352)[::-1]
    rgb = rgba[..., :3] * rgba[..., 3:] + BACKGROUND * (1 - rgba[..., 3:])
    Image.fromarray(np.rint(rgb * 255).clip(0, 255).astype('uint8')).save(output / name)
    return f'<td><a href="{name}"><img src="{name}" alt="{escape(title)}"></a></td>'


def comparison(output, i, spec, original, field, code, predicted, image, actual, decoded):
    title = escape(spec['name'])
    key = f'held-{i + 1:03}'
    models = [original, decoded_mesh(field, code), decoded_mesh(field, predicted)]
    labels = ['Original mesh', 'Decoded mesh latent', 'Decoded image latent']
    headings = ''.join(f'<th scope="col">{label}</th>' for label in labels)
    parts = [f'<section><h2>{title} · Held-out object {i + 1}</h2>',
             f'<table class="views"><thead><tr><th scope="col">View</th>{headings}</tr></thead><tbody>']
    for angle, (label, camera) in enumerate(VIEWS):
        parts.append(f'<tr><th scope="row">{label}</th>')
        for j, obj in enumerate(models):
            parts.append(view_cell(obj, camera, output, f'{key}-{angle}-{j}.png',
                                   f"{spec['name']}, {label}, {labels[j]}"))
        parts.append('</tr>')
    parts.append('</tbody></table><details><summary>Image encoder input and center slices</summary>')
    Image.fromarray(image.permute(1, 2, 0).cpu().numpy()).save(output / f'{key}-input.png')
    parts.append(f'<p>Exact 128 × 128 RGB input</p><img width="128" src="{key}-input.png" alt="Image encoder input">')
    parts.append('<p>Center plane at z = 0. White means zero distance. Black means 0.3 or farther.</p>')
    parts.append(f'<table class="views"><tr><th scope="col">Field</th>{headings}</tr>')
    for channel, label in enumerate(['Distance', 'Nearest RGB']):
        parts.append(f'<tr><th scope="row">{label}</th>')
        for j, value in enumerate([actual, *decoded.cpu().numpy()]):
            grid = value.reshape(240, 240, 5)
            pixels = grid[..., 1:4] if channel else (1 - grid[..., 0] / .3).clip(0, 1)
            name = f'{key}-slice-{channel}-{j}.png'
            Image.fromarray((pixels * 255).astype('uint8')).save(output / name)
            parts.append(f'<td><img src="{name}" alt="{labels[j]} {label}"></td>')
        parts.append('</tr>')
    parts.append('</table></details></section>')
    return '\n'.join(parts)
