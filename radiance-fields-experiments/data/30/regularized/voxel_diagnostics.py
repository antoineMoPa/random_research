"""Compare voxel interpolation policies using Experiment 30's held-out cameras."""
import json

import matplotlib.pyplot as plt
import torch
from torch.nn import functional as F

from tune import ARTIFACTS, SUPPORT
from radiance_cycle.core import BACKGROUND, Config, Cycle, ray_samples, render_field
from radiance_cycle.experiment import residual_scores
from radiance_cycle.reporting import write_json


def opacity_weighted_render(field, yaw, pitch, side):
    """Weight interpolated RGB by voxel opacity before integrating the ray."""
    batch, n = field.shape[:2]
    steps = 64
    xyz, distance = ray_samples(yaw, pitch, side, steps, field.device)
    grid = xyz[..., [2, 1, 0]].reshape(1, side, side, steps, 3).expand(batch, -1, -1, -1, -1)
    opacity = field[..., 3:]
    packed = torch.cat((field[..., :3] * opacity, opacity), dim=-1)
    samples = F.grid_sample(packed.permute(0, 4, 1, 2, 3), grid,
                            align_corners=True, padding_mode='zeros').permute(0, 2, 3, 4, 1)
    opacity = samples[..., 3]
    color = samples[..., :3] / opacity[..., None].clamp_min(1e-8)
    sigma = -torch.log1p(-opacity.clamp(0, 1 - 1e-6)) / (2 / (n - 1))
    alpha = -torch.expm1(-sigma * distance.reshape(1, side, side, 1))
    transmittance = torch.cumprod(
        torch.cat((torch.ones_like(alpha[..., :1]), 1 - alpha + 1e-10), dim=-1), dim=-1)
    weights = transmittance[..., :-1] * alpha
    return (weights[..., None] * color).sum(-2) + transmittance[..., -1, None] * field.new_tensor(BACKGROUND)


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    base = SUPPORT / '30'
    record = json.loads((base / 'provenance.json').read_text())
    config = Config(**record['config'])
    data = torch.load(base / 'runs/width164/dataset.pt', weights_only=True)
    checkpoint = torch.load(base / record['checkpoint'], map_location='cpu', weights_only=True)
    model = Cycle(config).eval()
    model.load_state_dict(checkpoint['state'])
    learned = model(data['text'])['multiview_to_field']
    target = data['field']
    occupied = target[..., 3] > 0
    seam_scores = {}
    for axis, name in enumerate(('x', 'y', 'z'), start=1):
        length = target.shape[axis]
        pairs = occupied.narrow(axis, 1, length - 1) & occupied.narrow(axis, 0, length - 1)
        jump = (learned[..., :3] - target[..., :3]).diff(dim=axis).square().mean(dim=-1)
        coord = torch.arange(1, length).reshape([length - 1 if i == axis else 1 for i in range(4)])
        seam_scores[name] = [float(jump[pairs & (coord % 4 == i)].mean().sqrt()) for i in range(4)]

    cameras = ((31, 17), (211, -23), (77, 52))
    background = target.new_tensor(BACKGROUND)
    results = {}
    for label, fields, renderer in (
        ('learned_64', learned, render_field),
        ('learned_256', learned, lambda f, y, p, side: render_field(f, y, p, side, steps=256)),
        ('teacher_64', target, render_field),
        ('teacher_weighted', target, opacity_weighted_render),
        ('learned_weighted', learned, opacity_weighted_render),
    ):
        rows = {}
        for i, spec in enumerate(data['specs']):
            mesh = data['heldout'][i]
            rendered = torch.stack([renderer(fields[i:i + 1], yaw, pitch, config.image_side)[0]
                                    for yaw, pitch in cameras])
            mask = (mesh - background).abs().amax(dim=-1) > 1e-5
            rows[spec['name']] = residual_scores(rendered, mesh, mask)
        summary = {metric: sum(row[metric] for row in rows.values()) / len(rows)
                   for metric in ('rmse', 'difference_rms')}
        results[label] = dict(mean_foreground=summary, objects=rows)
        print(label, summary, flush=True)
    write_json(ARTIFACTS / 'voxel-diagnostics.json',
               dict(experiment=30, checkpoint_sha256=record['checkpoint_sha256'],
                    cameras=cameras, seam_residual_jump_rms_by_modulo_four=seam_scores, renders=results))
    examples = ('Bench', 'Pedal trash bin', 'City bus')
    names = [spec['name'] for spec in data['specs']]
    fig, axes = plt.subplots(len(examples), 3, figsize=(8, 7), layout='constrained')
    for row, name in enumerate(examples):
        i = names.index(name)
        field = learned[i:i + 1]
        yaw, pitch = cameras[0]
        images = (data['heldout'][i, 0],
                  render_field(field, yaw, pitch, config.image_side)[0],
                  opacity_weighted_render(field, yaw, pitch, config.image_side)[0])
        for axis, title, image in zip(axes[row], ('Mesh reference', 'Current', 'Opacity weighted'), images):
            axis.imshow(image.clamp(0, 1), origin='lower', interpolation='nearest')
            axis.set_title(f'{name}\n{title}', fontsize=10)
            axis.set_axis_off()
    fig.savefig(ARTIFACTS / 'voxel-comparison.webp', dpi=120, pil_kwargs={'lossless': True})
    plt.close(fig)


if __name__ == '__main__':
    main()
