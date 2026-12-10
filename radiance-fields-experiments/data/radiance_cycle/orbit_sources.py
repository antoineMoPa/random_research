"""Train on viewer-style renders from a frozen text-to-field model."""
import torch
from torch.nn.functional import avg_pool2d

from .core import BACKGROUND, FACES, ISO, render_field
from .deformation import on_background, teacher_rgba
from .image_pose import camera_transform, rotate_fields
from .multiview_corruption import pack_views


RECIPE = dict(version=1, seed=67026, every_unframed_steps=5, render_supersampling=2,
              camera_offsets=[[0, 0], [24, -12], [-24, 10]],
              evaluation_offsets=[[0, 0], [36, -18], [-38, -8]],
              prompt_groups=['original_description', 'short_name_with_article', 'short_alias_with_article'],
              additional_degradation=True)


@torch.no_grad()
def orbit_bank(model, embeddings, offsets, *, supersampling, start='text_to_image'):
    """Return premultiplied color and opacity for [camera, prompt group, entry]."""
    side = model.config.image_side
    device = next(model.parameters()).device
    bank = embeddings.new_empty(len(offsets), len(embeddings), embeddings.shape[1], side, side, 4, device='cpu')
    for group, prompts in enumerate(embeddings):
        for begin in range(0, len(prompts), 4):
            value = prompts[begin:begin + 4].to(device)
            fields = model.infer_field(value) if start == 'image_to_multiview' else model.run(value, start=start, end=model.field_key)
            for camera, (yaw, pitch) in enumerate(offsets):
                rgb, opacity = render_field(fields, ISO[0] + yaw, ISO[1] + pitch,
                                            side=side * supersampling, return_alpha=True)
                alpha = opacity[..., None]
                rgba = torch.cat(((rgb - (1 - alpha) * rgb.new_tensor(BACKGROUND)).clamp_min(0), alpha), dim=-1)
                if supersampling > 1:
                    rgba = avg_pool2d(rgba.permute(0, 3, 1, 2), supersampling).permute(0, 2, 3, 1)
                bank[camera, group, begin:begin + len(fields)] = rgba.cpu()
    return bank


@torch.no_grad()
def training_orbit(data, step, camera):
    bank = data['orbit_source_bank'][camera]
    generator = torch.Generator(device=bank.device).manual_seed(data['orbit_sources']['seed'] + step)
    group = torch.randint(len(bank), (bank.shape[1],), generator=generator, device=bank.device)
    rgba = bank[group, torch.arange(len(group), device=bank.device)]
    source = (on_background(rgba).clamp(0, 1) * 255).round() / 255
    if camera == 0:
        return source, rgba[..., 3:], None
    target = data['field']
    fields = torch.empty_like(target)
    transform = data['orbit_source_transforms'][camera]
    side = rgba.shape[1]
    atlases, iso = [], []
    for start in range(0, len(fields), 8):
        block = slice(start, start + 8)
        rotated = rotate_fields(target[block], transform.expand(len(target[block]), -1, -1))
        fields[block] = rotated
        views = [on_background(teacher_rgba(rotated, angles, side)) for _, *angles in FACES]
        atlases.append(pack_views(torch.stack(views, dim=1)))
        iso.append(on_background(teacher_rgba(rotated, ISO, side)))
    return source, rgba[..., 3:], (torch.cat(atlases), fields, torch.cat(iso))


def orbit_transforms(offsets):
    return torch.tensor([camera_transform((yaw, pitch, 0)).tolist() for yaw, pitch in offsets], dtype=torch.float32)


def orbit_batch(step, framing_every, recipe):
    """Return the orbit batch index, if selected, and the running mesh batch count."""
    if recipe is not None and 'training_percent' in recipe:
        percent = recipe['training_percent']
        count = (step * percent) // 100
        return (count if count > ((step - 1) * percent) // 100 else None), step - count
    unframed = step - (step // framing_every if framing_every else 0)
    if recipe is not None and (not framing_every or step % framing_every):
        count, remainder = divmod(unframed, recipe['every_unframed_steps'])
        if not remainder:
            return count, step
    return None, step
