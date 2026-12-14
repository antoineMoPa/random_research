"""Trace a training mesh through each stage of the saved 000010 pipeline."""
import argparse
import json
from pathlib import Path

from PIL import Image
import torch

from blocks import ROOT, get_training_mesh_by_index, mesh2image, mesh2voxel, voxel2image
from image_to_latent import load_pipeline

DATA = ROOT / 'data/3d-latents'
VOXEL_EXPERIMENT = DATA / '000009'
IMAGE_EXPERIMENT = DATA / '000010'
NOVEL_CAMERA = (31, 17)


def save_preview(path, rgb):
    pixels = rgb.detach().cpu().permute(1, 2, 0).clamp(0, 1)
    Image.fromarray((pixels * 255).round().byte().numpy()).save(path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=int, default=0, help='Position in the saved training split')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path, default=DATA / '000010-preview')
    args = parser.parse_args()
    torch.set_num_threads(4)

    recipe = json.loads((VOXEL_EXPERIMENT / 'recipe.json').read_text())
    mesh = get_training_mesh_by_index(args.index, training_hashes=recipe['train_mesh_hashes'])
    target = mesh2voxel(mesh, side=64, filled=True)[None].to(args.device)
    input_rgb = mesh2image(mesh, side=256)[None].to(args.device)
    model = load_pipeline(IMAGE_EXPERIMENT / 'checkpoint.pt',
                          VOXEL_EXPERIMENT / 'checkpoint.pt', args.device)

    voxel_code = model.voxel_model.encode(target)
    image_code = model.encoder(input_rgb)
    reconstructed = model.voxel_model.decode(voxel_code)
    predicted = model.voxel_model.decode(image_code)

    args.output.mkdir(parents=True, exist_ok=True)
    save_preview(args.output / 'input.png', input_rgb[0])
    save_preview(args.output / 'target.png', voxel2image(target, camera=NOVEL_CAMERA)[0])
    save_preview(args.output / 'voxel-reconstruction.png', voxel2image(reconstructed, camera=NOVEL_CAMERA)[0])
    save_preview(args.output / 'image-prediction.png', voxel2image(predicted, camera=NOVEL_CAMERA)[0])
    print('Voxel architecture', recipe['architecture'])
    print('RGB', tuple(input_rgb.shape), '→ latent', tuple(image_code.shape), '→ RGBA', tuple(predicted.shape))
    print(args.output)


if __name__ == '__main__':
    main()
