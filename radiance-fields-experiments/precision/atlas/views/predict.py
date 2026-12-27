"""Export three 256px views or three direct latent codes from an upright photo.

Run python -m precision.atlas.views.predict photo.jpg output-folder [--latent-only]
from radiance-fields-experiments with the locally trained checkpoints installed.
"""

import argparse
from pathlib import Path
import torch
import numpy as np
from PIL import Image, ImageOps
from novel_view_internet_report import prepare_photo
from ..pose import Ensemble, load_pose
from ..framing import plain_background
from ..inclination import camera_prior
from ..depth import load_depth
from .. import WORK
from .generator import Generator
from .volume import Scene
from .panel import angles, VIEWS
from .common import BG, load


def source_image(path):
    with Image.open(path) as file:
        photo = ImageOps.exif_transpose(file).convert("RGBA")
        bg = Image.new("RGBA", photo.size, (17, 19, 26, 255))
        image = prepare_photo(Image.alpha_composite(bg, photo).convert("RGB"), 256)
    rgb = torch.from_numpy(np.array(image)[::-1].copy())[None].float() / 255
    bg = rgb.new_tensor(BG)
    return plain_background(torch.where(((rgb - bg).abs() < 0.5 / 255).all(-1, keepdim=True), bg, rgb))


@torch.inference_mode()
def predict(photo, folder, latent_only=False):
    torch.cuda.set_per_process_memory_fraction(0.39)
    rgb = source_image(photo).cuda()
    pose = Ensemble(load_pose(path=WORK / "matching.pt"), load_pose(path=WORK / "adapt.pt"))
    camera = camera_prior(pose, rgb)[0]
    inputs = (rgb.movedim(-1, 1), rgb.new_tensor([camera]), rgb.new_tensor([angles(camera)]), load_depth())
    folder.mkdir(exist_ok=True, parents=True)
    if latent_only:
        z = load(Generator(True), "latent", expected=18000)(*inputs)[0]
        np.savez_compressed(folder / "codes.npz", codes=z.cpu().numpy(), source=camera, offsets=VIEWS)
    else:
        views = load(Scene(), "surfaceplus", expected=18000)(*inputs)[1]
        for image, name in zip(views, ("plus65", "minus65", "rear"), strict=True):
            pixels = (image[:3].movedim(0, -1).flip(0) * 255).round().byte().cpu().numpy()
            Image.fromarray(pixels).save(folder / (name + ".png"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("photo", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--latent-only", action="store_true")
    args = p.parse_args()
    predict(args.photo, args.folder, args.latent_only)
