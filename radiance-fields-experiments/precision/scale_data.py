"""Generate disposable high-resolution supervision directly from the local GLBs."""

import argparse
from pathlib import Path
import time
import numpy as np
from precision.report import publish
from radiance_cycle.core import BACKGROUND, ISO
from radiance_cycle.data import surface_field
from radiance_cycle.mesh import load_object, render_mesh
from radiance_cycle.pose_evaluation import UNSEEN

SOURCE = Path(__file__).resolve().parents[2] / "pages/3d_games_and_rendering_research/neural-lod/jobines"
CAMERAS = (ISO, (0, 0), (90, 0))
NOVEL = ((315, 16), (20, 72))
NAMES = sorted(p.stem for p in SOURCE.glob("*.glb"))
TRAIN = [n for n in NAMES if n not in UNSEEN]


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=True)
    publish("Scaling up · Rendering native 256px inputs and sampling 128³ mesh targets.")
    started = time.monotonic()
    for i, name in enumerate(NAMES):
        path = folder / f"{name}.npz"
        if path.exists():
            continue
        obj = load_object(dict(name=name, path=SOURCE / f"{name}.glb", upright=None))
        data = {}
        for side in (64, 128):
            volume = (
                surface_field(obj, side, 300000 * (side // 64) ** 2, 73500 + i).numpy().reshape(-1, 4)
            )
            idx = np.flatnonzero(volume[:, 3] > 0)
            data[f"i{side}"] = idx.astype(np.int32)
            data[f"v{side}"] = volume[idx].astype(np.float16)
        views = []
        for cam in CAMERAS + (NOVEL if name in UNSEEN else ()):
            im = render_mesh(obj, *cam, 256)
            im[..., :3] = im[..., :3] * im[..., 3:] + (1 - im[..., 3:]) * np.array(BACKGROUND)
            views.append(im.astype(np.float16))
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, views=views, **data)
        tmp.replace(path)
        print(i + 1, name, round(time.monotonic() - started, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    prepare(parser.parse_args().folder)
