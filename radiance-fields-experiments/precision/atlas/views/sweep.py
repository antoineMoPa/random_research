"""Measure yaw sensitivity without changing elevation or supplying a camera to the model."""

import base64
import io
import json
import time
from pathlib import Path
from PIL import Image
import numpy as np
import torch
from compact_geometry import write_html
from ..report import publish
from . import ROOT
from .panel import cases, INBOX, source, load_object, render_mesh, angles, BG
from .check import baseline, renders, compare, Generate
from .pipeline import Pipeline


def thumbnail(im):
    pixels = (im[..., :3].clamp(0, 1).flip(0) * 255).round().byte().cpu().numpy()
    stream = io.BytesIO()
    Image.fromarray(pixels).resize((176, 176), Image.Resampling.LANCZOS).save(
        stream, format="JPEG", quality=89
    )
    return base64.b64encode(stream.getvalue()).decode("ascii")


@torch.inference_mode()
def run():
    torch.cuda.set_per_process_memory_fraction(0.41)
    Image.MAX_IMAGE_PIXELS = 16777216
    local = baseline()
    pipe = Pipeline("cuda")
    direct = Generate("latent")
    rows = []
    start = time.monotonic()
    for i, (meta, images, cams, truth) in enumerate(cases(True)):
        path = INBOX / Path(meta["path"]).name
        if not path.exists():
            source.fetch(dict(meta, path=str(path)), 2 * source.MIB)
        assert source.digest(path) == meta["source_sha256"]
        obj = load_object(dict(path=path, upright=None))
        rgb = images[:1, ..., :3]
        _, (base, atlas, stage), poses, _ = local.reconstruct(rgb)
        camera = poses[0]
        raw = local.head(atlas, rgb, poses)
        new, _ = pipe.predict(local, atlas, raw, rgb, camera)
        row = dict(id=meta["id"], scores={})
        if i in (1, 3):
            row.update(source=thumbnail(rgb[0]), pictures={})
        yaw, pitch = cams[0]
        for sign in (1, -1):
            for start_angle in range(15, 180, 45):
                offsets = [sign * a for a in range(start_angle, start_angle + 45, 15) if sign * a != -180]
                targets = angles(camera, [(a, camera[1]) for a in offsets])
                ref = np.stack([render_mesh(obj, (yaw + a) % 360, pitch, 256) for a in offsets])
                ref = torch.as_tensor(ref, device="cuda").float()
                ref[..., :3] = torch.lerp(ref.new_tensor(BG), ref[..., :3], ref[..., 3:])
                ref = (ref.clamp(0, 1) * 255).round() / 255
                pred = pipe.scene(
                    rgb.movedim(-1, 1), rgb.new_tensor([camera]), rgb.new_tensor([targets]), pipe.depth
                )[1].movedim(1, -1)
                values = {
                    "Stage 19": renders(stage, targets),
                    "Atlas-64": renders(atlas, targets),
                    "Atlas-128": renders(base, targets),
                    "Direct codes": direct(rgb, camera, targets)[1],
                    "Generated": pred,
                    "New 3D": renders(new, targets),
                }
                for j, angle in enumerate(offsets):
                    if not torch.isfinite(ref[j]).all() or ref[j, ..., 3].sum() < 20:
                        raise ValueError("Invalid target")
                    row["scores"][angle] = {
                        label: compare(v[j : j + 1], ref[j : j + 1]) for label, v in values.items()
                    }
                    if "pictures" in row and angle > 0:
                        row["pictures"][angle] = [
                            thumbnail(x[j]) for x in [ref, values["Atlas-128"], pred, values["New 3D"]]
                        ]
        rows.append(row)
        print(i + 1, round(time.monotonic() - start, 2), flush=True)
    write_html(ROOT / "sweep.json", json.dumps(rows, allow_nan=False))
    publish("Rotation study complete on 48 objects. All comparisons use the same locked models.")


if __name__ == "__main__":
    run()
