"""Score color separately on shared and occluded surfaces using mesh rays after inference."""

import json
import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from compact_geometry import write_html
from radiance_cycle.mesh import camera_basis, load_object
from ..mesh_bank import INBOX, source
from ..report import publish
from . import ROOT
from .panel import cases, angles
from .check import baseline, renders, Generate
from .pipeline import Pipeline


def occlusion(rays, source_camera, target_camera):
    # Cast the actual target ray and then a source-aligned ray through that hit.
    # Ignore mesh transparency for this geometric partition.
    axis = ((np.arange(256) + 0.5) / 128 - 1) * 1.08
    u, v = np.meshgrid(axis, axis)
    right, up, direction = camera_basis(*target_camera).T
    origins = u.reshape(-1, 1) * right + v.reshape(-1, 1) * up - 3 * direction
    _, pixels, hits = rays.intersects_id(
        origins, np.tile(direction, (len(origins), 1)), multiple_hits=False, return_locations=True
    )
    src = camera_basis(*source_camera)[:, 2]
    _, which, points = rays.intersects_id(
        hits - 3 * src, np.tile(src, (len(hits), 1)), multiple_hits=False, return_locations=True
    )
    dz = (hits[which] - points) @ src
    kind = np.zeros(256**2, np.uint8)
    inside = np.abs(hits[which] @ camera_basis(*source_camera)[:, :2]).max(1) < 1.08
    kind[pixels[which[(np.abs(dz) < 0.001) & inside]]] = 1
    kind[pixels[which[dz > 0.01]]] = 2
    return kind.reshape(256, 256)


@torch.inference_mode()
def run():
    Image.MAX_IMAGE_PIXELS = 16777216
    torch.cuda.set_per_process_memory_fraction(0.41)
    local = baseline()
    branch = Pipeline("cuda")
    direct = Generate("latent")
    rows = []
    start = time.monotonic()
    for i, (meta, images, cams, _) in enumerate(cases(True)):
        rgb = images[:1, ..., :3]
        _, (orig, atlas, stage), poses, _ = local.reconstruct(rgb)
        camera = poses[0]
        targets = angles(camera)
        field, pred = branch.predict(local, atlas, local.head(atlas, rgb, poses), rgb, camera)
        values = {
            "Stage 19": renders(stage, targets),
            "Atlas-64": renders(atlas, targets),
            "Atlas-128": renders(orig, targets),
            "Direct latents": direct(rgb, camera, targets)[1],
            "Three predicted views": pred,
            "New 3D": renders(field, targets),
        }
        path = INBOX / Path(meta["path"]).name
        if not path.exists():
            source.fetch(dict(meta, path=str(path)), 2 * source.MIB)
        assert source.digest(path) == meta["source_sha256"]
        obj = load_object(dict(path=path, upright=None))
        masks = torch.as_tensor(
            np.stack([occlusion(obj["rays"], cams[0], c) for c in cams[1:4]]), device="cuda"
        )
        truth = images[1:4]
        row = dict(id=meta["id"])
        for k, name in ((1, "Visible"), (2, "Hidden")):
            valid = (masks == k) & (truth[..., 3] > 0.95)
            scores = {"pixels": int(valid.sum())}
            if scores["pixels"]:
                for key, out in values.items():
                    scores[key] = float((out[..., :3] - truth[..., :3]).abs().mean(-1)[valid].mean())
            row[name] = scores
        rows.append(row)
        print(
            i + 1,
            round(time.monotonic() - start, 2),
            row["Visible"]["pixels"],
            row["Hidden"]["pixels"],
            flush=True,
        )
    write_html(ROOT / "visibility.json", json.dumps(rows, allow_nan=False))
    publish("Visibility audit complete. Source-visible and hidden surfaces scored separately.")


if __name__ == "__main__":
    run()
