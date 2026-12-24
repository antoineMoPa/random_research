"""Verify the real browser worker with the selected auxiliary and parent weights."""

import argparse
import gc
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from check_latent_viewer import WORKER
from novel_view import OUT, BASELINE, ViewGenerator, build_model, pipeline, write_json
from novel_view_export import PUBLISHED, export
from novel_view_fusion import Fusion, CAMERA_SET
from novel_view_spatial import SpatialFusion
from novel_view_infer import NovelViewPipeline


@torch.inference_mode()
def verify(mode, folder=OUT):
    torch.set_num_threads(2)
    folder = Path(folder)
    record = json.loads((BASELINE / "provenance.json").read_text())
    manifest = json.loads((PUBLISHED / "local-weights.json").read_text())
    assert manifest["checkpoint_sha256"] == record["checkpoint_sha256"]
    binary = PUBLISHED / f'{manifest["checkpoint_sha256"]}.bin'
    assert binary.stat().st_size == manifest["weight_bytes"]
    parent = build_model(
        record["latent_dim"], variant=record["architecture"]["variant"]
    )
    state = {}
    for name, item in manifest["tensors"].items():
        dtype = "<f2" if item.get("dtype") == "float16" else "<f4"
        values = np.memmap(
            binary,
            mode="r",
            dtype=dtype,
            offset=item["offset"],
            shape=tuple(item["shape"]),
        )
        state[name] = torch.from_numpy(np.array(values, dtype=np.float32))
    parent.load_state_dict(state, assign=True)
    parent.eval()
    with TemporaryDirectory(prefix="novel-view-worker-") as directory:
        scratch = Path(directory)
        auxiliary, aux_binary = export(mode, folder, scratch)
        manifest["novel_view"] = auxiliary
        write_json(scratch / "manifest.json", manifest)
        saved = torch.load(
            folder / "generator.pt", weights_only=True, map_location="cpu"
        )
        generator = ViewGenerator(
            saved.get("pose_film", False),
            saved.get("geometric", False),
            saved.get("composite", False),
            saved.get("source_pose", False),
            saved.get("pixel_lift", False),
        )
        generator.load_state_dict(saved["state"])
        generator.eval()
        raw_mode = mode.removesuffix("-calibrated")
        spatial = raw_mode.startswith("spatial-")
        name = raw_mode.removeprefix("spatial-").removesuffix("-direct")
        saved_adapter = torch.load(
            folder / (f"{raw_mode}.pt" if spatial else f"fusion-{raw_mode}.pt"),
            weights_only=True,
            map_location="cpu",
        )
        adapter = SpatialFusion(name, saved_adapter.get("cameras", CAMERA_SET)) if spatial else Fusion(name)
        adapter.load_state_dict(saved_adapter["state"])
        adapter.eval()
        model = NovelViewPipeline(
            parent, generator, adapter, raw_mode, auxiliary["strength"]
        ).eval()
        image = (
            torch.from_numpy(
                np.array(Image.open(BASELINE / "input-0.webp").convert("RGB"))[
                    ::-1
                ].copy()
            )[None].float()
            / 255
        )
        base = parent.image_code(image)
        if spatial:
            code = base
        else:
            candidates = (
                None
                if name == "control"
                else (
                    pipeline.quantize(model.candidate_images(image)).float() / 255
                    if name == "rgb"
                    else model.candidate_latents(image)
                )
            )
            code = base.lerp(adapter(base, candidates), auxiliary["strength"])
        field = model.image_field(image)
        reencoded = parent.encode(field)
        roundtrip = parent.decode(reencoded)
        image.numpy().tofile(scratch / "source")
        # The auxiliary is staged in scratch and never added to the local model
        # manifest until both canonical quality and this parity test pass.
        worker = WORKER.replace(
            "globalThis.fetch = async url => new Response(fs.readFileSync(fileURLToPath(url)));",
            f'globalThis.fetch = async url => new Response(fs.readFileSync(url.pathname.endsWith("{aux_binary.name}") ? dir + "{aux_binary.name}" : fileURLToPath(url)));',
        )
        del parent, state, model, generator, adapter, saved, saved_adapter
        gc.collect()
        subprocess.run(
            [
                "node",
                "--input-type=module",
                "-e",
                worker,
                directory,
                str(scratch / "manifest.json"),
            ],
            cwd=PUBLISHED.parent,
            check=True,
        )
        results = {}
        for route, label, expected in (
            ("image", "code", code),
            ("image", "field", field),
            ("roundtrip", "code", reencoded),
            ("roundtrip", "field", roundtrip),
        ):
            actual = np.fromfile(scratch / f"{route}-{label}", dtype=np.float32)
            diff = np.abs(expected.numpy().ravel() - actual)
            results[f"{route}_{label}"] = dict(
                mae=float(diff.mean()), max=float(diff.max())
            )
            assert diff.mean() < 0.0001 and diff.max() < 0.005, (route, label, results)
    result = dict(
        mode=mode,
        parent=record["checkpoint_sha256"],
        generator=auxiliary["generator_sha256"],
        adapter=auxiliary["adapter_sha256"],
        auxiliary=auxiliary["checkpoint_sha256"],
        results=results,
        passed=True,
    )
    write_json(folder / "viewer-verification.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True)
    p.add_argument("--folder", type=Path, default=OUT)
    a = p.parse_args()
    verify(a.mode, a.folder)
