"""Test compact per-channel quantized candidate-view latents and their voxel effect."""

import argparse
from io import BytesIO
from statistics import mean

import numpy as np
import torch
from PIL import Image

from novel_view import OUT, CACHE, load_parent, pipeline, update, append, write_json
from novel_view_fusion import (
    CAMERA_SET,
    Fusion,
    generate,
    load_generator,
    evaluation_examples,
    view_score,
)
from rolling_orbit import source_image, fresh_examples
from opacity_calibration import held_out_examples
from latent_noise_probe import geometry


def encode_latent(latent, bits):
    """Symmetric per-channel quantization. Scale costs only two bytes/channel."""
    maximum = 2 ** (bits - 1) - 1
    scale = (latent.abs().amax((-1, -2), keepdim=True) / maximum).clamp_min(1e-6).half()
    quantized = (latent / scale.float()).round().clamp(-maximum, maximum).to(torch.int8)
    if bits == 4:
        values = (quantized.flatten(-2) + 8).to(torch.uint8)
        quantized = values[..., ::2] | (values[..., 1::2] << 4)
    return quantized, scale


def decode_latent(quantized, scale, bits):
    if bits == 4:
        values = (
            torch.stack((quantized & 15, quantized >> 4), -1).flatten(-2).to(torch.int8)
            - 8
        )
        quantized = values.unflatten(-1, (8, 8))
    return quantized.float() * scale.float()


def compressed_size(quantized, scale):
    buffer = BytesIO()
    np.savez_compressed(
        buffer, latent=quantized.cpu().numpy(), scale=scale.cpu().numpy()
    )
    return buffer.tell()


def comparison_image(original, decoded, fields, path, cameras):
    camera_index = 1
    names = ('fp32', 'fp16', 'int8', 'int4')
    images = [decoded[name][camera_index, ..., :3] for name in names]
    error = [(image - original[camera_index, ..., :3]).abs().mul(16).clamp(0, 1) for image in images]
    renders = [pipeline.render_field(fields[name], *cameras[camera_index], side=64)[0] for name in names]
    panel = torch.cat([torch.cat([image.flip(0) for image in row], dim=1) for row in (images, error, renders)], dim=0)
    Image.fromarray(pipeline.quantize(panel).cpu().numpy()).save(path, lossless=True)


@torch.inference_mode()
def main(mode, label=None):
    generator = load_generator()
    parent, record = load_parent()
    spatial = mode.startswith("spatial-")
    if spatial:
        from novel_view_spatial import SpatialFusion

        path = OUT / f"{mode}.pt"
    else:
        adapter = Fusion(mode.removesuffix("-direct")).cuda().eval()
        path = OUT / f"fusion-{mode}.pt"
    saved = torch.load(path, weights_only=True, map_location="cpu")
    cameras = tuple(tuple(camera) for camera in saved.get("cameras", CAMERA_SET))
    if spatial:
        adapter = SpatialFusion(mode.removeprefix("spatial-"), cameras).cuda().eval()
    assert saved["generator"] == pipeline.training.digest(OUT / "generator.pt")
    adapter.load_state_dict(saved["state"])
    result = dict(
        mode=mode,
        parent=record["checkpoint_sha256"],
        generator=saved["generator"],
        cameras=cameras,
        cohorts={},
    )
    for cohort, factory in (("held_out", held_out_examples), ("fresh", fresh_examples)):
        rows = []
        for group, name, target, rgb in evaluation_examples(cohort, factory):
            target = target[None].cuda()
            source = source_image(target, rgb, "cuda")
            base = parent.image_code(source)
            field = parent.decode_image(base, source)
            latent = generate(generator, source, cameras)
            original = generator.render(latent.flatten(0, 1))
            variants = {"fp16": latent.half().float()}
            sizes = {"fp16": latent.numel() * 2}
            compressed = {}
            for bits in (8, 4):
                quantized, scale = encode_latent(latent, bits)
                variants[f"int{bits}"] = decode_latent(quantized, scale, bits)
                sizes[f"int{bits}"] = (
                    quantized.numel() * quantized.element_size()
                    + scale.numel() * scale.element_size()
                )
                compressed[f"int{bits}"] = compressed_size(quantized, scale)
            predicted = {}
            visual = not rows
            decoded = {'fp32': original}
            fields = {}
            if visual:
                fields['fp32'] = adapter(field, latent) if spatial else parent.decode_image(adapter(base, latent), source)
            for key, value in variants.items():
                rendered = generator.render(value.flatten(0, 1))
                output = (
                    adapter(field, value)
                    if spatial
                    else parent.decode_image(adapter(base, value), source)
                )
                predicted[key] = dict(
                    **geometry(output, target),
                    view_mae=float((rendered - original).abs().mean()),
                    view_iou=view_score(rendered, original)["silhouette_iou"],
                )
                if visual:
                    decoded[key] = rendered
                    fields[key] = output
            if visual:
                stem = f'{label}-{mode}' if label else mode
                comparison_image(original, decoded, fields, OUT / f'{stem}-quantization-{cohort}.webp', cameras)
            rows.append(
                dict(name=name, scores=predicted, bytes=sizes, compressed=compressed)
            )
            print(
                cohort,
                name,
                {k: round(v["iou"], 3) for k, v in predicted.items()},
                flush=True,
            )
        summary = {
            key: {
                metric: mean(row["scores"][key][metric] for row in rows)
                for metric in rows[0]["scores"][key]
            }
            for key in rows[0]["scores"]
        }
        result["cohorts"][cohort] = dict(
            summary=summary,
            rows=rows,
            mean_bytes_per_view={
                key: mean(row["bytes"][key] for row in rows) / len(cameras)
                for key in rows[0]["bytes"]
            },
            compressed_bytes_per_view={
                key: mean(row["compressed"][key] for row in rows) / len(cameras)
                for key in rows[0]["compressed"]
            },
        )
    score_file = (
        f"{label}-{mode}-quantization-scores.json"
        if label
        else f"{mode}-quantization-scores.json"
    )
    write_json(OUT / score_file, result)
    if label:
        write_json(OUT / f"{mode}-quantization-scores.json", result)
    held = result["cohorts"]["held_out"]
    metrics = held["summary"]
    body = f"{len(cameras)}-view {mode} fusion. FP16 {held['mean_bytes_per_view']['fp16']:.0f} bytes/view, INT8 {held['mean_bytes_per_view']['int8']:.0f}, packed INT4 {held['mean_bytes_per_view']['int4']:.0f}. Held-out voxel IoU {metrics['fp16']['iou']:.2%}, {metrics['int8']['iou']:.2%}, {metrics['int4']['iou']:.2%}, respectively. <a href='../../radiance-fields-experiments/data/experiment/novel-view/{score_file}'>Quantization scores</a>."
    update("Quantized latent storage", body)
    append(
        dict(
            event="diagnostic",
            description=f"Novel-view {mode} FP16/INT8/INT4 latent quantization",
            checkpoint_sha256=record["checkpoint_sha256"],
            status=body.split("<a")[0],
            evidence=result,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode",
        choices=(
            "mean",
            "concat",
            "attention",
            "mean-direct",
            "concat-direct",
            "attention-direct",
            "spatial-latent",
            "spatial-latent-attention",
        ),
    )
    p.add_argument("--label")
    a = p.parse_args()
    torch.set_num_threads(2)
    main(a.mode, a.label)
