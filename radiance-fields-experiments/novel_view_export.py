"""Export the compact auxiliary novel-view model without duplicating parent weights."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
import tempfile

import torch

from novel_view import OUT, BASELINE, pipeline, write_json, update, append
from novel_view_fusion import CAMERA_SET

PUBLISHED = OUT.parent.parent.parent / "model-viewer/published"


def export(mode, folder, output, half=False):
    folder = Path(folder)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    generator_path = folder / "generator.pt"
    generator = torch.load(generator_path, weights_only=True, map_location="cpu")
    raw_mode = mode.removesuffix("-calibrated")
    spatial = raw_mode.startswith("spatial-")
    adapter_path = folder / (f"{raw_mode}.pt" if spatial else f"fusion-{raw_mode}.pt")
    adapter = torch.load(adapter_path, weights_only=True, map_location="cpu")
    assert adapter["generator"] == pipeline.training.digest(generator_path)
    strength = 1.0
    if mode.endswith("-calibrated"):
        calibration = json.loads((folder / "fusion-strengths.json").read_text())
        assert calibration["generator"] == adapter["generator"]
        strength = calibration["selected"][raw_mode]
    tensors = {}
    offset = 0
    with tempfile.NamedTemporaryFile(
        dir=output, prefix=".novel-view-", suffix=".pending", delete=False
    ) as file:
        pending = Path(file.name)
        for prefix, state in (
            ("generator", generator["state"]),
            ("adapter", adapter["state"]),
        ):
            for name, tensor in state.items():
                value = (
                    tensor.detach()
                    .contiguous()
                    .numpy()
                    .astype("<f2" if half else "<f4")
                )
                data = value.tobytes()
                spec = dict(offset=offset, shape=list(tensor.shape))
                if half:
                    spec["dtype"] = "float16"
                tensors[f"{prefix}.{name}"] = spec
                file.write(data)
                offset += len(data)
    with pending.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    target = output / f"{digest}.bin"
    pending.replace(target)
    manifest = dict(
        checkpoint_sha256=digest,
        weight_bytes=offset,
        tensors=tensors,
        mode=mode,
        cameras=adapter.get("cameras", CAMERA_SET),
        strength=strength,
        composite=generator.get("composite", False),
        geometric=generator.get("geometric", False),
        source_pose=generator.get("source_pose", False),
        pixel_lift=generator.get("pixel_lift", False),
        generator_sha256=adapter["generator"],
        adapter_sha256=pipeline.training.digest(adapter_path),
    )
    write_json(output / "novel-view-weights.json", manifest)
    return manifest, target


def sync_accepted_report(mode, label):
    folder = BASELINE / "novel-view"
    accepted = json.loads((folder / "provenance.json").read_text())
    assert accepted["mode"] == mode
    names = [
        f"{label}.html",
        f"{label}-scores.json",
        f"{label}-{mode}-gate.json",
        f"{label}-{mode}-orbit.json",
    ]
    for name in names:
        if (OUT / name).is_file():
            shutil.copy2(OUT / name, folder / name)
    prompt = OUT / f"{mode}-prompt-rmse.json"
    if prompt.exists():
        info = json.loads(prompt.read_text())
        if info.get("generator") == accepted["generator"]:
            shutil.copy2(prompt, folder / prompt.name)
    for asset in OUT.glob(f"{label}-*.webp"):
        shutil.copy2(asset, folder / asset.name)
    for standard in (OUT / f"{label}-standard", OUT / "standard"):
        if not (standard / "provenance.json").is_file():
            continue
        info = json.loads((standard / "provenance.json").read_text())
        if (
            info.get("mode") == mode
            and info.get("generator_checkpoint_sha256") == accepted["generator"]
        ):
            shutil.copytree(standard, folder / "standard", dirs_exist_ok=True)
            break
    else:
        raise ValueError("The selected fusion has no matching standard canonical report")
    gate = accepted["gate"]
    old = gate["reference_orbit"]["held_out"]["clean"]
    new = gate["current_orbit"]["held_out"]["clean"]
    reference_title = "Previous accepted fusion" if gate.get("previous_accepted") else "Parent"
    links = [
        (f"{label}.html", "Candidate-view and voxel comparison"),
        (f"{label}-{mode}-gate.json", "Full-orbit acceptance measurements"),
        ("viewer-verification.json", "Browser-worker parity"),
        ("standard/index.html", "Standard canonical report"),
        (f"{mode}-prompt-rmse.json", "Canonical and held-out prompt scores"),
    ]
    items = "".join(
        f'<li><a href="{link}">{title}</a></li>'
        for link, title in links
        if (folder / link).is_file()
    )
    (folder / "index.html").write_text(
        f'<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Accepted novel-view model</title><style>body{{font:16px system-ui;max-width:800px;margin:32px auto;padding:0 20px;background:#f5f7f6}}table{{border-collapse:collapse;background:white;width:100%}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #ddd}}</style><h1>Accepted novel-view fusion</h1><p>Mode {mode}. Auxiliary weights {accepted["weight_bytes"]/1e6:.1f} MB. The accepted parent image and voxel encoder and decoder are retained. {len(accepted.get("cameras", CAMERA_SET))} generated camera-conditioned views are fused into the reconstruction.</p><table><tr><th>Held-out geometry</th><th>{reference_title}</th><th>Fusion</th></tr><tr><th>Voxel IoU</th><td>{old["iou"]:.2%}</td><td>{new["iou"]:.2%}</td></tr><tr><th>Orbit silhouette IoU</th><td>{old["orbit_iou"]:.2%}</td><td>{new["orbit_iou"]:.2%}</td></tr><tr><th>Weakest three views</th><td>{old["worst_views_iou"]:.2%}</td><td>{new["worst_views_iou"]:.2%}</td></tr></table><ul>{items}</ul><p><a href="../../../model-viewer/index.html">Open model viewer</a></p>'
    )


def activate(mode, label, half=False):
    decision = json.loads((OUT / f"{label}-{mode}-gate.json").read_text())
    if not decision["passed"]:
        raise ValueError(
            "The candidate must pass the full-orbit quality gate before viewer activation"
        )
    verification = json.loads((OUT / "viewer-verification.json").read_text())
    if not verification["passed"] or any(
        verification[key] != decision[key]
        for key in ("mode", "parent", "generator", "adapter")
    ):
        raise ValueError(
            "The selected candidate must match the verified browser-worker weights"
        )
    if half:
        raise ValueError(
            "Viewer verification currently covers the FP32 auxiliary export"
        )
    parent = json.loads((BASELINE / "provenance.json").read_text())
    local = PUBLISHED / "local-weights.json"
    manifest = json.loads(local.read_text())
    assert (
        manifest["checkpoint_sha256"]
        == parent["checkpoint_sha256"]
        == decision["parent"]
    )
    binary = PUBLISHED / f'{manifest["checkpoint_sha256"]}.bin'
    assert binary.stat().st_size == manifest["weight_bytes"]
    auxiliary, target = export(mode, OUT, PUBLISHED, half)
    assert (
        auxiliary["generator_sha256"] == decision["generator"]
        and auxiliary["adapter_sha256"] == decision["adapter"]
    )
    assert auxiliary["checkpoint_sha256"] == verification["auxiliary"]
    previous_auxiliary = manifest.get("novel_view", {}).get("checkpoint_sha256")
    manifest["novel_view"] = auxiliary
    manifest["accepted_description"] = (
        f'{parent["accepted_description"]}; coordinate-conditioned {mode} fusion'
    )
    accepted = dict(
        quality_accepted=True,
        parent=parent["checkpoint_sha256"],
        auxiliary=auxiliary["checkpoint_sha256"],
        mode=mode,
        weight_bytes=auxiliary["weight_bytes"],
        cameras=auxiliary["cameras"],
        generator=decision["generator"],
        adapter=decision["adapter"],
        gate=decision,
    )
    accepted_folder = BASELINE / "novel-view"
    staging = BASELINE / ".novel-view-next"
    staging.mkdir(exist_ok=True)
    raw_mode = mode.removesuffix("-calibrated")
    adapter_file = (
        f"{raw_mode}.pt" if raw_mode.startswith("spatial-") else f"fusion-{raw_mode}.pt"
    )
    for name in (
        "generator.pt",
        adapter_file,
        "recipe.json",
        "viewer-verification.json",
        "generator-training.json",
    ):
        shutil.copy2(OUT / name, staging / name)
    if mode.endswith("-calibrated"):
        shutil.copy2(OUT / "fusion-strengths.json", staging / "fusion-strengths.json")
    recipe = json.loads((staging / "recipe.json").read_text())
    recipe.update(quality_accepted=True, accepted_mode=mode)
    write_json(staging / "recipe.json", recipe)
    write_json(staging / "provenance.json", accepted)
    previous_folder = BASELINE / ".novel-view-previous"
    if previous_folder.exists():
        raise ValueError("A prior accepted-model replacement must be recovered first")
    if accepted_folder.exists():
        accepted_folder.rename(previous_folder)
    staging.rename(accepted_folder)
    try:
        sync_accepted_report(mode, label)
    except Exception:
        accepted_folder.rename(staging)
        if previous_folder.exists():
            previous_folder.rename(accepted_folder)
        raise
    parent["novel_view"] = dict(
        mode=mode,
        folder="novel-view",
        generator=decision["generator"],
        adapter=decision["adapter"],
        quality_accepted=True,
    )
    write_json(BASELINE / "provenance.json", parent)
    write_json(local, manifest)
    write_json(OUT / "viewer-provenance.json", accepted)
    if previous_folder.exists():
        shutil.rmtree(previous_folder)
    if previous_auxiliary and previous_auxiliary != auxiliary["checkpoint_sha256"]:
        (PUBLISHED / f"{previous_auxiliary}.bin").unlink(missing_ok=True)
    # Local-only auxiliary manifests belong alongside the ignored local binary.
    (PUBLISHED / "novel-view-weights.json").unlink(missing_ok=True)
    clean = decision["current_orbit"]["held_out"]["clean"]
    update(
        "Accepted local viewer update",
        f'{mode} passed the full-orbit gate and the actual browser-worker parity test. The local viewer now uses the existing parent weights plus the {auxiliary["weight_bytes"]/1e6:.1f} MB novel-view auxiliary model. Held-out voxel IoU {clean["iou"]:.2%}, orbit IoU {clean["orbit_iou"]:.2%}. <a href="../../radiance-fields-experiments/model-viewer/index.html">Open model viewer</a>.',
    )
    append(
        dict(
            event="finished",
            trial=f'novel-view-{auxiliary["checkpoint_sha256"][:12]}',
            description=f"Coordinate-conditioned novel-view {mode}",
            status="Accepted and promoted locally",
            checkpoint_sha256=parent["checkpoint_sha256"],
            auxiliary_sha256=auxiliary["checkpoint_sha256"],
            metrics=dict(
                image_voxel_iou=clean["iou"],
                image_voxel_precision=clean["precision"],
                orbit_iou=clean["orbit_iou"],
                worst_views_iou=clean["worst_views_iou"],
            ),
            evidence=decision,
        )
    )
    print("Local viewer activated", mode, target, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True)
    p.add_argument("--folder", type=Path, default=OUT)
    p.add_argument("--output", type=Path)
    p.add_argument("--half", action="store_true")
    p.add_argument("--activate", action="store_true")
    p.add_argument("--label")
    a = p.parse_args()
    if a.activate:
        if not a.label:
            p.error("--activate requires --label")
        activate(a.mode, a.label, a.half)
    else:
        if not a.output:
            p.error("--output is required")
        print(export(a.mode, a.folder, a.output, a.half)[1])
