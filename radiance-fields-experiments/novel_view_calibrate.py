"""Calibrate residual code or spatial fusion strength using only seen scenes."""

import argparse
import json
from statistics import mean

import torch

from novel_view import OUT, load_parent, pipeline, update, append, write_json
from novel_view_fusion import (
    EVAL_MODES,
    CAMERA_SET,
    Fusion,
    generate,
    load_generator,
    evaluation_examples,
    write_report,
    average,
    view_score,
)
from novel_view_spatial import SpatialFusion
from rolling_orbit import CAMERAS, orbit_scores, source_image, fresh_examples
from opacity_calibration import held_out_examples
from latent_noise_probe import geometry
import seen_comparison

STRENGTHS = (0.0, 0.125, 0.25, 0.375, 0.5, 0.75, 1.0)


@torch.inference_mode()
def main(modes, label):
    parent, record = load_parent()
    generator = load_generator()
    digest = pipeline.training.digest(OUT / "generator.pt")
    adapters = {}
    for mode in modes:
        spatial = mode.startswith("spatial-")
        name = mode.removeprefix("spatial-").removesuffix("-direct")
        path = OUT / (f"{mode}.pt" if spatial else f"fusion-{mode}.pt")
        state = torch.load(path, weights_only=True, map_location="cpu")
        adapter = SpatialFusion(name, state.get("cameras", CAMERA_SET)) if spatial else Fusion(name)
        assert state["generator"] == digest
        adapter.load_state_dict(state["state"])
        adapters[mode] = adapter.cuda().eval()

    def candidates(source):
        base = parent.image_code(source)
        baseline = parent.decode_image(base, source)
        latent = generate(generator, source, CAMERA_SET)
        full = (
            pipeline.quantize(generator.render(latent.flatten(0, 1)))
            .float()
            .unflatten(0, (len(source), len(CAMERA_SET)))
            / 255
        )
        correction = {}
        for mode, adapter in adapters.items():
            values = full if adapter.mode.startswith("rgb") else latent
            if mode.startswith("spatial-"):
                if adapter.cameras != CAMERA_SET:
                    values = generate(generator, source, adapter.cameras, rgb=adapter.mode.startswith("rgb"))
                    if adapter.mode.startswith("rgb"):
                        values = pipeline.quantize(values).float() / 255
                corrected = adapter(baseline, values)
                correction[mode] = torch.logit(
                    corrected.clamp(1e-5, 1 - 1e-5)
                ) - torch.logit(baseline.clamp(1e-5, 1 - 1e-5))
            else:
                correction[mode] = adapter(base, values) - base
        return base, baseline, correction

    def adjusted(source, base, baseline, correction, mode, strength):
        if strength == 0:
            return baseline
        if mode.startswith("spatial-"):
            return (
                torch.logit(baseline.clamp(1e-5, 1 - 1e-5))
                + strength * correction[mode]
            ).sigmoid()
        return parent.decode_image(base + strength * correction[mode], source)

    seen = []
    for group, name, target, rgb in evaluation_examples(
        "seen", seen_comparison.examples
    ):
        target = target[None].cuda()
        source = source_image(target, rgb, "cuda")
        base, baseline, correction = candidates(source)
        scores = {
            mode: {
                str(s): geometry(
                    adjusted(source, base, baseline, correction, mode, s), target
                )
                for s in STRENGTHS
            }
            for mode in modes
        }
        seen.append(dict(name=name, scores=scores))
        print("Calibration", name, flush=True)
    selected = {}
    for mode in modes:
        averages = {
            s: {
                metric: mean(row["scores"][mode][str(s)][metric] for row in seen)
                for metric in ("iou", "precision", "recall")
            }
            for s in STRENGTHS
        }
        valid = [
            s
            for s in STRENGTHS
            if averages[s]["recall"] >= 0.9 * averages[0.0]["recall"]
        ]
        selected[mode] = max(valid, key=lambda s: averages[s]["iou"])
    print("Selected strengths", selected, flush=True)
    result = dict(
        label=label,
        parent=record["checkpoint_sha256"],
        generator=digest,
        generator_bytes=(OUT / "generator.pt").stat().st_size,
        quality_accepted=False,
        selected=selected,
        seen=seen,
        cohorts={},
    )
    for cohort, factory in (("held_out", held_out_examples), ("fresh", fresh_examples)):
        rows = []
        for group, name, target, rgb in evaluation_examples(cohort, factory):
            target = target[None].cuda()
            source = source_image(target, rgb, "cuda")
            base, baseline, correction = candidates(source)
            outputs = {
                "baseline": baseline,
                **{
                    f"{mode}-calibrated": adjusted(
                        source, base, baseline, correction, mode, s
                    )
                    for mode, s in selected.items()
                },
            }
            references = [
                pipeline.render_field(
                    target, *camera, side=40, steps=48, return_alpha=True
                )
                for camera in CAMERAS
            ]
            scores = {}
            for route, value in outputs.items():
                metric = orbit_scores(value, target, references)
                metric.pop("view_iou")
                metric.pop("symmetry_error")
                alpha = target[..., 3]
                metric["voxel_rgb_mae"] = float(
                    ((value[..., :3] - target[..., :3]).abs().mean(-1) * alpha).sum()
                    / alpha.sum().clamp_min(1)
                )
                scores[route] = metric
            rows.append(dict(name=name, voxel=scores))
            print(
                cohort,
                name,
                {k: round(v["iou"], 3) for k, v in scores.items()},
                flush=True,
            )
        result["cohorts"][cohort] = dict(
            rows=rows, voxel=average([r["voxel"] for r in rows]), views={}
        )
    write_json(OUT / f"{label}-scores.json", result)
    strengths = OUT / "fusion-strengths.json"
    previous = json.loads(strengths.read_text()) if strengths.exists() else {}
    merged = previous.get("selected", {}) if previous.get("generator") == digest else {}
    merged.update(selected)
    write_json(strengths, dict(generator=digest, selected=merged))
    write_json(
        OUT / f"{label}-strengths.json", dict(generator=digest, selected=selected)
    )
    write_report(label, result, [])
    held = result["cohorts"]["held_out"]["voxel"]
    fresh = result["cohorts"]["fresh"]["voxel"]
    body = f'Seen-selected strengths with at least 90% baseline recall. Held-out baseline {held["baseline"]["iou"]:.1%}. '
    for mode, strength in selected.items():
        route = f"{mode}-calibrated"
        body += f'{mode} × {strength:g} → {held[route]["iou"]:.1%} held-out / {fresh[route]["iou"]:.1%} fresh. '
    body += f'<a href="../../radiance-fields-experiments/data/experiment/novel-view/{label}.html">Full comparison</a>.'
    update("Seen-calibrated fusion strength", body)
    append(
        dict(
            event="diagnostic",
            description=label,
            checkpoint_sha256=record["checkpoint_sha256"],
            status=body.split("<a")[0],
            evidence=result,
        )
    )
    route = max((key for key in held if key != "baseline"), key=lambda key: held[key]["iou"])
    del parent, generator, adapters
    torch.cuda.empty_cache()
    from novel_view_standard_report import main as standard_report
    standard_report(route, label)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--modes",
        nargs="+",
        choices=(
            *EVAL_MODES,
            "spatial-control",
            "spatial-rgb",
            "spatial-latent",
            "spatial-rgb-delta",
        "spatial-latent-attention",
        ),
        required=True,
    )
    p.add_argument("--label", default="fusion-calibration")
    a = p.parse_args()
    torch.set_num_threads(2)
    main(a.modes, a.label)
