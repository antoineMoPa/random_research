"""Test synthesis from images with noncanonical source-camera coordinates."""

import argparse
from statistics import mean

import torch
from PIL import Image

from novel_view import OUT, pipeline, update, append, write_json
from novel_view_fusion import load_generator, generate, evaluation_examples, view_score
from rolling_orbit import source_image, fresh_examples
from opacity_calibration import held_out_examples

SOURCE_CAMERAS = ((45, 15), (220, -25), (139, 0))


@torch.inference_mode()
def main(label):
    generator = load_generator()
    result = dict(
        label=label,
        source_pose=generator.source_pose,
        generator=pipeline.training.digest(OUT / "generator.pt"),
        cohorts={},
    )
    for cohort, factory in (("held_out", held_out_examples), ("fresh", fresh_examples)):
        rows = []
        for group, name, target, rgb in evaluation_examples(cohort, factory):
            target = target[None].cuda()
            original = source_image(target, rgb, "cuda")
            refs = []
            for cam in pipeline.NOVEL:
                color, alpha = pipeline.render_field(
                    target, *cam, side=64, steps=48, return_alpha=True
                )
                refs.append(torch.cat((color[0], alpha[0, ..., None]), -1))
            references = torch.stack(refs)
            canonical = view_score(
                generate(generator, original, pipeline.NOVEL, rgb=True)[0], references
            )
            values = []
            ignored = []
            for camera_index, camera in enumerate(SOURCE_CAMERAS):
                source = pipeline.render_field(target, *camera, side=64, steps=48)
                predicted = generate(
                    generator, source, pipeline.NOVEL, rgb=True, source_camera=camera
                )[0]
                wrong = generate(generator, source, pipeline.NOVEL, rgb=True)[0]
                values.append(view_score(predicted, references))
                ignored.append(view_score(wrong, references))
                if len(rows) in (0,2,7) and camera_index == 0:
                    strips = [torch.cat([view[..., :3].flip(0) for view in images], dim=1) for images in (references, predicted, wrong)]
                    source_strip = torch.cat((source[0].flip(0), source[0].flip(0), source[0].flip(0)), dim=1)
                    panel = torch.cat([source_strip, *strips], dim=0)
                    suffix = '' if not rows else f'-{len(rows)}'
                    Image.fromarray(pipeline.quantize(panel).cpu().numpy()).save(OUT / f'{label}-source-pose-{cohort}{suffix}.webp', lossless=True)
            rows.append(
                dict(
                    name=name,
                    canonical=canonical,
                    correct_source_pose={
                        key: mean(v[key] for v in values) for key in values[0]
                    },
                    ignored_source_pose={
                        key: mean(v[key] for v in ignored) for key in ignored[0]
                    },
                )
            )
        summary = {
            route: {
                key: mean(row[route][key] for row in rows) for key in rows[0][route]
            }
            for route in ("canonical", "correct_source_pose", "ignored_source_pose")
        }
        result["cohorts"][cohort] = dict(summary=summary, rows=rows)
        print(cohort, summary, flush=True)
    write_json(OUT / f"{label}-source-pose-scores.json", result)
    held = result["cohorts"]["held_out"]["summary"]
    fresh = result["cohorts"]["fresh"]["summary"]
    body = f"Noncanonical source camera coordinates. Held-out silhouette IoU {held['correct_source_pose']['silhouette_iou']:.1%}, ignoring source coordinates {held['ignored_source_pose']['silhouette_iou']:.1%}; fresh {fresh['correct_source_pose']['silhouette_iou']:.1%}. <a href='../../radiance-fields-experiments/data/experiment/novel-view/{label}-source-pose-scores.json'>Scores</a>."
    from novel_view_visual_report import publish_latest
    publish_latest(f'novel-view-{label}')
    update(f"{label} · source camera conditioning", body)
    append(
        dict(
            event="diagnostic",
            description=f"{label} noncanonical source camera synthesis",
            status=body.split("<a")[0],
            evidence=result,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label", required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    main(a.label)
