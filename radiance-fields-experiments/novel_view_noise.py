"""Measure coordinate-conditioned view generation under the accepted background benchmark."""

import argparse
from statistics import mean

import torch

from novel_view import OUT, pipeline, update, write_json, append
from novel_view_fusion import load_generator, generate, evaluation_examples, view_score
from rolling_orbit import variants, fresh_examples, source_image
from opacity_calibration import held_out_examples


@torch.inference_mode()
def main(label):
    generator = load_generator()
    rng = torch.Generator(device="cuda").manual_seed(20261223)
    result = dict(
        label=label,
        generator=pipeline.training.digest(OUT / "generator.pt"),
        cohorts={},
    )
    for cohort, factory in (("held_out", held_out_examples), ("fresh", fresh_examples)):
        rows = []
        for group, name, target, rgb in evaluation_examples(cohort, factory):
            target = target[None].cuda()
            source = source_image(target, rgb, "cuda")
            references = []
            for camera in pipeline.NOVEL:
                image, alpha = pipeline.render_field(
                    target, *camera, side=64, steps=48, return_alpha=True
                )
                references.append(torch.cat((image[0], alpha[0, ..., None]), -1))
            references = torch.stack(references)
            scores = {
                condition: view_score(
                    generate(generator, image, pipeline.NOVEL, rgb=True)[0], references
                )
                for condition, image in variants(source, rng, extended=True).items()
            }
            rows.append(dict(name=name, scores=scores))
            print(cohort, name, flush=True)
        summary = {
            condition: {
                metric: mean(row["scores"][condition][metric] for row in rows)
                for metric in rows[0]["scores"][condition]
            }
            for condition in rows[0]["scores"]
        }
        result["cohorts"][cohort] = dict(summary=summary, rows=rows)
    write_json(OUT / f"{label}-noise-scores.json", result)
    held = result["cohorts"]["held_out"]["summary"]
    body = " · ".join(f'{name} {held[name]["silhouette_iou"]:.1%}' for name in held)
    update(
        f"{label} · background robustness",
        f'Novel-view silhouette IoU by input background: {body}. <a href="../../radiance-fields-experiments/data/experiment/novel-view/{label}-noise-scores.json">Full scores</a>.',
    )
    append(
        dict(
            event="diagnostic",
            description=f"{label} novel-view background robustness",
            status=body,
            evidence=result,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label", required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    main(a.label)
