"""Evaluate actual novel mesh renders as well as the voxel-render supervision."""

import argparse
from statistics import mean

import torch
from PIL import Image

from novel_view import OUT, CACHE, load_parent, pipeline, write_json, update, append
from novel_view_fusion import load_generator, generate, view_score, average
from rolling_orbit import source_image
from daytime_fresh import fresh_objects


@torch.inference_mode()
def mesh_examples():
    corpus, _, _, _ = pipeline.scenes.data.expanded_corpus()
    held = [
        obj
        for group, name, obj in pipeline.cohorts(pipeline.training.ROOT, corpus.base)
        if group == "unseen"
    ]
    fresh, _ = fresh_objects()
    for group, objects in (("held_out_singles", held), ("fresh", fresh)):
        path = CACHE / f"mesh-eval-{group}.pt"
        if path.is_file():
            rows = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        else:
            rows = []
            for obj in objects:
                source, _ = pipeline.target_images(obj, 64, (pipeline.ISO,))
                rgb, alpha = pipeline.target_images(obj, 64, pipeline.NOVEL)
                if alpha.ndim == 3:
                    alpha = alpha[..., None]
                rows.append(
                    (obj["spec"]["name"], source[0], torch.cat((rgb, alpha), -1))
                )
            torch.save(rows, path)
        yield group, rows


@torch.inference_mode()
def main(label):
    parent, record = load_parent()
    generator = load_generator()
    result = dict(
        label=label,
        parent=record["checkpoint_sha256"],
        generator=pipeline.training.digest(OUT / "generator.pt"),
        cohorts={},
    )
    for group, examples in mesh_examples():
        rows = []
        for index, (name, source, target) in enumerate(examples):
            target = target.cuda()
            source = source.cuda()[None]
            field = parent.image_field(source)
            predicted = generate(generator, source, pipeline.NOVEL, rgb=True)[0]
            base = []
            for camera in pipeline.NOVEL:
                rgb, alpha = pipeline.render_field(
                    field, *camera, side=64, steps=48, return_alpha=True
                )
                base.append(torch.cat((rgb[0], alpha[0, ..., None]), -1))
            baseline = torch.stack(base)
            metrics = {
                "generator": view_score(predicted, target),
                "baseline": view_score(baseline, target),
                "shuffled_coordinates": view_score(predicted.roll(1, 0), target),
            }
            identity = generate(generator, source, [pipeline.ISO], rgb=True)[0,0]
            matte = (pipeline.quantize(source[0]) == pipeline.quantize(source.new_tensor(pipeline.BACKGROUND))).all(-1, keepdim=True)
            identity_target = torch.cat((source[0], (~matte).float()), -1)
            identity_metrics = view_score(identity[None], identity_target[None])
            rows.append(dict(name=name, scores=metrics, identity=identity_metrics))
            if index < 4:
                pair = torch.cat((source[0].flip(0), identity[..., :3].flip(0)), dim=1)
                Image.fromarray(pipeline.quantize(pair).cpu().numpy()).save(OUT / f"{label}-identity-{group}-{index}.webp", lossless=True)
            print(group, name, metrics, flush=True)
            if index < 4:
                panel = torch.cat(
                    [
                        torch.cat([v[..., :3].flip(0) for v in row], dim=1)
                        for row in (target, baseline, predicted)
                    ],
                    dim=0,
                )
                Image.fromarray(pipeline.quantize(panel).cpu().numpy()).save(
                    OUT / f"{label}-mesh-{group}-{index}.webp", lossless=True
                )
        result["cohorts"][group] = dict(
            summary=average([r["scores"] for r in rows]), rows=rows, identity={metric: mean(r["identity"][metric] for r in rows) for metric in rows[0]["identity"]}
        )
    write_json(OUT / f"{label}-mesh-scores.json", result)
    held = result["cohorts"]["held_out_singles"]["summary"]
    fresh = result["cohorts"]["fresh"]["summary"]
    body = f"Against actual novel mesh images, held-out single-object silhouette IoU {held['generator']['silhouette_iou']:.1%} vs accepted voxel renders {held['baseline']['silhouette_iou']:.1%}. Fresh {fresh['generator']['silhouette_iou']:.1%} vs {fresh['baseline']['silhouette_iou']:.1%}. <a href='../../radiance-fields-experiments/data/experiment/novel-view/{label}-mesh-scores.json'>Mesh-view scores</a>."
    identity=result["cohorts"]["held_out_singles"]["identity"]
    body+=f" Observed-camera reproduction silhouette IoU {identity["silhouette_iou"]:.1%}."
    # Keep the visual report current after the mesh benchmark writes its images.
    from novel_view_visual_report import publish_latest
    publish_latest(f"novel-view-{label}")
    update("Actual mesh novel-view evaluation", body)
    append(
        dict(
            event="diagnostic",
            description=f"{label} actual mesh novel views",
            checkpoint_sha256=record["checkpoint_sha256"],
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
