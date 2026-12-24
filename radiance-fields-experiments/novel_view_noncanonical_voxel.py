"""Evaluate voxel reconstruction from known noncanonical source cameras."""

from statistics import mean

import torch
from PIL import Image

from novel_view import OUT, pipeline, write_json, update, append
from novel_view_infer import load_pipeline
from novel_view_fusion import evaluation_examples
from novel_view_pose_eval import SOURCE_CAMERAS
from novel_view_visual_report import embedded
from opacity_calibration import held_out_examples
from rolling_orbit import fresh_examples
from latent_noise_probe import geometry


@torch.inference_mode()
def main():
    model = load_pipeline(mode='spatial-latent-attention')
    result = dict(generator=model.generator_sha256, cameras=SOURCE_CAMERAS, cohorts={})
    for cohort, factory in (('held_out', held_out_examples), ('fresh', fresh_examples)):
        rows = []
        for _, name, target, _ in evaluation_examples(cohort, factory):
            target = target[None].cuda()
            for camera in SOURCE_CAMERAS:
                source = pipeline.render_field(target, *camera, side=64, steps=48)
                canonical_latent = model.candidate_latents(source, [pipeline.ISO], camera)[0]
                canonical = model.generator.render(canonical_latent)[..., :3]
                latents = model.candidate_latents(source, model.cameras, camera)
                fields = dict(parent_direct=model.parent.image_field(source), parent_canonicalized=model.parent.image_field(canonical), candidate_latents=model.image_field(canonical, candidate_latents=latents))
                rows.append(dict(name=name, camera=camera, scores={key:geometry(value,target) for key,value in fields.items()}))
                if len(rows) == 1:
                    render_camera = pipeline.NOVEL[0]
                    panel = torch.cat([source[0].flip(0)] + [pipeline.render_field(field,*render_camera,side=64)[0].flip(0) for field in (target,*fields.values())], dim=1)
                    Image.fromarray(pipeline.quantize(panel).cpu().numpy()).save(OUT/f'v7-noncanonical-voxel-{cohort}.webp',lossless=True)
        result['cohorts'][cohort] = dict(rows=rows, summary={route:{key:mean(row['scores'][route][key] for row in rows) for key in rows[0]['scores'][route]} for route in rows[0]['scores']})
    write_json(OUT/'v7-noncanonical-voxel.json',result)
    text = ' · '.join(f'{cohort.replace("_"," ")}: '+', '.join(f'{route.replace("_"," ")} {score["iou"]:.2%}' for route,score in values['summary'].items()) for cohort,values in result['cohorts'].items())
    gallery = ''.join(f'<figure><figcaption>{cohort.replace("_"," ")}</figcaption>{embedded(OUT/f"v7-noncanonical-voxel-{cohort}.webp",cohort,"width:100%;max-width:640px;image-rendering:pixelated")}</figure>' for cohort in result['cohorts'])
    update('Noncanonical source to voxel reconstruction',text+'. Each image strip shows input, ground truth, direct parent, canonicalized parent, and ten-latent fusion. '+gallery+'<a href="../../radiance-fields-experiments/data/experiment/novel-view/v7-noncanonical-voxel.json">Full scores</a>.')
    append(dict(event='diagnostic',description='V7 noncanonical input voxel reconstruction',status=text,evidence=result))
    print(text,flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    main()
