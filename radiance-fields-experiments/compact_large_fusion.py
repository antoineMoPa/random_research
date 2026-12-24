"""Compare a standalone compact model to inference routes using the larger V3c."""
import argparse
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from PIL import Image
import torch

from compact_latent import EXPERIMENT, load_compact
from compact_view_sweep import report
from novel_view import BASELINE, append, pipeline, write_json
from novel_view_fusion import evaluation_examples
from novel_view_infer import load_accepted_pipeline
from opacity_calibration import held_out_examples
from rolling_orbit import CAMERAS, fresh_examples, orbit_scores, source_image

ROUTES = (
    'Compact alone',
    'V3c alone',
    'Compact with V3c RGB and codes',
    'Compact with V3c view codes',
    'Compact with V3c RGB and its own codes',
    'Voxel opacity blend · 25% V3c',
    'Voxel opacity blend · 50% V3c',
)


def route_functions(compact, large, compact_latent, image):
    cameras = compact.candidate_cameras()

    def substitute(external_images, external_codes):
        candidates = large.candidate_latents(image,cameras)
        images = large.generator.render(candidates.flatten(0,1)).unflatten(0,candidates.shape[:2]) if external_images else None
        codes = candidates if external_codes else compact.novel_view_codes(compact_latent,cameras) if external_images else None
        return compact.decode(compact_latent,images,cameras,codes)

    def blend(weight):
        base = compact.reconstruct(compact_latent,True)
        teacher = large.image_field(image)
        # Average premultiplied color with opacity, allowing the compact route
        # to preserve colors in cells that are occupied on only one route.
        alpha = base[...,3:].lerp(teacher[...,3:],weight)
        rgb = (base[...,:3]*base[...,3:]).lerp(teacher[...,:3]*teacher[...,3:],weight)
        return torch.cat((rgb/alpha.clamp_min(1e-5),alpha),-1)

    return (
        lambda: compact.reconstruct(compact_latent,True),
        lambda: large.image_field(image),
        lambda: substitute(True,True),
        lambda: substitute(False,True),
        lambda: substitute(True,False),
        lambda: blend(.25),
        lambda: blend(.50),
    )


@torch.inference_mode()
def evaluate(checkpoint,tag):
    compact=load_compact(checkpoint)
    large=load_accepted_pipeline()
    manifest=json.loads((BASELINE/'novel-view/provenance.json').read_text())
    model_bytes=sum(p.numel()*2 for p in large.parameters())
    scores={}
    for cohort, factory in (('held_out',held_out_examples),('fresh',fresh_examples)):
        rows=[]
        for index,(group,name,target,rgb) in enumerate(evaluation_examples(cohort,factory)):
            field=target[None].cuda()
            observed=source_image(field,rgb,'cuda')
            extra=((0,0),(90,0),(180,0),(270,0),(225,35))
            sources=torch.stack([observed,*[pipeline.render_field(field,*camera,side=64) for camera in extra]],1)
            codes=(compact.image_code(observed),compact.encode_images(sources,(pipeline.ISO,*extra)))
            references=[pipeline.render_field(field,*camera,side=40,steps=48,return_alpha=True) for camera in CAMERAS]
            scene={}
            for route,latent in zip(('one image','six images'),codes):
                functions=route_functions(compact,large,latent,observed)
                values={}
                panels=[]
                for label,run in zip(ROUTES,functions):
                    output=run()
                    values[label]=orbit_scores(output,field,references)
                    if index==2:
                        panels.append(pipeline.render_field(output,*pipeline.NOVEL[0],side=64)[0].flip(0))
                scene[route]=values
                if index==2:
                    truth=pipeline.render_field(field,*pipeline.NOVEL[0],side=64)[0].flip(0)
                    strip=torch.cat([truth,*panels],1)
                    Image.fromarray(pipeline.quantize(strip).cpu().numpy()).save(
                        EXPERIMENT/f'{tag}-{cohort}-{route.replace(" ","-")}.webp',lossless=True)
            rows.append(dict(group=group,name=name,routes=scene))
        scores[cohort]=dict(rows=rows,summary={
            route: {label:{metric:mean(row['routes'][route][label][metric] for row in rows)
                           for metric in ('iou','orbit_iou','orbit_rgb_mae')}
                    for label in ROUTES}
            for route in ('one image','six images')})
        print(cohort,len(rows),flush=True)
    timings={}
    for label,run in zip(ROUTES,route_functions(compact,large,codes[0],observed)):
        for _ in range(3):
            run()
        samples=[]
        for _ in range(10):
            torch.cuda.synchronize()
            start=perf_counter()
            run()
            torch.cuda.synchronize()
            samples.append((perf_counter()-start)*1000)
        timings[label]=median(samples)
    evidence=dict(title='Larger-model fusion on identical scenes',
                  context=f'The compact checkpoint sees one or six observed images; V3c uses the first observed image in all runs. V3c adds {model_bytes/1e6:.1f} MB of FP16 parameters. Timing starts after encoding the compact observed-image latent.',
                  checkpoint_sha256=pipeline.training.digest(checkpoint),
                  v3c_checkpoint=manifest['auxiliary'],v3c_parameter_bytes_fp16=model_bytes,
                  reference='Compact alone',
                  latent_values=compact.latent_size,variants=[(label,) for label in ROUTES],
                  cohorts=scores,median_ms=timings)
    write_json(EXPERIMENT/f'{tag}.json',evidence)
    append(dict(event='diagnostic',description=f'Compact/V3c inference combination ({tag})',
                checkpoint_sha256=evidence['checkpoint_sha256'],
                status='Matched held-out and fresh scenes',
                evidence={cohort:values['summary'] for cohort,values in scores.items()}))
    return evidence


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('tag')
    args=parser.parse_args()
    torch.set_num_threads(2)
    report(args.tag,evaluate(args.checkpoint,args.tag))
