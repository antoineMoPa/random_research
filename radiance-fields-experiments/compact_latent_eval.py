"""Canonical and fresh evaluation of the compact shared latent and view decoder."""

import argparse
from html import escape
import json
import os
from pathlib import Path
import re
from statistics import mean, median
import time
from tempfile import TemporaryDirectory

from PIL import Image
import torch
from torch import nn

from compact_latent import EXPERIMENT, GLOBAL_SIZE, export_compact, load_compact, offset_cameras
from novel_view import BASELINE, DATA, pipeline, write_json, append
from novel_view_fusion import evaluation_examples, view_score
from novel_view_visual_report import embedded
from novel_view_quantize import encode_latent, decode_latent
from rolling_orbit import CAMERAS, orbit_scores, source_image, fresh_examples, evaluate, summarize
from opacity_calibration import held_out_examples
from architecture_122 import write_map, sample_matrix


class ReportModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    @property
    def image_encoder(self):
        return self.model.image_encoder

    def encode(self, field):
        return self.model.encode(field)

    def decode(self, code):
        return self.model.reconstruct(code, self.model.with_views)

    def image_field(self, image):
        return self.model.image_field(image)


def architecture_html(out, state, samples):
    stage = int(out.name.split('-')[1])
    codec = state.get("latent_compress.weight")
    width = codec.shape[0] if codec is not None else 16
    side = 16//codec.shape[-1] if codec is not None else 16
    latent_size = GLOBAL_SIZE + width * side**3
    recipe_path = EXPERIMENT/f"stage-{stage}-recipe.json"
    recipe = json.loads(recipe_path.read_text()) if recipe_path.exists() else {}
    count = recipe.get("candidate_views", 12)
    layout = recipe.get("view_layout", "rings")
    nodes = [('Posed RGB images or voxel field', 'One or more 64×64 sources, or a 64³ RGBA field'),
             ('Shared latent', f'2,048 global + {width}×{side}³ spatial values'),
             ('View decoder', 'Camera-conditioned 16×8×8 view latent → 64² RGBA'),
             ('Voxel decoder', 'Global seed + 16³ spatial features, 32→16→8 channels'),
             ('Voxel result', '64³ RGBA')]
    if stage >= 2:
        nodes.insert(3, (f'{count} relative novel views', f'{layout.capitalize()} layout with shared image encoding and spatial pooling'))
    if 'view_latent_features.encoder.0.weight' in state:
        nodes.insert(-1, ('Projected view codes', f'{count} × 16 × 8 × 8 codes, spatial mean/max residual'))
    if 'view_features.query.weight' in state:
        nodes.insert(-1, ('Latent-conditioned view confidence', 'The voxel seed weights each projected candidate at each cell'))
    if 'view_gate.0.weight' in state:
        nodes.insert(-1, ('Per-voxel view fusion', 'Learned gates weight rendered RGB and direct view codes'))
    if 'source_confidence.0.weight' in state:
        nodes.insert(1, ('Spatial observed-view fusion', 'Pose-conditioned confidence and residual over one to six sources'))
    if 'field_patch.0.weight' in state:
        nodes.insert(-1, ('Local subvoxel refinement', '4³ patches per 16³ latent cell; learned spatial residual'))
    diagram = '<div style="display:flex;gap:.5rem;flex-wrap:wrap">'+''.join(f'<div style="background:white;border:1px solid #b4c4bf;padding:.6rem;min-width:130px;flex:1"><strong>{escape(a)}</strong><br><small>{escape(b)}</small></div>' for a,b in nodes)+'</div>'
    layers = [('generator.condition.0.weight','Shared latent and camera-conditioned view decoder'),
              ('field_global.2.weight','Voxel-to-global latent projection'),
              ('seed.0.weight','Global latent to voxel seed'),
              ('view_features.merge.2.weight','Generated view correction')]
    if 'field_patch.0.weight' in state:
        layers.extend((('field_patch.2.weight','Local field patch projection'),('detail_decoder.2.weight','Subvoxel residual logits')))
    if 'source_confidence.0.weight' in state:
        layers.append(('source_residual.2.weight','Observed-view spatial fusion'))
    if 'view_latent_features.encoder.0.weight' in state:
        layers.append(('view_latent_features.merge.2.weight','Generated-view latent projection'))
    if codec is not None:
        layers.extend((('latent_compress.weight','Shared spatial compression'),('latent_expand.weight','Spatial expansion for both decoders')))
    if 'view_gate.2.weight' in state:
        layers.append(('view_gate.2.weight','Per-voxel weights for RGB and projected codes'))
    if 'view_features.query.weight' in state:
        layers.append(('view_features.query.weight','Spatial query for selecting generated views'))
    if 'view_latent_features.query.weight' in state:
        layers.append(('view_latent_features.query.weight','Spatial query for selecting projected codes'))
    maps=[]
    for key, title in layers:
        weight=state[key].reshape(state[key].shape[0],-1)
        path=out/f'{key.replace(".","-")}.webp'
        scale=write_map(path,[sample_matrix(weight)])
        maps.append(f'<figure style="margin:.5rem;min-width:170px;max-width:260px;flex:1">{embedded(path,title,"width:100%") }<figcaption>{escape(title)} · {escape(scale)}</figcaption></figure>')
    path = 'Shared latent → voxel decoder.' if stage == 1 else f'Shared latent → view decoder → {count} 64² RGBA images. Shared latent + those images → the warm-started voxel decoder.'
    branch = '<p><strong>Voxel path:</strong> shared latent + generated view features → voxel decoder. <strong>View path:</strong> same shared latent + camera coordinates → novel image.</p>'
    return f'<section><h2>Compact shared-latent architecture</h2><p>{sum(t.numel()*2 for t in state.values())/1e6:.1f} MB total FP16 weights, including the reused V7 view generator. Image and voxel inputs share a {latent_size:,}-value latent ({latent_size*2:,} raw FP16 bytes per object). Stage {stage}.</p><p>{escape(path)}</p>{diagram}{branch}<h3>Learned projection weights</h3><div style="display:flex;flex-wrap:wrap">{"".join(maps)}</div></section>'


@torch.inference_mode()
def benchmark(model, stage, tag=None):
    tag = tag or f'stage-{stage}'
    result = dict(stage=stage, tag=tag, latent_values=model.latent_size, view_count=model.view_count,
                  view_layout=model.view_layout, cohorts={})
    candidates = model.candidate_cameras()
    evaluation_cameras = offset_cameras(pipeline.ISO)
    routes = ['single', 'three_real', 'field'] + (['single_without_generated_views'] if stage >= 2 else [])
    if stage >= 4:
        routes += ['six_real', 'single_noncanonical']
    if model.view_latent_detail:
        routes += ['single_images_only', 'single_view_latents_only', 'single_cached_view_latents', 'single_cached_view_latents_int8', 'single_cached_view_latents_int4', 'field_view_latents_only', 'six_real_view_latents_only', 'field_without_generated_views', 'six_real_without_generated_views', 'field_cached_view_latents_int4', 'six_real_cached_view_latents_int4']
    for cohort, factory in (('held_out', held_out_examples), ('fresh', fresh_examples)):
        rows=[]
        for index, (group, name, field, rgb) in enumerate(evaluation_examples(cohort, factory)):
            target=field[None].cuda()
            source=source_image(target,rgb,'cuda')
            extra_cameras=((0,0),(90,0))
            real_images=[pipeline.render_field(target,*camera,side=64) for camera in extra_cameras]
            multiple=torch.stack([source,*real_images],1)
            latent=model.image_code(source)
            multi_latent=model.encode_images(multiple,(pipeline.ISO,*extra_cameras))
            field_latent=model.encode(target)
            outputs={
                'single':model.reconstruct(latent,stage>=2),
                'three_real':model.reconstruct(multi_latent,stage>=2),
                'field':model.reconstruct(field_latent,stage>=2),
            }
            if stage>=2:
                outputs['single_without_generated_views']=model.decode(latent)
            if stage >= 4:
                more_cameras = ((180, 0), (270, 0), (225, 35))
                more_images = [pipeline.render_field(target, *camera, side=64) for camera in more_cameras]
                all_cameras = (pipeline.ISO, *extra_cameras, *more_cameras)
                all_images = torch.stack([source, *real_images, *more_images], 1)
                six_latent = model.encode_images(all_images, all_cameras)
                noncanonical = model.encode_images(real_images[1][:, None], [extra_cameras[1]])
                outputs['six_real'] = model.reconstruct(six_latent, True)
                outputs['single_noncanonical'] = model.reconstruct(noncanonical, True, extra_cameras[1])
            if model.view_latent_detail:
                outputs['single_images_only'] = model.reconstruct(latent, True, view_mode='images')
                outputs['single_view_latents_only'] = model.reconstruct(latent, True, view_mode='latents')
                stored_latent=latent.half().float()
                raw_views=model.novel_view_codes(stored_latent,candidates)
                stored_views=raw_views.half().float()
                cache_codes={16:stored_views}
                outputs['single_cached_view_latents']=model.decode_cached_views(stored_latent,stored_views,candidates,'latents')
                for bits in (8,4):
                    packed,scale=encode_latent(raw_views,bits)
                    cache_codes[bits]=decode_latent(packed,scale,bits)
                    outputs[f'single_cached_view_latents_int{bits}']=model.decode_cached_views(stored_latent,cache_codes[bits],candidates,'latents')
                outputs['field_view_latents_only']=model.reconstruct(field_latent,True,view_mode='latents')
                outputs['six_real_view_latents_only']=model.reconstruct(six_latent,True,view_mode='latents')
                outputs['field_without_generated_views']=model.decode(field_latent)
                outputs['six_real_without_generated_views']=model.decode(six_latent)
                for route,common in (('field',field_latent),('six_real',six_latent)):
                    common=common.half().float()
                    packed,scale=encode_latent(model.novel_view_codes(common,candidates),4)
                    outputs[f'{route}_cached_view_latents_int4']=model.decode_cached_views(common,decode_latent(packed,scale,4),candidates,'latents')

            references=[pipeline.render_field(target,*camera,side=40,steps=48,return_alpha=True) for camera in CAMERAS]
            scores={key:orbit_scores(value,target,references) for key,value in outputs.items()}
            target_views=[]
            for camera in evaluation_cameras:
                color,alpha=pipeline.render_field(target,*camera,side=64,steps=48,return_alpha=True)
                target_views.append(torch.cat((color[0],alpha[0,...,None]),-1))
            reference=torch.stack(target_views)
            image_views=model.novel_views(latent,evaluation_cameras)[0]
            voxel_views=model.novel_views(field_latent,evaluation_cameras)[0]
            rows.append(dict(name=name,group=group,voxel=scores,views=dict(image=view_score(image_views,reference),field=view_score(voxel_views,reference))))
            if index in (0,2):
                strips=[]
                for images in (reference,image_views,voxel_views):
                    strips.extend(torch.cat([image[...,:3].flip(0) for image in images[start:start+6]],1) for start in (0,6))
                panel=torch.cat(strips,0)
                Image.fromarray(pipeline.quantize(panel).cpu().numpy()).save(EXPERIMENT/f'{tag}-{cohort}-{index}-views.webp',lossless=True)
                camera=pipeline.NOVEL[0]
                renders=[pipeline.render_field(value,*camera,side=64)[0].flip(0) for value in (target,*list(outputs.values())[:4])]
                panel=torch.cat([source[0].flip(0),*renders],1)
                Image.fromarray(pipeline.quantize(panel).cpu().numpy()).save(EXPERIMENT/f'{tag}-{cohort}-{index}-voxel.webp',lossless=True)
                if stage >= 4:
                    observed = torch.cat([image[0].flip(0) for image in (source, *real_images, *more_images)], 1)
                    reconstructions = [target, outputs['single'], outputs['three_real'], outputs['six_real'], outputs['single_noncanonical']]
                    rendered = [pipeline.render_field(value, *camera, side=64)[0].flip(0) for value in reconstructions]
                    rendered.append(real_images[1][0].flip(0))
                    comparison = torch.cat((observed, torch.cat(rendered, 1)), 0)
                    Image.fromarray(pipeline.quantize(comparison).cpu().numpy()).save(EXPERIMENT/f'{tag}-{cohort}-{index}-sources.webp',lossless=True)
                if model.view_latent_detail:
                    names=('single','single_images_only','single_view_latents_only','single_cached_view_latents','single_cached_view_latents_int8','single_cached_view_latents_int4')
                    fields=[target]+[outputs[name] for name in names]
                    panels=[source[0].flip(0)]+[pipeline.render_field(value,*camera,side=64)[0].flip(0) for value in fields]
                    Image.fromarray(pipeline.quantize(torch.cat(panels,1)).cpu().numpy()).save(EXPERIMENT/f'{tag}-{cohort}-{index}-cache-voxels.webp',lossless=True)
                    selected=list(range(0,len(candidates),max(1,len(candidates)//6)))[:6]
                    cache_reference=[]
                    for pose in (candidates[v] for v in selected):
                        color, alpha = pipeline.render_field(target,*pose,side=64,steps=48,return_alpha=True)
                        cache_reference.append(color[0].flip(0))
                    variants=[model.render_view_codes(raw_views)[0]]+[model.render_view_codes(cache_codes[bits])[0] for bits in (16,8,4)]
                    panels=[torch.cat(cache_reference,1)]+[torch.cat([value[v,...,:3].flip(0) for v in selected],1) for value in variants]
                    Image.fromarray(pipeline.quantize(torch.cat(panels,0)).cpu().numpy()).save(EXPERIMENT/f'{tag}-{cohort}-{index}-cache-views.webp',lossless=True)


        metrics=('iou','orbit_iou','worst_views_iou','orbit_rgb_mae')
        result['cohorts'][cohort]=dict(rows=rows,summary={route:{metric:mean(row['voxel'][route][metric] for row in rows) for metric in metrics} for route in routes},views={route:{metric:mean(row['views'][route][metric] for row in rows) for metric in ('silhouette_iou','rgb_mae','foreground_mae')} for route in ('image','field')})
    write_json(EXPERIMENT/f'{tag}-benchmark.json',result)
    print(stage,{k:v['summary'] for k,v in result['cohorts'].items()},flush=True)
    return result


@torch.inference_mode()
def profile_decoder(model,stage):
    _,_,field,rgb=next(iter(evaluation_examples('held_out',held_out_examples)))
    latent=model.image_code(source_image(field[None].cuda(),rgb,'cuda'))
    candidates=model.candidate_cameras()
    modes={'shared_latent_only':lambda: model.reconstruct(latent,False)}
    if model.with_views:
        modes['rendered_images']=lambda: model.reconstruct(latent,True,view_mode='images')
    if model.view_latent_detail:
        stored_latent=latent.half().float()
        raw_codes=model.novel_view_codes(stored_latent,candidates)
        codes=raw_codes.half().float()
        int4,scale=encode_latent(raw_codes,4)
        modes['direct_view_latents']=lambda: model.reconstruct(latent,True,view_mode='latents')
        modes['images_and_view_latents']=lambda: model.reconstruct(latent,True,view_mode='both')
        modes['cached_view_latents']=lambda: model.decode_cached_views(stored_latent,codes,candidates,'latents')
        modes['cached_int4_view_latents']=lambda: model.decode_cached_views(stored_latent,decode_latent(int4,scale,4),candidates,'latents')
    result={}
    for name,run in modes.items():
        for _ in range(3): run()
        samples=[]
        for _ in range(15):
            torch.cuda.synchronize()
            begin=time.perf_counter()
            run()
            torch.cuda.synchronize()
            samples.append((time.perf_counter()-begin)*1000)
        result[name]=dict(median_ms=median(samples),samples_ms=samples)
    write_json(EXPERIMENT/f'stage-{stage}-latency.json',dict(device=torch.cuda.get_device_name(),precision='float32',view_count=model.view_count,modes=result))
    return result


def latency_html(stage):
    path=EXPERIMENT/f'stage-{stage}-latency.json'
    if not path.exists(): return ''
    timings=json.loads(path.read_text())
    rows=''.join(f'<tr><th>{escape(name.replace("_"," "))}</th><td>{value["median_ms"]:.1f} ms</td></tr>' for name,value in timings['modes'].items())
    return f'<h2>Decoder inference time</h2><p>Median of 15 synchronized runs on {escape(timings["device"])} in float32, starting from a reusable shared latent. Generation of {timings.get("view_count",12)} view codes is included except in the cached routes. INT4 timing includes unpacking and applying the stored scales.</p><table><tr><th>Route</th><th>Median latency</th></tr>{rows}</table>'


def attach_latency(stage):
    block=latency_html(stage)
    for path in (EXPERIMENT/f'stage-{stage}-standard/index.html',DATA/'latest.html'):
        if not path.exists(): continue
        text=path.read_text()
        if path==DATA/'latest.html' and f'stage-{stage}-standard · Image' not in text: continue
        pattern=r'<h2>Decoder inference time</h2>.*?</table>'
        if re.search(pattern,text,re.S): path.write_text(re.sub(pattern,lambda _:block,text,flags=re.S))


def diagnostic_html(stage):
    entries=[]
    for n in range(1,stage+1):
        path=EXPERIMENT/f'stage-{n}-benchmark.json'
        if not path.exists(): continue
        result=json.loads(path.read_text())
        for cohort, values in result['cohorts'].items():
            for route,metric in values['summary'].items():
                entries.append(f'<tr><td>{n}</td><td>{cohort}</td><td>{escape(route.replace("_"," "))}</td><td>{metric["iou"]:.2%}</td><td>{metric["orbit_iou"]:.2%}</td><td>{metric["worst_views_iou"]:.2%}</td><td>{metric["orbit_rgb_mae"]:.2%}</td></tr>')
    images=[]
    recipe_path=EXPERIMENT/f"stage-{stage}-recipe.json"
    recipe=json.loads(recipe_path.read_text()) if recipe_path.exists() else {}
    count=recipe.get("candidate_views",12)
    for cohort in ('held_out','fresh'):
        for index in (0,2):
            view=EXPERIMENT/f'stage-{stage}-{cohort}-{index}-views.webp'
            reconstruction=EXPERIMENT/f'stage-{stage}-{cohort}-{index}-voxel.webp'
            if view.exists():
                images.append(f'<figure style="max-width:540px">{embedded(view,"Twelve novel views from both latent input routes","width:100%;image-rendering:pixelated")}<figcaption>{cohort} · target, image latent, voxel latent (each two rows of six cameras)</figcaption></figure>')
            sources=EXPERIMENT/f'stage-{stage}-{cohort}-{index}-sources.webp'
            if sources.exists():
                images.append(f'<figure style="max-width:540px">{embedded(sources,"Observed source count and camera comparison","width:100%;image-rendering:pixelated")}<figcaption>{cohort} · six observed RGB sources (top). Bottom: target, one source, three sources, six sources, one noncanonical source, noncanonical input.</figcaption></figure>')
            cache_voxels=EXPERIMENT/f'stage-{stage}-{cohort}-{index}-cache-voxels.webp'
            cache_views=EXPERIMENT/f'stage-{stage}-{cohort}-{index}-cache-views.webp'
            if cache_voxels.exists():
                images.append(f'<figure style="max-width:640px">{embedded(cache_voxels,"View-code fusion ablations","width:100%;image-rendering:pixelated")}<figcaption>{cohort} · original input, target, images + view codes, images only, view codes only, FP16 cache, INT8 cache, INT4 cache.</figcaption></figure>')
            if cache_views.exists():
                images.append(f'<figure style="max-width:540px">{embedded(cache_views,"Novel-image fidelity after caching view latents","width:100%;image-rendering:pixelated")}<figcaption>{cohort} · up to six of the {count} decoder camera angles. Rows: target, raw view-code prediction, FP16, INT8 and INT4 cached view-code predictions.</figcaption></figure>')
            if reconstruction.exists():
                images.append(f'<figure style="max-width:540px">{embedded(reconstruction,"Voxel comparison","width:100%;image-rendering:pixelated")}<figcaption>Source, target, single input, three observed inputs, voxel latent'+(', decoder without generated views' if stage>=2 else '')+'</figcaption></figure>')
    clarification = ' Stage 3 refines the voxel encoder while freezing the image path and both decoders.' if stage >= 3 else ''
    if stage >= 4: clarification += ' Stage 4 jointly trains the field encoder and decoder with stronger occupied-color losses and varied source cameras.'
    if stage >= 5: clarification += ' Stage 5 adds zero-initialized local field patches and a learned spatial residual at 64³ resolution.'
    if stage >= 6: clarification += ' Stage 6 uses pose-aware spatial fusion and low-rate source encoder tuning with actual held-view targets.'
    for n in range(7,stage+1):
        recipe_path=EXPERIMENT/f'stage-{n}-recipe.json'
        if recipe_path.exists():
            recipe=json.loads(recipe_path.read_text())
            clarification+=f' Stage {n}: {recipe.get("continuation","continuation training")}. '
    history=[]
    for n in range(1,stage+1):
        for cohort in ('held_out','fresh'):
            path=EXPERIMENT/f'stage-{n}-{cohort}-2-voxel.webp'
            if path.exists():
                history.append(f'<figure style="max-width:360px;min-width:240px;margin:.5rem">{embedded(path,"Same object reconstructed across stages","width:100%;image-rendering:pixelated")}<figcaption>Stage {n} · {cohort.replace("_"," ")}</figcaption></figure>')
    latency=latency_html(stage)
    cache_size=''
    if stage>=7 and recipe.get("view_latent_detail"):
        cache_size=f'<h2>Direct generated-view cache sizes</h2><p>{count} view codes of shape 16×8×8. Raw FP16 storage is {count*2048:,} bytes, INT8 with per-channel scales is {count*1056:,} bytes, and INT4 with scales is {count*544:,} bytes. The table evaluates the actual cached routes using FP16 shared codes and each view-code precision.</p>'
    return '<h2>Shared latent and multi-source comparison</h2><p>Stage 1 decodes latent only. Stage 2 adds twelve generated images to the warm-started decoder.'+clarification+' Three-real-input route uses the same model with two additional observed posed images.</p><div class="scroll"><table><tr><th>Stage</th><th>Cohort</th><th>Route</th><th>Voxel IoU</th><th>Orbit IoU</th><th>Weakest views</th><th>Orbit RGB error</th></tr>'+''.join(entries)+'</table></div><h3>Same objects across training stages</h3><div style="display:flex;flex-wrap:wrap">'+''.join(history)+'</div>'+''.join(images)+cache_size+latency


def warm_start_html(stage,result,recipe):
    warm_start=recipe.get('warm_start') or {}
    match=re.fullmatch(r'stage-(\d+)(?:-inference)?\.pt',Path(warm_start.get('path','')).name)
    if not match or int(match[1])==stage:
        return ''
    parent=int(match[1])
    scores=EXPERIMENT/f'stage-{parent}-benchmark.json'
    if not scores.exists():
        return ''
    before=json.loads(scores.read_text())
    rows=[]
    view_rows=[]
    figures=[]
    view_figures=[]
    for cohort in ('held_out','fresh'):
        original=before['cohorts'][cohort]
        current=result['cohorts'][cohort]
        for route,label in (('single','One observed image'),('three_real','Three observed images'),
                            ('six_real','Six observed images'),('field','Voxel input')):
            old=original['summary'][route]
            new=current['summary'][route]
            cells=''.join(f'<td>{old[key]:.2%}</td><td>{new[key]:.2%}</td><td>{(new[key]-old[key])*100:+.2f}</td>'
                          for key in ('iou','orbit_iou'))
            rows.append(f'<tr><th>{cohort.replace("_"," ")}</th><td>{label}</td>{cells}</tr>')
        for route,label in (('image','One observed image'),('field','Voxel input')):
            old=original['views'][route]
            new=current['views'][route]
            cells=''.join(f'<td>{old[key]:.2%}</td><td>{new[key]:.2%}</td><td>{(new[key]-old[key])*100:+.2f}</td>'
                          for key in ('silhouette_iou','foreground_mae'))
            view_rows.append(f'<tr><th>{cohort.replace("_"," ")}</th><td>{label}</td>{cells}</tr>')
        for source,label in ((parent,'Training parent'),(stage,'Candidate')):
            image_path=EXPERIMENT/f'stage-{source}-{cohort}-2-views.webp'
            if image_path.exists():
                view_figures.append(f'<figure style="max-width:340px">{embedded(image_path,label,"width:100%")}<figcaption>{cohort.replace("_"," ")} · {label}, stage {source}. Fixed test cameras, target, image latent and voxel latent in three pairs of rows.</figcaption></figure>')
            path=EXPERIMENT/f'stage-{source}-{cohort}-2-voxel.webp'
            if path.exists():
                figures.append(f'<figure style="max-width:385px">{embedded(path,label,"width:100%")}<figcaption>{cohort.replace("_"," ")} · {label}, stage {source}. Source, target, one image, three images, voxel input, shared latent only.</figcaption></figure>')
    return (f'<section><h2>Change from the training parent · stage {parent}</h2>'
            f'<p>{before.get("latent_values",67584):,} → {result["latent_values"]:,} shared latent values.</p>'
            '<div class="scroll"><table><tr><th rowspan="2">Cohort</th><th rowspan="2">Input</th><th colspan="3">Voxel IoU</th><th colspan="3">Orbit IoU</th></tr>'
            '<tr><th>Parent</th><th>Candidate</th><th>Change, pp</th><th>Parent</th><th>Candidate</th><th>Change, pp</th></tr>'
            +''.join(rows)+'</table></div><div style="display:flex;flex-wrap:wrap">'+''.join(figures)+'</div>'
            '<h3>Direct generated views at fixed test cameras</h3>'
            '<div class="scroll"><table><tr><th rowspan="2">Cohort</th><th rowspan="2">Input</th><th colspan="3">Silhouette IoU</th><th colspan="3">Foreground RGB error</th></tr>'
            '<tr><th>Parent</th><th>Candidate</th><th>Change, pp</th><th>Parent</th><th>Candidate</th><th>Change, pp</th></tr>'
            +''.join(view_rows)+'</table></div><div style="display:flex;flex-wrap:wrap">'+''.join(view_figures)+'</div></section>')


@torch.inference_mode()
def main(stage, checkpoint=None):
    path=Path(checkpoint) if checkpoint else EXPERIMENT/f'stage-{stage}.pt'
    model=load_compact(path)
    result=benchmark(model,stage)
    profile_decoder(model,stage)
    report_model=ReportModel(model).eval()
    out=EXPERIMENT/f'stage-{stage}-standard'
    out.mkdir(exist_ok=True)
    corpus, _, dataset, prompt_set=pipeline.scenes.data.expanded_corpus()
    scores,samples=pipeline.evaluate(report_model,corpus,out)
    write_json(out/'voxel-scores.json',scores);write_json(out/'examples.json',samples)
    prior=json.loads((BASELINE/'provenance.json').read_text())
    recipe=json.loads((EXPERIMENT/f'stage-{stage}-recipe.json').read_text())
    parent_stage = prior.get('compact_model', {}).get('stage') if stage >= 10 else None
    baseline = f'stage-{parent_stage}-standard' if parent_stage else '../../baseline/novel-view/standard'
    field_steps=0 if recipe.get('source_only') else recipe['step_budget'] if stage==3 or recipe.get('field_only') else recipe['step_budget']//(3 if stage>=6 else (2 if stage>=4 else 4))
    record=dict(prior,**{'experiment':out.name,'baseline':baseline,'latent_dim':model.latent_size,'parameters':recipe['parameters'],'quality_accepted':False,'checkpoint_sha256':pipeline.training.digest(path),'checkpoint':os.path.relpath(path.resolve(),out.resolve()),'checkpoint_bytes':path.stat().st_size,'parent_checkpoint_sha256':prior['compact_model']['checkpoint_sha256'] if parent_stage else prior['checkpoint_sha256'],
        'architecture':dict(variant='compact_shared_latent',global_latent=2048,world_latent_shape=list(model.latent_shape),latent_patch=model.latent_patch,candidate_views=model.view_count if stage>=2 else 0,view_layout=model.view_layout,gated_views=model.gated_views,query_views=model.query_views,field_side=64,posed_multi_source=True,spatial_detail=recipe.get('spatial_detail',False),source_detail=recipe.get('source_detail',False),view_latent_detail=recipe.get('view_latent_detail',False)),
        'color_supervision':'Compact shared image/voxel latent and direct target supervision. Stage 2 adds twelve generated views to the same decoder.','prompt_set':prompt_set,
        'field_steps':field_steps,'image_steps':recipe['step_budget']-field_steps,
        'field_rates':{'field':recipe['rate'],'field_min':recipe['rate']*.12},'image_lr':recipe['rate'],'image_min_lr':recipe['rate']*.12})
    record['encoder'] = 'compact_shared_pose_encoder'
    record['color_supervision'] = recipe.get('continuation') or record['color_supervision']
    record['warm_start'] = recipe.get('warm_start')
    record['generated_view_metrics'] = result['cohorts']['held_out']['views']
    training = json.loads((EXPERIMENT/f'stage-{stage}-training.json').read_text())
    record['training_elapsed_seconds'] = training['history'][-1]['elapsed_seconds']
    record.pop('field_training_seconds', None)
    record.pop('image_training_seconds', None)
    write_json(out/'provenance.json',record)
    pipeline.architecture_html=architecture_html
    pipeline.report(out,out.name,record,scores,samples,model.state_dict())
    html=(out/'index.html').read_text().replace('../standard/','../../../baseline/novel-view/standard/').replace('../../rolling_experiment.py','../../../../compact_latent_train.py')
    html=html.replace('<th>../../baseline/novel-view/standard ·','<th>Accepted V3c ·').replace('>experiment ../../baseline/novel-view/standard<','>accepted V3c<').replace('<th scope="row">../../baseline/novel-view/standard</th>','<th scope="row">Accepted V3c</th>')
    html=re.sub(r'<p>The voxel autoencoder trained for .*?Training images are canonical mesh renders for singles and canonical voxel renders for compositions\.</p>',f'<p>Shared latent reconstruction training, stage {stage}: {record["field_steps"]:,} voxel-input steps and {record["image_steps"]:,} image-input steps on the same training corpus. {escape(record["color_supervision"])}.</p>',html,flags=re.S)
    html=html.replace('</main>',warm_start_html(stage,result,recipe)+diagnostic_html(stage)+'</main>')
    html=pipeline.embed_report_images(html,out)
    (out/'index.html').write_text(html)
    def relative(match):
        attr,value=match.groups()
        return match.group(0) if value.startswith(('data:','http:','https:','#','javascript:')) else f'{attr}="{os.path.relpath((out/value).resolve(),DATA)}"'
    (DATA/'latest.html').write_text(re.sub(r'(href|src)="([^"]+)"',relative,html))
    summary=result['cohorts']['held_out']['summary']['single']
    append(dict(event='diagnostic',description=f'Compact shared latent stage {stage} canonical and fresh comparison',checkpoint_sha256=record['checkpoint_sha256'],metrics=dict(image_voxel_iou=summary['iou'],orbit_iou=summary['orbit_iou'],worst_views_iou=summary['worst_views_iou']),status='Experimental model, no local viewer promotion',evidence=result))
    print('Saved',out/'index.html',flush=True)


@torch.inference_mode()
def interim(stage, checkpoint=None, pose_grid=False, retain=False):
    """Evaluate an immutable FP16 snapshot without changing the live report."""
    with TemporaryDirectory(prefix='.interim-', dir=EXPERIMENT) as temporary:
        folder=Path(temporary)
        source=Path(checkpoint) if checkpoint else EXPERIMENT/f'stage-{stage}.pt'
        retained=folder/'training.pt'
        os.link(source,retained)
        snapshot=folder/'inference.pt'
        export_compact(retained,snapshot)
        step=torch.load(snapshot,weights_only=True,mmap=True,map_location='cpu')['steps']
        tag=f'stage-{stage}-step-{step}'
        digest=pipeline.training.digest(snapshot)
        print(f'Provisional snapshot {tag}',flush=True)
        model=load_compact(snapshot)
        result=benchmark(model,stage,tag)
        result.update(checkpoint_sha256=digest,steps=step,retained_checkpoint=f'{tag}-inference.pt' if retain else None)
        write_json(EXPERIMENT/f'{tag}-benchmark.json',result)
        corpus,_,_,_=pipeline.scenes.data.expanded_corpus()
        _,samples=pipeline.evaluate(ReportModel(model),corpus,folder)
        colors={method:pipeline.rendered_color_scores(folder,samples,method) for method in ('Image','Field')}
        write_json(EXPERIMENT/f'{tag}-color.json',colors)
        print('Canonical color',colors,flush=True)
        summary=result['cohorts']['held_out']['summary']
        append(dict(event='diagnostic',description=f'Compact {tag} provisional FP16 snapshot',checkpoint_sha256=digest,
                    status='Training continues; interim benchmark',metrics=dict(field_voxel_iou=summary['field']['iou'],image_voxel_iou=summary['single']['iou'],orbit_iou=summary['single']['orbit_iou']),
                    evidence=dict(cohorts={key:value['summary'] for key,value in result['cohorts'].items()},canonical_color=colors)))
        del model
        torch.cuda.empty_cache()
        if pose_grid:
            from compact_latent_pose_eval import evaluate as evaluate_pose_grid
            evaluate_pose_grid(stage,snapshot,tag)
        if retain:
            snapshot.replace(EXPERIMENT/f'{tag}-inference.pt')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',type=int,choices=range(1,31))
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--interim',action='store_true')
    parser.add_argument('--pose-grid',action='store_true')
    parser.add_argument('--retain',action='store_true',help='Keep the immutable interim FP16 checkpoint')
    args=parser.parse_args();torch.set_num_threads(2)
    if args.interim: interim(args.stage,args.checkpoint,args.pose_grid,args.retain)
    else: main(args.stage,args.checkpoint)
