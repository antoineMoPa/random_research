"""Evaluate the compact candidate against the currently accepted full model."""

import argparse
from html import escape
import json
from pathlib import Path
from statistics import mean, median
import re
from time import perf_counter

import torch

from compact_latent import EXPERIMENT, load_compact
from compact_latent_eval import ReportModel
from novel_view import BASELINE, DATA, pipeline, write_json, append
from novel_view_fusion import evaluation_examples
from rolling_orbit import evaluate, summarize, fresh_examples
from opacity_calibration import held_out_examples
from rolling_experiment import shape_assessment


def attach_validation(stage):
    gate_path=EXPERIMENT/f'stage-{stage}-gate.json'
    prompt_path=EXPERIMENT/f'stage-{stage}-prompt-rmse.json'
    sections=[]
    view_count=12
    benchmark=EXPERIMENT/f'stage-{stage}-benchmark.json'
    if benchmark.exists():
        data=json.loads(benchmark.read_text())
        view_count=data.get('view_count',12)
        rows=[]
        for cohort,values in data['cohorts'].items():
            for route,score in values['views'].items():
                rows.append(f'<tr><th>{escape(cohort.replace("_"," "))}</th><td>{escape(route)} → latent</td><td>{score["silhouette_iou"]:.2%}</td><td>{score["foreground_mae"]:.2%}</td></tr>')
        sections.append('<h2>Novel-view generation at twelve fixed test cameras</h2><table><tr><th>Cohort</th><th>Input route</th><th>Silhouette IoU</th><th>Foreground RGB error</th></tr>'+''.join(rows)+'</table>')
    verification=EXPERIMENT/'latent-reuse-verification.json' if stage == 3 else EXPERIMENT/f'stage-{stage}-latent-reuse-verification.json'
    if verification.exists():
        data=json.loads(verification.read_text())
        sections.append(f'<h2>Reusable shared latent</h2><p>Two posed source images produce a {data["compressed_latent_bytes"]:,}-byte compressed FP16 shared latent. Reloading it yields bit-identical voxel arrays and {view_count} generated views. A voxel field also runs through the same latent and both decoders.</p>')
        if 'int8_latent_bytes' in data:
            sections.append(f'<p>The same sources compress to {data["int8_latent_bytes"]:,} bytes at INT8. Reloading that archive reproduces its voxel field and generated images bit-for-bit.</p>')
        if 'int8_and_view_cache_bytes' in data:
            sections.append(f'<p>The INT8 shared code and INT4 view cache occupy {data["int8_and_view_cache_bytes"]:,} bytes together. Their reconstructed voxel field is identical after reload.</p>')
    cache_path=EXPERIMENT/f'stage-{stage}-view-cache-verification.json'
    if cache_path.exists():
        data=json.loads(cache_path.read_text())
        bits=data.get('bits',16)
        precision='FP16' if bits==16 else f'INT{bits} with per-channel scales'
        route=' The first direct-code inference used the cached view codes directly.' if data.get('view_mode')=='latents' else ''
        sections.append(f'<h2>Cached novel-view latents</h2><p>The shared latent occupies {data["shared_latent_bytes"]:,} compressed bytes. The {view_count} generated view codes occupy {data["view_cache_bytes"]:,} bytes ({data["view_code_values"]:,} values, {precision}). No generated images were saved in the first inference.{route} Reloading both caches reproduced the voxel field bit-for-bit and regenerated all {view_count} RGB images.</p>')
        if 'regenerated_webp_bytes' in data:
            sections.append(f'<p>The {view_count} regenerated lossless WebP images occupy {data["regenerated_webp_bytes"]:,} bytes on this example; raw 8-bit RGBA occupies {data["raw_rgba_uint8_bytes"]:,} bytes.</p>')
    int4_path=EXPERIMENT/f'stage-{stage}-int4-cache-verification.json'
    if int4_path.exists():
        data=json.loads(int4_path.read_text())
        sections.append(f'<p>Per-channel INT4 cache: {data["raw_bytes"]:,} bytes before container compression, {data["bytes"]:,} bytes in the saved NPZ. Reloading the same quantized codes reproduced the voxel output bit-for-bit and regenerated {data["regenerated_images"]} images.</p>')
    frozen_path=EXPERIMENT/f'stage-{stage}-source-freeze.json'
    if frozen_path.exists():
        evidence=json.loads(frozen_path.read_text())
        sections.append(f'<h2>Source-only weight verification</h2><p>{evidence["changed_tensors"]} observed-image encoder and source-fusion tensors changed. All {evidence["frozen_tensors"]} frozen tensors were verified bit-identical against the training parent, including both decoders, the shared codec and voxel encoder.</p>')
    viewer_path=EXPERIMENT/f'stage-{stage}-viewer-verification.json'
    if viewer_path.exists():
        viewer=json.loads(viewer_path.read_text())
        rows=''.join(f'<tr><th>{escape(key.replace("_"," "))}</th><td>{value["mae"]:.8g}</td><td>{value["max"]:.8g}</td></tr>' for key,value in viewer['results'].items())
        sections.append(f'<h2>Browser worker parity</h2><p>{"Passed" if viewer["passed"] else "Failed"} · {viewer["weight_bytes"]/1e6:.2f} MB FP16 browser weights. Single image, voxel round trip and {viewer.get("source_count",2)} posed sources compared against PyTorch, including the {view_count} generated RGB views.</p><table><tr><th>Route and output</th><th>Mean absolute error</th><th>Maximum error</th></tr>{rows}</table>')
        if 'node_worker_milliseconds' in viewer:
            durations=viewer['node_worker_milliseconds']
            measured=', '.join(f'{escape(route)} {value/1000:.2f} s' for route,value in durations.items())
            sections.append(f'<p>Node CPU worker elapsed time on this host: {measured}. The first single-image run includes local weight loading.</p>')
    if gate_path.exists():
        decision=json.loads(gate_path.read_text())
        checks=''.join(f'<tr><th>{escape(key.replace("_"," "))}</th><td>{"Pass" if value else "Fail"}</td></tr>' for key,value in decision['checks'].items())
        reference=f'Compact stage {decision["reference_stage"]}' if decision.get("reference_stage") else 'Accepted V3c'
        compact=json.loads((BASELINE/'provenance.json').read_text()).get('compact_model',{})
        active=f'Compact stage {compact["stage"]} ({compact["weight_bytes"]/1e6:.2f} MB)' if compact.get('quality_accepted') else 'V3c large viewer'
        outcome='Passed' if decision['passed'] else 'Retention passed. The candidate missed the material-gain threshold' if all(decision['checks'].values()) else 'Quality gate failed'
        sections.append(f'<h2>Full-orbit quality gate</h2><p>Reference: {reference}. {outcome}. Active local viewer: {escape(active)}.</p><table>{checks}</table>')
        if 'view_runtime' in decision:
            runtime=decision['view_runtime']
            sections.append(f'<p>Matched decoder timing on {escape(runtime["device"])}: {runtime["reference_views"]} views in {runtime["reference_ms"]:.2f} ms and {runtime["candidate_views"]} in {runtime["candidate_ms"]:.2f} ms.</p>')
    if prompt_path.exists():
        measured=json.loads(prompt_path.read_text())['prompts']
        prior=json.loads((BASELINE/'novel-view/provenance.json').read_text())
        reference=json.loads((BASELINE/'novel-view'/f'{prior["mode"]}-prompt-rmse.json').read_text())['prompts']
        rows=''.join(f'<tr><th>{escape(name.replace("_"," "))}</th><td>{reference[name]["mean_rmse"]:.4f}</td><td>{value["mean_rmse"]:.4f}</td></tr>' for name,value in measured.items())
        sections.append('<h2>Informational canonical and held-out prompt RMSE</h2><table><tr><th>Prompt set</th><th>Accepted V3c</th><th>Compact candidate</th></tr>'+rows+'</table>')
    block='<!-- compact-validation-start -->'+''.join(sections)+'<!-- compact-validation-end -->'
    standard=EXPERIMENT/f'stage-{stage}-standard/index.html'
    for path in (standard, DATA/'latest.html'):
        if not path.exists(): continue
        page=path.read_text()
        if path==DATA/'latest.html' and f'stage-{stage}-standard · Image' not in page: continue
        if '<!-- compact-validation-start -->' in page:
            page=re.sub(r'<!-- compact-validation-start -->.*?<!-- compact-validation-end -->',block,page,flags=re.S)
        else:
            page=page.replace('</main>',block+'</main>')
        path.write_text(page)


def compare_decoder_runtime(parent,candidate):
    from compact_latent_infer import source_tensor

    image=source_tensor(BASELINE/'novel-view/standard/input-0.webp','cuda')[None]
    models=(parent,candidate)
    codes=[model.image_code(image) for model in models]
    for model,code in zip(models,codes):
        for _ in range(5):
            model.reconstruct(code,True)
    timings=[[],[]]
    for repeat in range(20):
        for index in ((0,1) if repeat%2==0 else (1,0)):
            torch.cuda.synchronize()
            start=perf_counter()
            models[index].reconstruct(codes[index],True)
            torch.cuda.synchronize()
            timings[index].append((perf_counter()-start)*1000)
    before,after=map(median,timings)
    return dict(reference_views=parent.view_count,candidate_views=candidate.view_count,
                reference_ms=before,candidate_ms=after,speedup=1-after/before,
                device=torch.cuda.get_device_name())


@torch.inference_mode()
def gate(stage, checkpoint=None):
    path=Path(checkpoint) if checkpoint else EXPERIMENT/f'stage-{stage}.pt'
    model=ReportModel(load_compact(path)).eval()
    accepted=json.loads((BASELINE/'novel-view/provenance.json').read_text())
    parent=json.loads((BASELINE/'provenance.json').read_text())
    compact=parent.get('compact_model',{})
    reference_folder=BASELINE/'novel-view/standard'
    reference_orbit=accepted['gate']['current_orbit']
    reference_checkpoint=accepted['auxiliary']
    reference_stage=None
    if compact.get('quality_accepted') and compact['stage'] != stage:
        previous=json.loads((BASELINE/'compact/provenance.json').read_text())
        reference_stage=compact['stage']
        reference_folder=EXPERIMENT/f'stage-{reference_stage}-standard'
        reference_orbit=previous['quality_gate']['current_orbit']
        reference_checkpoint=compact['checkpoint_sha256']
    rows={}
    for cohort,factory in (('held_out',held_out_examples),('fresh',fresh_examples)):
        rows[cohort],_=evaluate(model,evaluation_examples(cohort,factory),None,cohort,'cuda')
    result=dict(summary={key:summarize(value) for key,value in rows.items()},rows=rows)
    candidate_folder=EXPERIMENT/f'stage-{stage}-standard'
    old=json.loads((reference_folder/'voxel-scores.json').read_text())
    new=json.loads((candidate_folder/'voxel-scores.json').read_text())
    samples=json.loads((candidate_folder/'examples.json').read_text())
    def average(data,method):
        return mean(row[method]['voxel_iou'] for group in data.values() for row in group.values())
    checks={}
    for method in ('Field','Image'):
        name=method.lower()
        checks[f'{name}_iou']=average(new,method)>=average(old,method)-.01
        old_color=pipeline.rendered_color_scores(reference_folder,samples,method)
        new_color=pipeline.rendered_color_scores(candidate_folder,samples,method)
        checks[f'{name}_rgb']=new_color is not None and old_color is not None and new_color[1]<=old_color[1]+.01
    decision=shape_assessment(dict(checks=checks),dict(summary=reference_orbit),result)
    if reference_stage is not None:
        # With a compact reference, preserve the requested multi-image and view
        # generation routes as well as the existing canonical quality checks.
        prior=json.loads((EXPERIMENT/f'stage-{reference_stage}-benchmark.json').read_text())['cohorts']
        current=json.loads((EXPERIMENT/f'stage-{stage}-benchmark.json').read_text())['cohorts']
        def change(cohort,route,metric):
            return current[cohort]['summary'][route][metric]-prior[cohort]['summary'][route][metric]
        decision['checks']['posed_sources']=all(change(cohort,route,'iou')>=-.01 for cohort in ('held_out','fresh') for route in ('three_real','six_real','single_noncanonical'))
        decision['checks']['fresh_field']=change('fresh','field','iou')>=-.01
        view_changes=[current[cohort]['views'][route]['silhouette_iou']-prior[cohort]['views'][route]['silhouette_iou'] for cohort in ('held_out','fresh') for route in ('image','field')]
        decision['checks']['novel_view_shape']=min(view_changes)>=-.02
        color_changes={f'{cohort}_{route}':current[cohort]['views'][route]['foreground_mae']-prior[cohort]['views'][route]['foreground_mae']
                       for cohort in ('held_out','fresh') for route in ('image','field')}
        decision['novel_foreground_rgb_changes']=color_changes
        decision['shape_gains']['novel_view_color']=min(color_changes.values())<=-.005 and max(color_changes.values())<=.01
        decision['shape_gains'].update(posed_sources=any(change(cohort,route,'iou')>=.005 for cohort in ('held_out','fresh') for route in ('three_real','six_real','single_noncanonical')),
                                       field_reconstruction=any(change(cohort,'field','iou')>=.005 for cohort in ('held_out','fresh')),
                                       fresh_single=change('fresh','single','iou')>=.005,
                                       novel_view_shape=max(view_changes)>=.005)
        reference_size = previous['latent_dim']
        candidate_size = model.model.latent_size
        decision['checks']['latent_budget'] = candidate_size <= reference_size
        decision['shape_gains']['latent_reduction'] = candidate_size <= .8 * reference_size
        decision['latent_values'] = dict(reference=reference_size,candidate=candidate_size)
        parent_views=previous.get('architecture',{}).get('candidate_views',12)
        if model.model.view_count*2<=parent_views:
            retained=EXPERIMENT/f'stage-{reference_stage}-inference.pt'
            reference=load_compact(retained)
            runtime=compare_decoder_runtime(reference,model.model)
            decision['view_runtime']=runtime
            decision['shape_gains']['view_runtime']=runtime['speedup']>=.20
        decision['material_gain']=any(decision['shape_gains'].values())
        decision['passed']=all(decision['checks'].values()) and decision['material_gain']
        decision['criterion']+=' For an accepted compact reference, preserve its latent budget, posed-source IoU, fresh field geometry and novel-view silhouette quality. A material shape gain can come from any requested reconstruction or view route. A latent at least 20% smaller also qualifies as a material gain when all retention checks pass. Halving generated views with at least 20% faster decoding on a matched benchmark also qualifies. A direct-view foreground RGB error reduction of at least 0.5 percentage points on one tested input route qualifies if the other direct-view color errors increase by at most one percentage point.'
    decision.update(checkpoint_sha256=pipeline.training.digest(path),accepted_auxiliary=accepted['auxiliary'],stage=stage,reference_checkpoint_sha256=reference_checkpoint,reference_stage=reference_stage)
    write_json(EXPERIMENT/f'stage-{stage}-gate.json',decision)
    write_json(EXPERIMENT/f'stage-{stage}-orbit.json',result)
    print('Quality gate:',decision['passed'],decision['checks'],flush=True)
    append(dict(event='diagnostic',description=f'Compact latent stage {stage} quality gate',checkpoint_sha256=decision['checkpoint_sha256'],status='Passed quality gate' if decision['passed'] else 'Retained experimental, quality gate failed',evidence=decision))
    attach_validation(stage)


@torch.inference_mode()
def prompts(stage, checkpoint=None):
    from overnight_gate import teacher, PromptPipeline
    from latent_report import bounded_embeddings
    from run_streamed_radiance_growth import scores
    from radiance_cycle.object_series import ERROR_KEY

    path=Path(checkpoint) if checkpoint else EXPERIMENT/f'stage-{stage}.pt'
    model=PromptPipeline(load_compact(path),teacher()).eval()
    corpus,text,dataset,prompt_set=pipeline.scenes.data.expanded_corpus()
    record=json.loads((BASELINE/'provenance.json').read_text())
    assert pipeline.training.digest(dataset)==record['dataset_sha256']
    inputs=json.loads((BASELINE.parent/prompt_set).read_text())
    assert inputs['objects']==[spec['name'] for spec in corpus.specs]
    held=bounded_embeddings(inputs['held_out'],pipeline.training.ROOT)
    result={}
    for name,vectors in [('canonical',text)]+[(f'held_out_{i+1}',value) for i,value in enumerate(held)]:
        measured=scores(model,corpus,vectors)
        result[name]=dict(mean_rmse=mean(row[ERROR_KEY] for row in measured.values()),objects={key:row[ERROR_KEY] for key,row in measured.items()})
        write_json(EXPERIMENT/f'stage-{stage}-prompt-rmse.json',dict(prompts=result,checkpoint_sha256=pipeline.training.digest(path),informational=True,teacher_experiment=117))
        print(name,result[name]['mean_rmse'],flush=True)
    attach_validation(stage)
    append(dict(event='diagnostic',description=f'Compact latent stage {stage} prompt evaluation',checkpoint_sha256=pipeline.training.digest(path),status='Canonical and three held-out prompt sets measured',evidence={key:value['mean_rmse'] for key,value in result.items()}))


def verify_source_freeze(stage,checkpoint=None):
    checkpoint=checkpoint or EXPERIMENT/f'stage-{stage}-inference.pt'
    recipe=json.loads((EXPERIMENT/f'stage-{stage}-recipe.json').read_text())
    if not recipe['source_only']:
        raise ValueError('The recipe must identify source-only training')
    parent=Path(recipe['warm_start']['path'])
    parent_digest=pipeline.training.digest(parent)
    if parent_digest!=recipe['warm_start']['sha256']:
        raise ValueError('The source-only parent checkpoint changed')
    before=torch.load(parent,weights_only=True,mmap=True,map_location='cpu')['state']
    after=torch.load(checkpoint,weights_only=True,mmap=True,map_location='cpu')['state']
    if before.keys()!=after.keys():
        raise ValueError('Source-only refinement changed the model structure')
    observed_prefixes=('source_weight.','source_confidence.','source_residual.',
                       'generator.encoder.','generator.source_film.','generator.world_lift.')
    changed=[name for name,value in before.items() if not torch.equal(value,after[name])]
    frozen=[name for name in before if not name.startswith(observed_prefixes)]
    if not changed or any(name in frozen for name in changed):
        raise ValueError(f'Source-only refinement changed unexpected tensors: {changed}')
    evidence=dict(checkpoint_sha256=pipeline.training.digest(checkpoint),parent_sha256=parent_digest,
                  changed_tensors=len(changed),frozen_tensors=len(frozen),changed_names=changed,passed=True)
    write_json(EXPERIMENT/f'stage-{stage}-source-freeze.json',evidence)
    print('Source-only weight verification passed:',evidence['changed_tensors'],'changed;',evidence['frozen_tensors'],'frozen',flush=True)


def verify_caches(stage, checkpoint=None):
    from tempfile import TemporaryDirectory

    import numpy as np

    from compact_latent_infer import main as infer

    checkpoint=checkpoint or EXPERIMENT/f'stage-{stage}-inference.pt'
    standard=BASELINE/'novel-view/standard'
    images=[standard/'input-0.webp',standard/'Target-0-1.webp']

    def run(output, *, source=None, latent=None, voxel=None, cache=None, save_cache=False, bits=16, omit=False, latent_bits=None):
        infer(argparse.Namespace(
            checkpoint=checkpoint, output=output, device='cuda',
            image=source, camera=[pipeline.ISO,pipeline.NOVEL[0]] if source else None,
            latent=latent, voxel=voxel, target_camera=None, latent_only_decoder=False,
            view_cache=cache, save_view_cache=save_cache, view_cache_bits=bits,
            omit_view_images=omit, view_mode='latents' if (cache or save_cache) else 'both', latent_bits=latent_bits,
        ))

    def compare_fields(before, after):
        with np.load(before/'field.npz',allow_pickle=False) as a, np.load(after/'field.npz',allow_pickle=False) as b:
            if not np.array_equal(a['rgba'],b['rgba']):
                raise ValueError('Saved latent/cache changed the reconstructed field')

    with TemporaryDirectory(prefix='compact-cache-') as temporary:
        root=Path(temporary)
        original=root/'images'
        run(original,source=images)
        restored=root/'restored'
        latent=original/'latent.npz'
        run(restored,latent=latent)
        compare_fields(original,restored)
        views=sorted(original.glob('view-*.webp'))
        if not views or any(view.read_bytes()!=(restored/view.name).read_bytes() for view in views):
            raise ValueError('Reloaded shared latent changed a generated view')
        voxel=root/'voxel'
        run(voxel,voxel=original/'field.npz')
        int8=root/'shared-int8'
        run(int8,source=images,latent_bits=8)
        int8_reloaded=root/'shared-int8-reloaded'
        run(int8_reloaded,latent=int8/'latent.npz')
        compare_fields(int8,int8_reloaded)
        if any((int8/view.name).read_bytes()!=(int8_reloaded/view.name).read_bytes() for view in views):
            raise ValueError('Reloaded INT8 shared latent changed a generated view')
        case=dict(compressed_latent_bytes=latent.stat().st_size,view_count=len(views),
                  int8_latent_bytes=(int8/'latent.npz').stat().st_size,
                  checkpoint_sha256=pipeline.training.digest(checkpoint),passed=True)
        write_json(EXPERIMENT/f'stage-{stage}-latent-reuse-verification.json',case)
        for bits in (16,4):
            cached=root/f'saved-{bits}'
            run(cached,latent=latent,save_cache=True,bits=bits,omit=True)
            cache=cached/'view-latents.npz'
            if any(cached.glob('view-*.webp')):
                raise ValueError('Code-only cache generated output images unexpectedly')
            replay=root/f'replay-{bits}'
            run(replay,latent=latent,cache=cache)
            compare_fields(cached,replay)
            regenerated=sorted(replay.glob('view-*.webp'))
            if len(regenerated)!=len(views):
                raise ValueError('View-cache replay regenerated the wrong number of views')
            with np.load(cache,allow_pickle=False) as data:
                raw_bytes=data['view_codes'].nbytes
                if 'scale' in data:
                    raw_bytes+=data['scale'].nbytes
            if bits==4:
                write_json(EXPERIMENT/f'stage-{stage}-int4-cache-verification.json',
                           dict(bits=bits,raw_bytes=raw_bytes,bytes=cache.stat().st_size,
                                regenerated_images=len(regenerated),passed=True))
            else:
                write_json(EXPERIMENT/f'stage-{stage}-view-cache-verification.json',
                           dict(bits=bits,view_cache_bytes=cache.stat().st_size,
                                shared_latent_bytes=latent.stat().st_size,view_code_values=len(views)*1024,
                                view_mode='latents',regenerated_webp_bytes=sum(view.stat().st_size for view in regenerated),
                                raw_rgba_uint8_bytes=len(views)*64**2*4,passed=True))
        combined=root/'int8-shared-int4-views'
        run(combined,latent=int8/'latent.npz',save_cache=True,bits=4,omit=True)
        replay=root/'replayed-combined'
        run(replay,latent=combined/'latent.npz',cache=combined/'view-latents.npz')
        compare_fields(combined,replay)
        case['int8_and_view_cache_bytes']=sum((combined/name).stat().st_size for name in ('latent.npz','view-latents.npz'))
        write_json(EXPERIMENT/f'stage-{stage}-latent-reuse-verification.json',case)
    attach_validation(stage)
    print('Compact latent/cache roundtrips passed:',case,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',type=int,choices=range(1,31))
    parser.add_argument('action',choices=('gate','prompts','cache','source-freeze'))
    parser.add_argument('--checkpoint',type=Path)
    args=parser.parse_args();torch.set_num_threads(2)
    {'gate':gate,'prompts':prompts,'cache':verify_caches,'source-freeze':verify_source_freeze}[args.action](args.stage,args.checkpoint)
