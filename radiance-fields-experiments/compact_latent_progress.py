"""Record a completed compact experiment and attach a small visual progress summary."""

import argparse
import base64
from datetime import datetime
from html import escape
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time

from PIL import Image

from compact_latent import EXPERIMENT, export_compact
from novel_view import BASELINE, DATA, pipeline, write_json

TASK = EXPERIMENT.parents[3] / '.moontasks' / '3d-latents-820e51da-3ab9-413b-b4e7-d3aefe47b707'


def export(stage):
    checkpoint = EXPERIMENT / f'stage-{stage}.pt'
    output = EXPERIMENT / f'stage-{stage}-inference.pt'
    export_compact(checkpoint, output)
    print(f'{output.name}: {output.stat().st_size:,} bytes', flush=True)


def thumbnail(paths, max_width=420):
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert('RGB'))
    panel = Image.new('RGB', (max(image.width for image in images), sum(image.height for image in images)))
    y = 0
    for image in images:
        panel.paste(image, (0, y))
        y += image.height
    if panel.width > max_width:
        panel.thumbnail((max_width, panel.height * max_width // panel.width), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    panel.save(buffer, format='WEBP', quality=83)
    return 'data:image/webp;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')



def write_html(path,html):
    # Keep an attached page readable while a new version is generated.
    with NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,prefix=f'.{path.stem}-',delete=False) as pending:
        pending.write(html)
        os.fchmod(pending.fileno(),path.stat().st_mode & 0o777 if path.exists() else 0o644)
    Path(pending.name).replace(path)

def window_file():
    path = EXPERIMENT / 'latent-window.json'
    return path if path.exists() else EXPERIMENT / 'improvement-window.json'


def summary():
    window=json.loads(window_file().read_text())
    active=json.loads((BASELINE/'provenance.json').read_text()).get('compact_model',{})
    baseline=window.get('baseline_stage',3)
    entries=[(baseline,'Starting checkpoint',EXPERIMENT/f'stage-{baseline}-benchmark.json')]
    for trial in window['experiments']:
        n=trial['stage']
        benchmark=EXPERIMENT/f'stage-{n}-benchmark.json'
        if benchmark.exists():
            if active.get('stage')==n:
                label='Active viewer'
            elif trial.get('quality_accepted'):
                label='Previously accepted'
            else:
                label=trial.get('status','evaluated').capitalize()
            entries.append((n,label,benchmark))
        else:
            snapshots=sorted(EXPERIMENT.glob(f'stage-{n}-step-*-benchmark.json'),key=lambda p:int(p.name.split('-')[3]))
            if snapshots:
                step=int(snapshots[-1].name.split('-')[3])
                entries.append((n,f'Interim {step:,} steps',snapshots[-1]))
    rows=[]
    for n,label,path in entries:
        data=json.loads(path.read_text())
        cohorts=data['cohorts']
        values_count=data.get('latent_values',67584)
        values=[]
        for cohort in ('held_out','fresh'):
            for route in ('single','six_real','field'):
                value=cohorts[cohort]['summary'].get(route)
                values.append(f'<td>{value["iou"]:.2%}</td>' if value else '<td>—</td>')
        rows.append(f'<tr><th>{n}</th><td>{escape(label)}</td><td>{values_count:,}</td><td>{data.get("view_count",12)}</td>{"".join(values)}</tr>')
    active_text='V3c large viewer'
    view_count=12
    bars=''
    if active.get('quality_accepted'):
        active_text=f'Compact stage {active["stage"]} · {active["weight_bytes"]/1e6:.2f} MB FP16'
        benchmark=json.loads((EXPERIMENT/f'stage-{active["stage"]}-benchmark.json').read_text())
        view_count=benchmark.get("view_count",12)
        metrics=benchmark['cohorts']['held_out']['summary']
        bars=''.join(f'<div style="display:grid;grid-template-columns:145px 1fr 70px;align-items:center;gap:10px;margin:.4rem 0"><span>{label}</span><div style="background:#e4eeea;border-radius:4px;height:12px"><div style="height:100%;width:{metrics[route]["iou"]*100:.2f}%;background:#146b58;border-radius:4px"></div></div><strong>{metrics[route]["iou"]:.2%}</strong></div>' for route,label in (('single','One real image'),('six_real','Six real images'),('field','Voxel input')))
    current=window.get('current_stage')
    trial=next((value for value in window['experiments'] if value['stage']==current),{})
    training=EXPERIMENT/f'stage-{current}-training.json'
    status=f'Stage {current}: {trial.get("status","in progress")}.'
    if trial.get('status')=='training' and training.exists():
        saved=json.loads(training.read_text())
        status=f'Stage {current} training · {saved["steps_completed"]:,} / {trial["steps"]:,} steps at last saved checkpoint.'
    if window.get('status')=='complete': status='Research window complete.'
    elif window.get('status')=='final_validation': status='Training and evaluation complete. Final report and viewer validation are in progress.'
    start=datetime.fromisoformat(window['started_at']).strftime('%H:%M')
    end=datetime.fromisoformat(window['deadline']).strftime('%H:%M')
    title=window.get('title','Compact model improvement window')
    block=f'<!-- compact-window-summary-start --><section class="summary"><h2>{escape(title)} · {start}–{end}</h2><p><strong>Active local viewer:</strong> {escape(active_text)}</p><p>{escape(status)} Active checkpoint uses {view_count} generated views and a shared image/voxel latent. Original combined viewer: 630 MB.</p>{bars}<div class="scroll"><table><thead><tr><th>Stage</th><th>Status</th><th>Latent values</th><th>Generated views</th><th colspan="3">Held-out voxel IoU</th><th colspan="3">Fresh voxel IoU</th></tr><tr><th></th><th></th><th></th><th></th><th>Single</th><th>Six real</th><th>Field</th><th>Single</th><th>Six real</th><th>Field</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div><p class="muted">Full standard reports, source-camera sweeps and real-photo demonstrations are attached in Files. Interim checkpoints are explicitly labeled.</p></section><!-- compact-window-summary-end -->'
    page=TASK/'update.html'
    html=page.read_text()
    pattern=r'<!-- compact-window-summary-start -->.*?<!-- compact-window-summary-end -->'
    html=re.sub(pattern,lambda _:block,html,flags=re.S) if re.search(pattern,html,re.S) else html.replace('<main>','<main>'+block,1)
    snapshots=sorted(EXPERIMENT.glob(f'stage-{current}-step-*-benchmark.json'),key=lambda p:int(p.name.split('-')[3]))
    marker=r'<!-- compact-interim-visual-start -->.*?<!-- compact-interim-visual-end -->'
    html=re.sub(marker,'',html,flags=re.S)
    if trial.get('status')=='training' and snapshots:
        tag=snapshots[-1].name.removesuffix('-benchmark.json')
        rows=[]
        for cohort in ('held_out','fresh'):
            source=EXPERIMENT/f'stage-{baseline}-{cohort}-2-voxel.webp'
            candidate=EXPERIMENT/f'{tag}-{cohort}-2-voxel.webp'
            rows.append(f'<figure style="flex:1;min-width:250px;max-width:380px"><img loading="lazy" style="width:100%" src="{thumbnail([source,candidate])}" alt="Baseline and interim reconstruction"><figcaption>{cohort.replace("_"," ")} · stage {baseline} above {tag}. Columns: source, target, one image, three images, voxel input, shared latent only.</figcaption></figure>')
        novel=[EXPERIMENT/f'{tag}-fresh-0-views.webp']
        caption='Fresh scene at fixed cameras. Target, image latent and voxel latent.'
        recipe_path=EXPERIMENT/f'stage-{current}-recipe.json'
        if recipe_path.exists():
            recipe=json.loads(recipe_path.read_text())
            warm_start=recipe.get('warm_start') or {}
            parent=Path(warm_start.get('path','')).stem.removesuffix('-inference')
            comparison=EXPERIMENT/f'{parent}-fresh-0-views.webp'
            if comparison.exists():
                novel.insert(0,comparison)
                caption=f'Fresh scene at fixed test cameras. {parent} above {tag}. Each model shows target, image latent and voxel latent.'
        uri=thumbnail(novel,320)
        interim_html=('<!-- compact-interim-visual-start --><section><h2>Training snapshot</h2>'
                      '<div style="display:flex;flex-wrap:wrap">'+''.join(rows)
                      +f'<figure style="max-width:320px"><img loading="lazy" style="width:100%" src="{uri}" alt="Interim predicted novel views"><figcaption>{escape(caption)}</figcaption></figure>'
                      +'</div></section><!-- compact-interim-visual-end -->')
        html=html.replace('<!-- compact-window-summary-end -->','<!-- compact-window-summary-end -->'+interim_html,1)
    pair_pattern=r'<!-- compact-paired-start -->.*?<!-- compact-paired-end -->'
    html=re.sub(pair_pattern,'',html,flags=re.S)
    paired=window.get('paired_trials',[])
    if isinstance(paired,dict):
        paired=[paired]
    for pair in [*paired,*window.get('extra_paired_trials',[])]:
        section=paired_comparison(pair)
        html=html.replace('</main>',section+'</main>',1)
    write_html(page,html)


def paired_comparison(pair):
    left,right=pair['stages']
    tags=[f'stage-{stage}' for stage in (left,right)]
    if not all((EXPERIMENT/f'{tag}-benchmark.json').exists() for tag in tags):
        def available(stage):
            return {int(path.name.split('-')[3]) for path in EXPERIMENT.glob(f'stage-{stage}-step-*-benchmark.json')}
        matched=available(left)&available(right)
        if not matched:
            return ''
        tags=[f'{tag}-step-{max(matched)}' for tag in tags]
    reports=[json.loads((EXPERIMENT/f'{tag}-benchmark.json').read_text()) for tag in tags]
    rows=[]
    panels=[]
    names=pair['labels']
    for cohort in ('held_out','fresh'):
        label=cohort.replace('_',' ')
        for route,source in (('single','One image'),('six_real','Six images'),('field','Voxel input')):
            before,after=[doc['cohorts'][cohort]['summary'][route]['iou'] for doc in reports]
            rows.append(f'<tr><th>{label}</th><td>{source}</td><td>{before:.2%}</td><td>{after:.2%}</td><td>{(after-before)*100:+.2f}</td></tr>')
        path=[EXPERIMENT/f'{tag}-{cohort}-2-voxel.webp' for tag in tags]
        panels.append(f'<figure style="max-width:420px;flex:1"><img loading="lazy" style="width:100%" src="{thumbnail(path)}" alt="Matched spatial codec comparison"><figcaption>{label} · {escape(names[0])} above {escape(names[1])}. Source, target, one image, three images, voxel input, shared latent only.</figcaption></figure>')
    return (f'<!-- compact-paired-start --><section><h2>{escape(pair["title"])}</h2>'
            f'<p>{escape(tags[0])} and {escape(tags[1])} share a training parent, sampling seed and {reports[0]["latent_values"]:,} latent values.</p>'
            f'<div class="scroll"><table><tr><th>Cohort</th><th>Input</th><th>{escape(names[0])} voxel IoU</th>'
            f'<th>{escape(names[1])} voxel IoU</th><th>Change, pp</th></tr>{"".join(rows)}</table></div>'
            '<div style="display:flex;flex-wrap:wrap">'+''.join(panels)+'</div></section><!-- compact-paired-end -->')


def update(stage):
    recipe = json.loads((EXPERIMENT / f'stage-{stage}-recipe.json').read_text())
    benchmark = json.loads((EXPERIMENT / f'stage-{stage}-benchmark.json').read_text())
    reference_stage = json.loads(window_file().read_text()).get('baseline_stage',3)
    reference = json.loads((EXPERIMENT / f'stage-{reference_stage}-benchmark.json').read_text())
    checkpoint = EXPERIMENT / f'stage-{stage}-inference.pt'
    report = EXPERIMENT / f'stage-{stage}-standard' / 'index.html'
    gate_path = EXPERIMENT / f'stage-{stage}-gate.json'
    gate = json.loads(gate_path.read_text()) if gate_path.exists() else None
    accepted = json.loads((BASELINE/'provenance.json').read_text()).get('compact_model',{})
    promoted = accepted.get('quality_accepted',False) and accepted.get('stage')==stage and accepted.get('checkpoint_sha256')==pipeline.training.digest(checkpoint)
    prompt_path = EXPERIMENT / f'stage-{stage}-prompt-rmse.json'
    prompts = json.loads(prompt_path.read_text())['prompts'] if prompt_path.exists() else {}
    rows = []
    for cohort in ('held_out', 'fresh'):
        for route in benchmark['cohorts'][cohort]['summary']:
            before = reference['cohorts'][cohort]['summary'].get(route)
            after = benchmark['cohorts'][cohort]['summary'][route]
            cells = ''.join(f'<td>{after[key]:.2%}</td><td>{format((after[key]-before[key])*100, "+.2f") if before else "—"}</td>' for key in ('iou', 'orbit_iou', 'orbit_rgb_mae'))
            rows.append(f'<tr><td>{escape(cohort.replace("_", " "))}</td><td>{escape(route.replace("_", " "))}</td>{cells}</tr>')
    figures = []
    for cohort in ('held_out', 'fresh'):
        name = cohort.replace('_', ' ')
        panels = [EXPERIMENT / f'stage-{n}-{cohort}-2-voxel.webp' for n in (reference_stage, stage)]
        figures.append(f'<figure style="max-width:420px;flex:1"><img loading="lazy" style="width:100%;image-rendering:pixelated" src="{thumbnail(panels)}" alt="{name} voxel result before and after"><figcaption>{name} object · starting stage {reference_stage} (top), stage {stage} (bottom). Columns: input, target, single image, three real images, voxel input, no generated views.</figcaption></figure>')
    novel = EXPERIMENT / f'stage-{stage}-fresh-0-views.webp'
    figures.append(f'<figure style="max-width:300px;flex:1"><img loading="lazy" style="width:100%" src="{thumbnail([novel], 300)}" alt="Twelve novel views"><figcaption>Fresh object · target, image latent and voxel latent in three pairs of rows, twelve cameras each.</figcaption></figure>')
    cache_panel=EXPERIMENT/f'stage-{stage}-fresh-2-cache-voxels.webp'
    if cache_panel.exists():
        figures.append(f'<figure style="max-width:520px;flex:1"><img loading="lazy" style="width:100%" src="{thumbnail([cache_panel],520)}" alt="Direct view-latent fusion and quantized cache comparisons"><figcaption>Fresh object: source, target, images + view codes, images only, view codes only, FP16 cache, INT8 cache, INT4 cache.</figcaption></figure>')
    if gate is None:
        status = 'Full-orbit quality evaluation is pending.'
    elif gate['passed']:
        status = 'Quality gate passed and compact viewer promoted locally.' if promoted else 'Quality gate passed. Viewer integration and parity verification are pending.'
    else:
        failed = ', '.join(key.replace('_', ' ') for key, value in gate['checks'].items() if not value)
        status = f'Quality checks missed: {failed}.' if failed else 'Retention checks passed. The candidate missed the material-gain threshold.'
    prompt_values = ", ".join(format(value["mean_rmse"], ".4f") for value in prompts.values())
    prompt_text = f" Four prompt-set RMSEs: {prompt_values}." if len(prompts) == 4 else " Prompt evaluation pending."
    block = (f'<!-- compact-stage-{stage}-start --><section><h2>Compact model stage {stage}</h2>'
             f'<p>{escape(recipe.get("continuation") or "Shared latent training")}. {recipe["step_budget"]:,} steps, {checkpoint.stat().st_size/1e6:.2f} MB FP16, {benchmark.get("latent_values",67584):,} latent values, {benchmark.get("view_count",12)} generated decoder views. {escape(status+prompt_text)}</p>'
             f'<p>Change in percentage points relative to the starting stage {reference_stage} model.</p>'
             '<div style="overflow-x:auto"><table><thead><tr><th>Cohort</th><th>Input</th><th>Voxel IoU ↑</th><th>Δ pp</th><th>Orbit IoU ↑</th><th>Δ pp</th><th>Orbit RGB error ↓</th><th>Δ pp</th></tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div>'
             '<div style="display:flex;flex-wrap:wrap;gap:1rem">' + ''.join(figures) + '</div>'
             f'<p>Full standard report attached in MoonTask Files: stage-{stage}-standard/index.html.</p></section><!-- compact-stage-{stage}-end -->')
    page = TASK / 'update.html'
    html = page.read_text()
    pattern = rf'<!-- compact-stage-{stage}-start -->.*?<!-- compact-stage-{stage}-end -->'
    write_html(page,re.sub(pattern, lambda _: block, html, flags=re.S) if re.search(pattern, html, re.S) else html.replace('</main>', block+'</main>', 1))
    attachments = TASK / 'file_attachments.txt'
    if str(report) not in attachments.read_text().splitlines():
        with attachments.open('a') as stream:
            stream.write(str(report)+'\n')
    window_path = window_file()
    window = json.loads(window_path.read_text())
    entry = dict(stage=stage, description=recipe.get('continuation'), steps=recipe['step_budget'], rate=recipe['rate'], checkpoint=checkpoint.name,
                 checkpoint_sha256=pipeline.training.digest(checkpoint), checkpoint_bytes=checkpoint.stat().st_size, status='evaluated',
                 quality_accepted=promoted, gate_passed=gate['passed'] if gate else None,
                 held_out=benchmark['cohorts']['held_out']['summary'], fresh=benchmark['cohorts']['fresh']['summary'], prompt_cohorts=len(prompts))
    window['experiments'] = sorted([value for value in window['experiments'] if value['stage'] != stage] + [entry],key=lambda value:value['stage'])
    entry.update(new_training_steps=recipe.get('new_training_steps',recipe['step_budget']),
                 snapshot_source=recipe.get('snapshot_source'),
                 latent_values=benchmark.get("latent_values",67584), view_count=benchmark.get("view_count",12),
                 view_layout=benchmark.get("view_layout","rings"))
    window['current_stage'] = max(window.get('current_stage',stage),stage)
    write_json(window_path, window)
    summary()
    print(f'Updated visual MoonTask report for stage {stage}', flush=True)


def finalize(stage, wait=False):
    """Run the standard evaluation and promote only fully verified candidates."""
    recipe_path=EXPERIMENT/f'stage-{stage}-recipe.json'
    training_path=EXPERIMENT/f'stage-{stage}-training.json'
    checkpoint=EXPERIMENT/f'stage-{stage}-inference.pt'
    files=Path(__file__).resolve().parent

    def read(path):
        return json.loads(path.read_text())

    def run(script,*arguments):
        print(f'Finalizing stage {stage}: {script} {arguments}',flush=True)
        environment=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',MPLCONFIGDIR='/tmp/mpl-compact')
        subprocess.run([sys.executable,str(files/script),str(stage),*map(str,arguments)],env=environment,check=True)

    def training_complete():
        if not recipe_path.exists() or not training_path.exists():
            return False
        recipe=read(recipe_path)
        return ('final_learning_rate' in recipe or recipe.get('snapshot_source')) and read(training_path)['steps_completed']==recipe['step_budget']

    if wait:
        while not training_complete():
            deadline=datetime.fromisoformat(read(window_file())['deadline']).timestamp()
            if time.time()>=deadline:
                raise TimeoutError(f'Stage {stage} training did not complete within the research window')
            time.sleep(20)
    elif not training_complete():
        raise ValueError(f'Stage {stage} training checkpoint is incomplete')

    recipe=read(recipe_path)
    if recipe.get('snapshot_source'):
        if pipeline.training.digest(checkpoint)!=recipe['snapshot_source']['sha256']:
            raise ValueError('The retained snapshot changed before evaluation')
    else:
        export(stage)
    if recipe.get('source_only'):
        run('compact_latent_validate.py','source-freeze','--checkpoint',checkpoint)
    run('compact_latent_eval.py','--checkpoint',checkpoint)
    run('compact_latent_validate.py','gate','--checkpoint',checkpoint)
    run('compact_latent_validate.py','prompts','--checkpoint',checkpoint)
    run('compact_latent_validate.py','cache','--checkpoint',checkpoint)
    gate=read(EXPERIMENT/f'stage-{stage}-gate.json')
    if gate['passed']:
        run('check_compact_latent_viewer.py','--checkpoint',checkpoint)
        run('check_compact_latent_viewer.py','--promote')
        from compact_latent_validate import attach_validation
        attach_validation(stage)
    update(stage)


def evaluate_snapshot(stage,source_stage,step):
    tag=f'stage-{source_stage}-step-{step}'
    evidence=json.loads((EXPERIMENT/f'{tag}-benchmark.json').read_text())
    source=EXPERIMENT/f'{tag}-inference.pt'
    checkpoint=EXPERIMENT/f'stage-{stage}-inference.pt'
    if checkpoint.exists() or not source.is_file() or pipeline.training.digest(source)!=evidence['checkpoint_sha256']:
        raise ValueError("Choose an unused stage and an unchanged retained FP16 snapshot")
    recipe=json.loads((EXPERIMENT/f'stage-{source_stage}-recipe.json').read_text())
    training=json.loads((EXPERIMENT/f'stage-{source_stage}-training.json').read_text())
    snapshot=dict(stage=source_stage,step=step,checkpoint=source.name,sha256=evidence['checkpoint_sha256'])
    recipe.update(stage=stage,step_budget=step,new_training_steps=0,snapshot_source=snapshot,
                  continuation=f'Re-evaluate the retained stage {source_stage} snapshot at {step:,} steps. '+recipe['continuation'])
    recipe.pop('final_learning_rate',None)
    recipe.pop('stopped_at_deadline',None)
    history=[item for item in training['history'] if item['step']<=step]
    if not history or history[-1]['step']!=step:
        raise ValueError('No matching training history for the retained snapshot')
    os.link(source,checkpoint)
    write_json(EXPERIMENT/f'stage-{stage}-recipe.json',recipe)
    write_json(EXPERIMENT/f'stage-{stage}-training.json',dict(recipe,steps_completed=step,history=history))
    window=json.loads(window_file().read_text())
    window['current_stage']=stage
    window['experiments'].append(dict(stage=stage,description=recipe['continuation'],steps=step,
                                      new_training_steps=0,status='evaluating',snapshot_source=snapshot))
    write_json(window_file(),window)
    summary()
    finalize(stage)



def final_findings_html(stage):
    sections=[]
    verified=EXPERIMENT/'final-live-viewer-verification.json'
    if verified.exists():
        proof=json.loads(verified.read_text())
        if proof['stage']==stage and proof['passed']:
            sections.append(f'<h3>Local viewer checkpoint verification</h3><p>One FP16 weights file, {proof["binary_weight_bytes"]:,} bytes. '
                            f'All {proof["tensors"]} serialized tensors matched the accepted checkpoint byte-for-byte. '
                            f'The local manifest selects {proof["latent_values"]:,} latent values and {proof["decoder_views"]} generated decoder views.</p>')

    photos=EXPERIMENT/'final-external-photo-worker-parity.json'
    if photos.exists():
        measured=json.loads(photos.read_text())
        if measured['stage']==stage and measured['passed']:
            maximum=max(score['max'] for values in measured['results'].values() for score in values.values())
            sections.append(f'<p>The actual viewer worker and PyTorch also matched on the telephone and teapot photographs, with maximum absolute error {maximum:.2g} across the shared code, voxel field and generated RGB views.</p>')

    multi=EXPERIMENT/'final-twelve-source-worker-parity.json'
    if multi.exists():
        measured=json.loads(multi.read_text())
        if measured['stage']==stage and measured['passed']:
            maximum=max(score['max'] for score in measured['results'].values())
            sections.append(f'<p>The actual viewer worker also reproduced PyTorch outputs with {measured["source_count"]} posed source images. The largest absolute code, voxel or view discrepancy was {maximum:.2g}.</p>')

    runtime=EXPERIMENT/'final-runtime-comparison.json'
    if runtime.exists():
        measured=json.loads(runtime.read_text())
        if measured['candidate_stage']==stage:
            rows=[]
            reference_key=f'stage{measured["reference_stage"]}_ms'
            candidate_key=f'stage{measured["candidate_stage"]}_ms'
            for case,details in measured['cases'].items():
                for mode,score in details.items():
                    rows.append(f'<tr><th>{escape(case)}</th><td>{escape(mode.replace("_"," "))}</td><td>{score[reference_key]:.2f}</td><td>{score[candidate_key]:.2f}</td></tr>')
            sections.append(f'<h3>Matched decoder runtime</h3><p>{escape(measured["device"])} in float32. Medians of 25 alternating, synchronized measurements on each model after encoding the shared latent, with no other model training active.</p>'
                            '<table><tr><th>Source</th><th>Route</th><th>Starting, ms</th><th>Final, ms</th></tr>'+''.join(rows)+'</table>')

    paired=EXPERIMENT/'final-paired-comparison.json'
    if paired.exists():
        measured=json.loads(paired.read_text())
        if measured['candidate_stage']==stage:
            rows=[]
            for cohort,values in measured['cohorts'].items():
                for route,score in values['routes'].items():
                    low,high=score['bootstrap_95_pp']
                    rows.append(f'<tr><th>{escape(cohort.replace("_"," "))} ({values["scenes"]} scenes)</th><td>{escape(route.replace("_"," "))}</td><td>{score["delta_pp"]:+.2f}</td><td>{low:+.2f} to {high:+.2f}</td></tr>')
            sections.append('<h3>Matched-scene change from the starting model</h3><p>Voxel IoU changes in percentage points. Intervals are the 2.5th and 97.5th percentiles of 4,000 paired scene-level bootstrap draws.</p>'
                            '<table><tr><th>Cohort</th><th>Input</th><th>Change, pp</th><th>Scene bootstrap interval, pp</th></tr>'
                            +''.join(rows)+'</table>')

    def sweep_table(path,title,context):
        if not path.exists():
            return ''
        measured=json.loads(path.read_text())
        rows=[]
        for name,*_ in measured['variants']:
            values=[measured['cohorts'][cohort]['summary'][route][name]['iou']
                    for cohort in ('held_out','fresh') for route in ('one image','six images')]
            rows.append(f'<tr><th>{escape(name)}</th>{"".join(f"<td>{value:.2%}</td>" for value in values)}</tr>')
        return (f'<h3>{escape(title)}</h3><p>{escape(context)}</p><div class="scroll"><table><tr><th>Configuration</th>'
                '<th>Held-out, one</th><th>Held-out, six</th><th>Fresh, one</th><th>Fresh, six</th></tr>'
                +''.join(rows)+'</table></div>')

    sections.append(sweep_table(EXPERIMENT/f'view-sweep-stage-{stage}-final.json',
                                'Camera layout and generated-view count',
                                'Matched voxel IoU using the final accepted weights, across different layouts, counts and RGB/code routing.'))
    sections.append(sweep_table(EXPERIMENT/f'large-fusion-stage-{stage}.json',
                                'Larger-model combination',
                                'Matched voxel IoU. The compact model accepts one or six observed images. The larger V3c model sees the first one. The optional paired routes also load the larger checkpoint.'))

    storage=EXPERIMENT/f'shared-storage-stage-{stage}.json'
    if storage.exists():
        measured=json.loads(storage.read_text())
        rows=[]
        for route,precision in measured['cohorts']['fresh']['summary'].items():
            for bits,value in precision.items():
                rows.append(f'<tr><th>{escape(route)}</th><td>{bits}</td><td>{value["compressed"]:,.0f}</td>'
                            f'<td>{value["iou"]:.2%}</td><td>{value["silhouette_iou"]:.2%}</td></tr>')
        sections.append('<h3>Shared-latent archive precision</h3><p>Mean compressed array and scale storage and reconstruction scores on the fresh cohort. '
                        'The standalone inference path supports FP16 and INT8 shared latents.</p>'
                        '<table><tr><th>Input</th><th>Bits</th><th>Mean NPZ bytes</th><th>Voxel IoU</th><th>Novel silhouette IoU</th></tr>'
                        +''.join(rows)+'</table>')

    source_sweep=EXPERIMENT/f'source-count-stage-{stage}.json'
    if source_sweep.exists():
        measured=json.loads(source_sweep.read_text())
        rows=[]
        for label,cameras in measured['configurations']:
            cells=[]
            for cohort in ('held_out','fresh'):
                metrics=measured['cohorts'][cohort]['summary'][label]
                cells.extend(f'<td>{value:.2%}</td>' for value in (metrics['voxel']['iou'],metrics['voxel']['orbit_iou'],metrics['novel']['silhouette_iou']))
            rows.append(f'<tr><th>{escape(label)}</th>{"".join(cells)}<td>{measured["median_end_to_end_ms"][label]:.2f}</td></tr>')
        figures=[]
        for key,caption in (('sources','Twelve wide-spaced observed images'),('reconstruction','Source, target, and reconstructions in the table order')):
            uri=thumbnail([EXPERIMENT/f'source-count-stage-{stage}-fresh-{key}.webp'],560)
            figures.append(f'<figure style="max-width:560px"><img loading="lazy" style="width:100%" src="{uri}" alt="{escape(caption)}"><figcaption>{escape(caption)}.</figcaption></figure>')
        sections.append(f'<h3>Observed-source count and arrangement</h3><p>The shared latent remains {measured["latent_values"]:,} values and the decoder uses {measured["decoder_views"]} generated views. Extra input images are rendered from known target geometry at recorded poses.</p>'
                        '<div class="scroll"><table><tr><th rowspan="2">Input sources</th><th colspan="3">Held-out</th><th colspan="3">Fresh</th><th rowspan="2">GPU ms</th></tr>'
                        '<tr><th>Voxel IoU</th><th>Orbit IoU</th><th>Novel silhouette IoU</th><th>Voxel IoU</th><th>Orbit IoU</th><th>Novel silhouette IoU</th></tr>'
                        +''.join(rows)+'</table></div><p>GPU timing includes source encoding and voxel reconstruction on the same representative scene.</p>'
                        +''.join(figures))

    confirmation=EXPERIMENT/'compact-final-confirmation.json'
    if confirmation.exists():
        measured=json.loads(confirmation.read_text())
        rows=[]
        for name,summary_values in measured['summaries'].items():
            values=[summary_values[route]['voxel']['iou'] for route in ('one image','three images','voxel input')]
            field_view=summary_values['voxel input']['novel']['silhouette_iou']
            rows.append(f'<tr><th>{escape(name)}</th>{"".join(f"<td>{score:.2%}</td>" for score in values)}<td>{field_view:.2%}</td></tr>')
        sample=next((row for row in measured['rows'] if row['comparison']),None)
        figure=''
        if sample is not None:
            uri=thumbnail([EXPERIMENT/sample['comparison']],500)
            stages=', '.join(str(item['stage']) for item in measured['checkpoints'])
            figure=f'<figure style="max-width:500px"><img loading="lazy" style="width:100%" src="{uri}" alt="Novel views on a new procedural object"><figcaption>{escape(sample["name"])} · target followed by stages {escape(stages)}.</figcaption></figure>'
        sections.append('<h3>Independent procedural confirmation</h3><p>Twelve newly generated objects evaluated after checkpoint selection. '
                        'The same observed poses and output cameras were used for each checkpoint.</p>'
                        '<table><tr><th>Stage</th><th>Single-image voxel IoU</th><th>Three-image voxel IoU</th><th>Voxel-input IoU</th><th>Voxel-input novel silhouette IoU</th></tr>'
                        +''.join(rows)+'</table>'+figure+
                        '<p>The full compact-final-confirmation.html report is attached in MoonTask Files.</p>')
    return ''.join(sections)

def finish_window(stage,complete=True):
    window= json.loads(window_file().read_text())
    active=json.loads((BASELINE/'provenance.json').read_text())['compact_model']
    checkpoint=EXPERIMENT/f'stage-{stage}-inference.pt'
    if active['stage']!=stage or not active['quality_accepted'] or pipeline.training.digest(checkpoint)!=active['checkpoint_sha256']:
        raise ValueError('The final report must use the verified local viewer checkpoint')
    baseline=window['baseline_stage']
    evaluations=[entry for entry in window['experiments'] if entry['status']=='evaluated']
    rows=[]
    planned=[{'stage':baseline},*evaluations]
    for item in planned:
        number=item['stage']
        benchmark=json.loads((EXPERIMENT/f'stage-{number}-benchmark.json').read_text())
        status='Starting checkpoint' if number==baseline else 'Active viewer' if number==stage else 'Accepted earlier' if item.get('quality_accepted') else 'Experimental'
        values=benchmark.get('latent_values',67584)
        count=benchmark.get('view_count',12)
        scores=''.join(f'<td>{benchmark["cohorts"][cohort]["summary"][route]["iou"]:.2%}</td>'
                       for cohort in ('held_out','fresh') for route in ('single','six_real','field'))
        rows.append(f'<tr><th>{number}</th><td>{status}</td><td>{values:,}</td><td>{count}</td>{scores}</tr>')
    figures=[]
    for cohort in ('held_out','fresh'):
        files=[EXPERIMENT/f'stage-{number}-{cohort}-2-voxel.webp' for number in (baseline,stage)]
        figures.append(f'<figure style="max-width:470px;flex:1"><img loading="lazy" style="width:100%" src="{thumbnail(files)}" alt="Starting and final reconstruction">'
                       f'<figcaption>{cohort.replace("_"," ")} · starting stage {baseline} above stage {stage}. Source, target, one image, three images, voxel input, shared latent only.</figcaption></figure>')
    training_steps=sum(item.get('new_training_steps',json.loads((EXPERIMENT/f'stage-{item["stage"]}-training.json').read_text())['steps_completed'])
                       for item in evaluations)
    window.update(final_stage=stage,final_checkpoint_sha256=active['checkpoint_sha256'],
                  total_training_steps=training_steps,completed_trials=len(evaluations))
    if complete:
        window.update(status='complete',completed_at=datetime.now().astimezone().isoformat())
    else:
        window['status']='final_validation'
    section=(f'<!-- compact-window-result-start --><section><h2>Eight-hour research results</h2>'
             f'<p>{len(evaluations)} evaluated experiments, {training_steps:,} new training steps. The local viewer uses stage {stage}, '
             f'one {active["weight_bytes"]/1e6:.2f} MB FP16 checkpoint and {active["latent_values"]:,} shared latent values.</p>'
             '<div class="scroll"><table><tr><th>Stage</th><th>Status</th><th>Latent values</th><th>Decoder views</th>'
             '<th colspan="3">Held-out voxel IoU</th><th colspan="3">Fresh voxel IoU</th></tr>'
             '<tr><th></th><th></th><th></th><th></th><th>Single</th><th>Six real</th><th>Field</th><th>Single</th><th>Six real</th><th>Field</th></tr>'
             +''.join(rows)+'</table></div><div style="display:flex;flex-wrap:wrap">'+''.join(figures)
             +'</div><p>The full view-count sweeps, larger-model comparisons, reusable latent storage, real photographs and intermediate progress pages are available in the MoonTask Files.</p>'
             +final_findings_html(stage)+'</section><!-- compact-window-result-end -->')
    standard=EXPERIMENT/f'stage-{stage}-standard/index.html'
    page=standard.read_text()
    page=re.sub(r'<!-- compact-window-result-start -->.*?<!-- compact-window-result-end -->','',page,flags=re.S)
    page=page.replace('</main>',section+'</main>',1)
    write_html(standard,page)

    def relative(match):
        attribute,value=match.groups()
        if value.startswith(('data:','http:','https:','#','javascript:','mailto:')):
            return match.group(0)
        return f'{attribute}="{os.path.relpath((standard.parent/value).resolve(),DATA)}"'

    write_html(DATA/'latest.html',re.sub(r'(href|src)="([^"]+)"',relative,page))
    write_json(window_file(),window)
    summary()
    outcome='Research window complete' if complete else 'Selected standard report refreshed'
    print(f'{outcome}: stage {stage}, {training_steps:,} evaluated training steps.',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=int)
    parser.add_argument('action', choices=('export', 'update', 'summary', 'finalize','report','finish','snapshot'))
    parser.add_argument('--wait',action='store_true',help='Wait for the trainer’s final checkpoint')
    parser.add_argument('--snapshot-source',nargs=2,type=int,metavar=('STAGE','STEP'))
    args = parser.parse_args()
    if args.action=='summary': summary()
    elif args.action=='finalize': finalize(args.stage,args.wait)
    elif args.action=='finish': finish_window(args.stage)
    elif args.action=='report': finish_window(args.stage,complete=False)
    elif args.action=='snapshot':
        if args.snapshot_source is None:
            parser.error('snapshot requires --snapshot-source STAGE STEP')
        evaluate_snapshot(args.stage,*args.snapshot_source)
    else: (export if args.action=='export' else update)(args.stage)
