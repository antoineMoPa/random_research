"""Keep the established architecture and baseline-image report as the live page."""
import base64
from html import escape
import json
import os
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
DATA=HERE/'data'
OUT=DATA/'experiment/novel-view'
ACCEPTED=DATA/'baseline/novel-view'


def embedded(path,alt='',style=''):
    if not path.is_file():
        return ''
    encoded=base64.b64encode(path.read_bytes()).decode('ascii')
    return f'<img src="data:image/webp;base64,{encoded}" alt="{escape(alt)}" style="{style}">'


def architecture(training,mode,digest=None):
    flags=[]
    if training.get('pose_film'): flags.append('Camera-conditioned scale and bias')
    if training.get('geometric'): flags.append('16³ world-feature grid projected along target-camera rays')
    if training.get('source_pose'): flags.append('Source-camera conditioning')
    if training.get('pixel_lift'): flags.append('Pixel-aligned source features lifted into the world grid')
    if training.get('composite'): flags.append('Opacity-composited RGB')
    if training.get('joint_mode'): flags.append(f'Joint {training["joint_mode"]} voxel and novel-view training')
    conditioned=' · '.join(flags) or 'Yaw/pitch sine and cosine coordinates'
    camera_count = len(training.get('fusion_cameras', (0,1,2,3,4,5)))
    fusion=(f'Project {camera_count} RGBA images into a 32³ grid and predict a spatial residual over the frozen parent voxels.' if mode.startswith('spatial-rgb') else
            f'Project {camera_count} compact view latents into a 32³ grid and predict a spatial residual over the frozen parent voxels.' if mode.startswith('spatial-latent') else
            'Combine camera latents with the parent image code before the frozen voxel decoder.' if mode in ('mean','concat','attention') or mode.endswith('-direct') else
            'Generator evaluated independently. The accepted voxel pipeline is shown below for comparison.')
    count=training.get('parameters',0);size=training.get('checkpoint_bytes',count*4)/1e6
    nodes=[('Source image','64 × 64 × 3'),('Convolutional encoder','32 → 64 → 128 → 256 channels'),('Global features + camera','2,048 features + 8 coordinates'),('Conditioned view latent','16 × 8 × 8 · 1,024 values'),('Spatial image decoder','64 × 64 × RGBA'),(f'{camera_count} candidate views','Image or compact latent fusion'),('Existing voxel pipeline','64 × 64 × 64 × RGBA')]
    flow=''.join(f'<div style="background:#fff;border:1px solid #b9c9c5;border-radius:6px;padding:.65rem;min-width:130px;flex:1"><strong>{escape(a)}</strong><br><small>{escape(b)}</small></div>' for a,b in nodes)
    layers=[('Source encoder','Conv 4×4 stride 2','3×64² → 32×32² → 64×16² → 128×8² → 256×4²'),('Global encoding','Linear + LayerNorm + SiLU','4,096 → 2,048'),('Camera coordinates','Sine/cosine yaw, pitch and second harmonics','8 values')]
    if training.get('pose_film'): layers.append(('Target camera conditioning','Linear 8 → 128 → 4,096, SiLU','2,048 feature scales + 2,048 biases'))
    if training.get('source_pose'): layers.append(('Source camera conditioning','Linear 8 → 128 → 4,096','Canonicalizes source features'))
    layers.append(('View bottleneck','Linear + normalization + SiLU + linear','2,056 → 2,048 → 1,024 → 16×8²'))
    if training.get('pixel_lift'): layers.append(('Source feature lift','Project world points into the source camera and sample 16² image features','64×16² → 64×16³ + 16×16³ world grid → 16×16³'))
    if training.get('geometric'): layers.append(('World feature branch','Linear + 3D transposed convolution + 3D convolution + ray projection','4×8³ → 32×16³ → 16×16³ → 16×8²'))
    layers.append(('View decoder','3×3 convolution + three 4×4 transposed convolutions + 3×3 output','16×8² → 128×8² → 96×16² → 64×32² → 32×64² → 4×64²'))
    if mode.startswith('spatial-latent-attention'):
        layers.append(('Spatial view attention','Project 8 channels per view; shared attention with voxel, position and camera features',f'{camera_count}×8×32³ → weighted sum + channelwise max → 16×32³'))
    elif mode.startswith('spatial-'):
        layers.append(('Spatial fusion','Camera projection, 3D convolutions, trilinear residual upsampling','6×4 projected channels + 7 parent/position channels → 32 → 32 → 16 → 4 at 32³ → 64³'))
    layer_table='<div class="scroll"><table style="width:100%;background:white"><tr><th>Stage</th><th>Operations</th><th>Tensor shape</th></tr>'+''.join(f'<tr><th>{escape(a)}</th><td>{escape(b)}</td><td>{escape(c)}</td></tr>' for a,b,c in layers)+'</table></div>'

    weight_maps=''
    if digest:
        manifest=OUT/f'{digest[:12]}-architecture.json'
        if manifest.exists():
            maps=json.loads(manifest.read_text())
            weight_maps='<h3>Sampled learned weights</h3><p>The same blue-to-red weight-map convention as the standard model explorer.</p><div style="display:flex;flex-wrap:wrap;gap:.6rem">'+''.join(f'<figure style="margin:0;flex:1;min-width:220px;max-width:320px">{embedded(OUT/item["file"],item["layer"],"width:100%;image-rendering:pixelated")}<figcaption>{escape(item["layer"])} · {escape(item["scale"])}</figcaption></figure>' for item in maps)+'</div>'
    return f'<section style="background:#e8efed;border:1px solid #c9d8d3;padding:1rem;margin:1rem 0"><h2>Novel-view and fusion architecture</h2><p><strong>{count:,} generator parameters · {size:.1f} MB FP32</strong>. {escape(conditioned)}.</p><div style="display:flex;gap:.5rem;flex-wrap:wrap;align-items:stretch">{flow}</div>{layer_table}{weight_maps}<p>{escape(fusion)}</p><p>The existing image and voxel encoder/decoder architecture, including learned weight maps, is shown in the standard model explorer below.</p></section>'


def generator_gallery(label,max_per_cohort=24):
    path=OUT/f'{label}-scores.json'
    if not path.is_file(): return ''
    result=json.loads(path.read_text());items=[]
    for cohort in ('held_out','fresh'):
        rows=result.get('cohorts',{}).get(cohort,{}).get('rows',[])
        for index,row in enumerate(rows[:max_per_cohort]):
            asset=OUT/f'{label}-{cohort}-{index}.webp'
            if asset.exists():
                source=embedded(OUT/f'{label}-{cohort}-{index}-source.webp','Source input','width:64px;image-rendering:pixelated')
                items.append(f'<figure style="margin:.5rem;flex:1;min-width:210px;max-width:360px"><div style="display:flex;gap:.5rem;align-items:flex-start">{source}{embedded(asset,row.get("name","Novel views"),"width:100%;min-width:0;image-rendering:pixelated")}</div><figcaption>{escape(row.get("name",""))} · {cohort.replace("_"," ")}</figcaption></figure>')
    if not items: return ''
    return '<section><h2>Generated views compared with the accepted model</h2><p>Source input appears at the left when available. The three camera columns are (31°, 17°), (211°, −23°), and (77°, 52°). Rows from top to bottom show the target, retained parent voxel render, and new image generator.</p><div style="display:flex;flex-wrap:wrap;gap:.5rem">'+''.join(items)+'</div></section>'


def accepted_gallery(standard=None,title='Accepted voxel reconstruction · visual progress',include_accepted=False):
    standard=Path(standard) if standard else ACCEPTED/'standard'
    samples=standard/'examples.json'
    if not samples.exists(): return ''
    rows=json.loads(samples.read_text()); cells=[]
    indices = [0, 2, 8, 16]
    changes = {}
    if include_accepted and (standard/'provenance.json').exists() and (ACCEPTED/'provenance.json').exists():
        candidate = json.loads((standard/'provenance.json').read_text())
        accepted = json.loads((ACCEPTED/'provenance.json').read_text())
        def find_scores(folder, digest, mode):
            for path in sorted(folder.glob('*-scores.json'), key=lambda p:p.stat().st_mtime, reverse=True):
                data = json.loads(path.read_text())
                group = data.get('cohorts', {}).get('held_out', {})
                if data.get('generator') == digest and mode in group.get('voxel', {}):
                    return {row['name'].casefold(): row['voxel'][mode]['iou'] for row in group['rows']}
            return {}
        current_scores = find_scores(OUT, candidate.get('generator_checkpoint_sha256'), candidate.get('mode'))
        accepted_scores = find_scores(ACCEPTED, accepted.get('generator'), accepted.get('mode'))
        for index, row in enumerate(rows):
            name = row['name'].casefold()
            if name in current_scores and name in accepted_scores:
                changes[index] = current_scores[name] - accepted_scores[name]
        if changes:
            indices += [max(changes, key=changes.get), min(changes, key=changes.get)]
    for index in dict.fromkeys(indices):
        if index>=len(rows): continue
        name=rows[index]['name']
        if index in changes:
            name += f' ({changes[index]*100:+.1f} pp IoU)'
        images=[(standard/f'input-{index}.webp','Source'),(standard/f'Target-{index}-1.webp','Target novel view'),(DATA/'baseline'/f'Image-{index}-1.webp','Parent voxel render')]
        if include_accepted: images.append((ACCEPTED/'standard'/f'Image-{index}-1.webp','Accepted fusion render'))
        images.append((standard/f'Image-{index}-1.webp','Candidate fusion render'))
        cells.append('<tr><th scope="row">'+escape(name)+'</th>'+''.join(f'<td>{embedded(path,title,"width:100%;max-width:128px;image-rendering:pixelated")}</td>' for path,title in images)+'</tr>')
    accepted_header='<th>Accepted fusion</th>' if include_accepted else ''
    return '<h2>'+escape(title)+'</h2><div class="scroll"><table style="table-layout:fixed;min-width:560px"><tr><th>Object</th><th>Source</th><th>Target novel view</th><th>Parent</th>'+accepted_header+'<th>Candidate fusion</th></tr>'+''.join(cells)+'</table></div>'


def mesh_gallery(label,max_per_cohort=2):
    raw=label.removeprefix('novel-view-')
    scores=OUT/f'{raw}-mesh-scores.json'
    if not scores.exists():return ''
    data=json.loads(scores.read_text());items=[]
    for cohort,group in data.get('cohorts',{}).items():
        for index,row in enumerate(group.get('rows',[])[:max_per_cohort]):
            asset=OUT/f'{raw}-mesh-{cohort}-{index}.webp'
            if asset.exists():
                items.append(f'<figure style="margin:.5rem;max-width:320px;flex:1;min-width:170px">{embedded(asset,row["name"],"width:100%;image-rendering:pixelated")}<figcaption>{escape(row["name"])} · {cohort.replace("_"," ")}</figcaption></figure>')
    if not items:return ''
    return '<h2>Actual mesh novel-view comparisons</h2><p>Rows show real mesh target images, retained parent voxel renders, and generated novel views at three camera coordinates.</p><div style="display:flex;flex-wrap:wrap;gap:.5rem">'+''.join(items)+'</div>'


def identity_gallery(label):
    raw=label.removeprefix('novel-view-')
    scores=OUT/f'{raw}-mesh-scores.json'
    if not scores.exists():return ''
    data=json.loads(scores.read_text());items=[]
    for cohort,index in [('held_out_singles',0),('fresh',2)]:
        group=data.get('cohorts',{}).get(cohort,{})
        if len(group.get('rows',[]))<=index:continue
        asset=OUT/f'{raw}-identity-{cohort}-{index}.webp'
        if asset.exists():
            name=group['rows'][index]['name'];items.append(f'<figure style="margin:.5rem;max-width:260px;flex:1">{embedded(asset,name,"width:100%;image-rendering:pixelated")}<figcaption>{escape(name)}</figcaption></figure>')
    if not items:return ''
    return '<h2>Observed-camera reconstruction</h2><p>Left: source image. Right: generated image at the same camera coordinates.</p><div style="display:flex;flex-wrap:wrap;gap:.5rem">'+''.join(items)+'</div>'


def noise_gallery(label):
    raw=label.removeprefix('novel-view-')
    items=[]
    for asset in sorted(OUT.glob(f'{raw}-noise-demo-*.webp')):
        items.append(f'<figure style="margin:.5rem;max-width:400px;flex:1;min-width:240px">{embedded(asset,"Background robustness comparison","width:100%;image-rendering:pixelated")}<figcaption>{escape(asset.stem.split("noise-demo-")[-1].replace("-"," "))}</figcaption></figure>')
    if not items:return ''
    return '<h2>Background robustness · before and after</h2><p>Columns: source image, target novel view, earlier v2 generator, latest generator. Rows: clean, patterned, white background.</p><div style="display:flex;flex-wrap:wrap;gap:.5rem">'+''.join(items)+'</div>'


def generator_history(paths):
    """Place generations at identical camera positions side by side."""
    from io import BytesIO
    from PIL import Image

    def strip(path, row, caption):
        with Image.open(path) as source:
            width, height = source.size
            image = source.crop((0, height * row // 3, width, height * (row + 1) // 3))
            buffer = BytesIO()
            image.save(buffer, format='WEBP', lossless=True)
        encoded = base64.b64encode(buffer.getvalue()).decode('ascii')
        return f'<figure style="margin:.3rem;min-width:125px;flex:1"><img src="data:image/webp;base64,{encoded}" alt="{escape(caption)}" style="width:100%;image-rendering:pixelated"><figcaption>{escape(caption)}</figcaption></figure>'

    panels = []
    for cohort in ('held_out', 'fresh'):
        samples = []
        for path in paths:
            label = path.name.removesuffix('-scores.json')
            asset = OUT / f'{label}-{cohort}-0.webp'
            rows = json.loads(path.read_text())['cohorts'][cohort]['rows']
            if asset.exists() and rows:
                samples.append((label.removeprefix('novel-view-'), asset, rows[0]['name']))
        if not samples:
            continue
        first = samples[0]
        matched = [item for item in samples if item[2] == first[2]]
        figures = [strip(first[1], 0, 'Target'), strip(first[1], 1, 'Parent')]
        figures += [strip(asset, 2, label) for label, asset, _ in matched]
        panels.append(f'<h3>{escape(first[2])} · {cohort.replace("_", " ")}</h3><div style="display:flex;flex-wrap:wrap;gap:.3rem">{"".join(figures)}</div>')
    if not panels:
        return ''
    return '<h2>Novel-view images through the experiment window</h2><p>Each strip shows the same three target cameras and source object across trained generator versions.</p>' + ''.join(panels)


def fusion_history():
    """Compare the same actual voxel render across completed fusion reports."""
    reports = sorted(OUT.glob('*-standard'), key=lambda p: p.stat().st_mtime)
    cells = []
    for index in (2, 8):
        source = DATA/'baseline'/f'input-{index}.webp'
        target = DATA/'baseline'/f'Target-{index}-1.webp'
        figures = [f'<figure style="margin:.3rem;flex:1;min-width:85px;max-width:140px">{embedded(path,caption,"width:100%;image-rendering:pixelated")}<figcaption>{caption}</figcaption></figure>' for path, caption in ((source,'Source'), (target,'Target')) if path.exists()]
        for directory, caption in [(DATA/'baseline', 'Parent')] + [(p, p.name.removesuffix('-standard')) for p in reports]:
            path = directory / f'Image-{index}-1.webp'
            if path.exists():
                figures.append(f'<figure style="margin:.3rem;flex:1;min-width:85px;max-width:140px">{embedded(path,caption,"width:100%;image-rendering:pixelated")}<figcaption>{escape(caption)}</figcaption></figure>')
        if len(figures) > 1:
            examples = json.loads((DATA/'baseline'/'examples.json').read_text())
            cells.append(f'<h3>{escape(examples[index]["name"])}</h3><div style="display:flex;flex-wrap:wrap;gap:.4rem">'+''.join(figures)+'</div>')
    return '<h2>Voxel reconstruction across fusion trials</h2><p>Same canonical objects and rendering camera, using the archived standard comparisons.</p>'+''.join(cells) if cells else ''


def quantization_gallery():
    paths = sorted(OUT.glob('*-quantization-held_out.webp'), key=lambda p:p.stat().st_mtime)
    if not paths:
        return ''
    stem = paths[-1].name.removesuffix('-held_out.webp')
    figures = []
    for cohort in ('held_out', 'fresh'):
        path = OUT / f'{stem}-{cohort}.webp'
        if path.exists():
            figures.append(f'<figure style="min-width:260px;max-width:440px;flex:1;margin:.5rem"><div style="display:grid;grid-template-columns:repeat(4,1fr);text-align:center"><span>FP32</span><span>FP16</span><span>INT8</span><span>INT4</span></div>{embedded(path,cohort,"width:100%;image-rendering:pixelated")}<figcaption>{escape(cohort.replace("_"," "))} · {escape(stem)}</figcaption></figure>')
    return '<h2>Compact latent storage visual comparison</h2><p>Rows show the decoded candidate view, absolute RGB error multiplied by 16, and the resulting voxel render. FP16, INT8, and INT4 require 2,048, 1,056, and 544 bytes per view.</p><div style="display:flex;flex-wrap:wrap">'+''.join(figures)+'</div>'


def camera_count_gallery():
    paths = sorted(OUT.glob('*-camera-count.json'), key=lambda p:p.stat().st_mtime)
    if not paths:
        return ''
    path = paths[-1]
    values = json.loads(path.read_text())['configurations']
    rows = []
    for count, config in values.items():
        held = config['cohorts']['held_out']['summary']['clean']
        fresh = config['cohorts']['fresh']['summary']['clean']
        rows.append(f'<tr><th>{escape(count)}</th><td>{held["iou"]:.2%}</td><td>{held["orbit_iou"]:.2%}</td><td>{fresh["iou"]:.2%}</td><td>{config["inference_ms"]:.1f}</td></tr>')
    return '<h2>Number of candidate latent views</h2><p>Shared attention weights evaluated with four, six, ten and fourteen views. Image rows show target, original parent and the four camera counts.</p><div style="display:flex;flex-wrap:wrap;gap:1rem;align-items:flex-start">'+embedded(path.with_suffix('.webp'),'Voxel reconstruction as candidate count increases','width:100%;max-width:350px;image-rendering:pixelated')+'<div class="scroll"><table><tr><th>Views</th><th>Held voxel</th><th>Held orbit</th><th>Fresh voxel</th><th>GPU ms</th></tr>'+''.join(rows)+'</table></div></div>'


def source_pose_gallery(label):
    raw = label.removeprefix('novel-view-')
    figures = []
    pose_reports = []
    for path in sorted(OUT.glob('*-source-pose-scores.json'), key=lambda p:p.stat().st_mtime):
        data = json.loads(path.read_text())
        if 'correct_source_pose' in data.get('cohorts', {}).get('held_out', {}).get('summary', {}):
            pose_reports.append(path)
    if (OUT / f'{raw}-source-pose-scores.json').exists():
        for report in pose_reports:
            version = report.name.removesuffix('-source-pose-scores.json')
            for cohort in ('held_out', 'fresh'):
                path = OUT / f'{version}-source-pose-{cohort}.webp'
                if path.exists():
                    figures.append(f'<figure style="margin:.5rem;max-width:320px;flex:1;min-width:150px">{embedded(path,cohort,"width:100%;image-rendering:pixelated")}<figcaption>{escape(version)} · {escape(cohort.replace("_"," "))}</figcaption></figure>')
    for cohort, index in (('held_out', 2), ('fresh', 7)):
        path = OUT / f'{raw}-source-pose-{cohort}-{index}.webp'
        if path.exists():
            figures.append(f'<figure style="margin:.5rem;max-width:320px;flex:1;min-width:150px">{embedded(path,cohort,"width:100%;image-rendering:pixelated")}<figcaption>{escape(raw)} · {escape(cohort.replace("_"," "))} example {index+1}</figcaption></figure>')
    if not figures:
        return ''
    rows = []
    for path in pose_reports:
        data = json.loads(path.read_text())
        held = data['cohorts']['held_out']['summary']
        fresh = data['cohorts']['fresh']['summary']
        rows.append(f'<tr><th>{escape(data["label"])}</th><td>{held["canonical"]["silhouette_iou"]:.2%}</td><td>{held["correct_source_pose"]["silhouette_iou"]:.2%}</td><td>{held["ignored_source_pose"]["silhouette_iou"]:.2%}</td><td>{fresh["correct_source_pose"]["silhouette_iou"]:.2%}</td></tr>')
    table = '<div class="scroll"><table><tr><th>Generator</th><th>Held canonical</th><th>Held correct source</th><th>Held ignored source</th><th>Fresh correct source</th></tr>'+''.join(rows)+'</table></div>'
    return '<h2>Noncanonical source camera</h2><p>Rows show the input at yaw 45° and pitch 15°, the target novel views, generated images with the correct source camera, and generation using the canonical source camera.</p>'+table+'<div style="display:flex;flex-wrap:wrap">'+''.join(figures)+'</div>'


def dashboard_visuals():
    candidates=sorted(OUT.glob('novel-view-v*-scores.json'),key=lambda p:p.stat().st_mtime)
    generated=generator_gallery(candidates[-1].name.removesuffix('-scores.json'),2) if candidates else ''
    # Keep task preview compact while still embedding every comparison.
    current=OUT/'standard'
    latest=''
    if (current/'provenance.json').exists() and (ACCEPTED/'provenance.json').exists():
        info=json.loads((current/'provenance.json').read_text()); accepted=json.loads((ACCEPTED/'provenance.json').read_text())
        if (info.get('generator_checkpoint_sha256'),info.get('mode'))!=(accepted.get('generator'),accepted.get('mode')):
            latest=accepted_gallery(current,'Latest experimental voxel reconstruction',True)
    current_label=candidates[-1].name.removesuffix('-scores.json') if candidates else ''
    latent_label=current_label
    training_path = OUT / 'generator-training.json'
    model_architecture = ''
    if training_path.exists():
        info = json.loads((current/'provenance.json').read_text()) if (current/'provenance.json').exists() else {}
        generator = json.loads(candidates[-1].read_text()).get('generator') if candidates else None
        mode = info.get('mode', 'baseline') if info.get('generator_checkpoint_sha256') == generator else 'baseline'
        training = json.loads(training_path.read_text())
        if mode != 'baseline' and info.get('fusion_cameras'):
            training['fusion_cameras'] = info['fusion_cameras']
            latent_label=info.get('novel_view_label', current_label)
        model_architecture = architecture(training, mode, generator)
    return progress_chart()+mesh_progress_chart()+voxel_chart()+latest+accepted_gallery()+generator_history(candidates)+fusion_history()+generated+model_architecture+quantization_gallery()+camera_count_gallery()+(latent_gallery(latent_label)+mesh_gallery(current_label,1)+identity_gallery(current_label)+noise_gallery(current_label)+source_pose_gallery(current_label) if current_label else '')


def publish_latest(label,mode='baseline',standard=None):
    standard=Path(standard) if standard else ACCEPTED/'standard'
    page_path=standard/'index.html'
    if not page_path.exists(): return
    page=page_path.read_text()
    training_path=OUT/'generator-training.json'
    training=json.loads(training_path.read_text()) if training_path.exists() else {}
    scores=OUT/f'{label}-scores.json'
    digest=json.loads(scores.read_text()).get('generator') if scores.exists() else None
    charts = progress_chart()+mesh_progress_chart()+voxel_chart()+quantization_gallery()+camera_count_gallery()
    if mode != 'baseline' and '<!-- novel-view-architecture -->' in page:
        generator_label = next((path.name.removesuffix('-scores.json') for path in sorted(OUT.glob('novel-view-v*-scores.json'), key=lambda p:p.stat().st_mtime, reverse=True) if json.loads(path.read_text()).get('generator') == digest), '')
        stage = charts + (mesh_gallery(generator_label)+identity_gallery(generator_label)+noise_gallery(generator_label)+source_pose_gallery(generator_label) if generator_label else '')
    else:
        stage = architecture(training,mode,digest)+charts+generator_gallery(label)+latent_gallery(label)+mesh_gallery(label)+identity_gallery(label)+noise_gallery(label)+source_pose_gallery(label)
    notice=f'<h1>Latest experiment · {escape(label)}</h1><p>Standard canonical image and voxel comparison. <a href="experiment/novel-view/{escape(label)}.html">Experiments and metrics</a> · <a href="experiment-log.html">Research log</a> · <a href="baseline/novel-view/index.html">Accepted local model</a></p>'
    if mode=='baseline': notice+='<p>The latest tiny view generator is evaluated above. The standard voxel comparison below shows the current accepted fusion pipeline.</p>'
    def relative(match):
        attr,value=match.groups()
        if value.startswith(('data:','http:','https:','#','javascript:')):return match.group(0)
        file,separator,query=value.partition('?')
        target=(standard/file).resolve()
        return f'{attr}="{os.path.relpath(target,DATA)}{separator}{query}"'
    page=re.sub(r'(href|src)="([^"]+)"',relative,page)
    page=page.replace('<main>','<main>'+notice+stage,1)
    pending=DATA/'latest.pending';pending.write_text(page);pending.replace(DATA/'latest.html')


def write_generator_weight_maps(state,digest):
    """Use the existing architectural weight rendering convention for the tiny model."""
    from architecture_122 import write_map,sample_matrix
    manifest=OUT/f'{digest[:12]}-architecture.json'
    if manifest.exists():return
    layers=[('encoder.9.weight','Source encoder dense projection'),('condition.0.weight','Coordinate-conditioned dense layer'),('condition.3.weight','View latent projection'),('camera_film.2.weight','Camera scale/bias'),('world_grid.0.weight','World grid seed'),('world_project.2.weight','Ray-to-view latent'),('world_lift.2.weight','Source feature lift'),('decoder.8.weight','RGBA output convolution')]
    maps=[]
    for key,label in layers:
        if key not in state:continue
        weight=state[key].detach(); matrix=weight.reshape(weight.shape[0],-1).float()
        filename=f'{digest[:12]}-architecture-{key.replace(".","-")}.webp'
        scale=write_map(OUT/filename,[sample_matrix(matrix)])
        maps.append(dict(file=filename,layer=label,scale=scale,shape=list(weight.shape)))
    manifest.write_text(json.dumps(maps,indent=2))


def write_latent_demo(label,latents,images):
    """Show the 16 spatial channels beside each decoded candidate image."""
    import numpy as np
    from PIL import Image
    from architecture_122 import colorize
    values=latents.detach().float().cpu().numpy();rgb=images[...,:3].detach().float().cpu().numpy()
    limit=max(float(np.quantile(np.abs(values),.99)),1e-8)
    rows=[]
    for latent,image in zip(values,rgb,strict=True):
        tiles=colorize(latent,limit)
        grid=np.concatenate([np.concatenate(tiles[i:i+4],axis=1) for i in range(0,16,4)],axis=0)
        enlarged=Image.fromarray(grid).resize((64,64),Image.Resampling.NEAREST)
        decoded=np.round(np.clip(image[::-1],0,1)*255).astype(np.uint8)
        rows.append(np.concatenate((np.asarray(enlarged),decoded),axis=1))
    # Arrange panels in rows of three and pad the final row for variable counts.
    while len(rows) % 3:
        rows.append(np.zeros_like(rows[0]))
    panel=np.concatenate([np.concatenate(rows[i:i+3],axis=1) for i in range(0,len(rows),3)],axis=0)
    Image.fromarray(panel).save(OUT/f'{label}-latent-demo.webp',lossless=True)


def latent_gallery(label):
    path=OUT/f'{label}-latent-demo.webp'
    if not path.exists():return ''
    return '<h2>What is stored in a view latent?</h2><p>Each camera panel pairs sixteen 8×8 learned feature channels with its decoded 64×64 RGB image. The complete latent is 1,024 values, independent of the RGB decoder.</p>'+embedded(path,'Camera latents and decoded images','max-width:768px;width:100%;image-rendering:pixelated')


def progress_chart():
    """Generate the small scientific summary alongside the actual image comparisons."""
    paths=sorted(OUT.glob('novel-view-v*-scores.json'),key=lambda p:p.stat().st_mtime)
    if not paths:return ''
    noise=list(OUT.glob('*-noise-scores.json'))
    voxel_paths=[p for p in OUT.glob('*-scores.json') if '-spatial-' in p.name or '-joint-' in p.name]
    asset=OUT/'progress.webp'
    newest=max(p.stat().st_mtime for p in paths+noise+voxel_paths)
    if not asset.exists() or asset.stat().st_mtime<newest:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.ticker import PercentFormatter
        from io import BytesIO
        from PIL import Image
        labels=[];held=[];fresh=[];pattern=[];white=[]
        for path in paths:
            x=json.loads(path.read_text());label=path.name.removeprefix('novel-view-').removesuffix('-scores.json')
            if 'generator' not in x.get('cohorts',{}).get('held_out',{}).get('views',{}):continue
            labels.append(label);held.append(x['cohorts']['held_out']['views']['generator']['silhouette_iou']);fresh.append(x['cohorts']['fresh']['views']['generator']['silhouette_iou'])
            n=OUT/f'{label}-noise-scores.json';r=json.loads(n.read_text())['cohorts']['held_out']['summary'] if n.exists() else {}
            pattern.append(r.get('patterned background',{}).get('silhouette_iou',float('nan')));white.append(r.get('white background',{}).get('silhouette_iou',float('nan')))
        fig,axes=plt.subplots(1,2,figsize=(10.5,3.4),layout='constrained')
        axes[0].plot(labels,held,'o-',color='#146b58',label='Held-out');axes[0].plot(labels,fresh,'s-',color='#b15a24',label='Fresh');axes[0].axhline(.7273737,color='#146b58',ls='--',alpha=.55,label='Parent held-out');axes[0].axhline(.6369904,color='#b15a24',ls='--',alpha=.55,label='Parent fresh');axes[0].set_title('Novel-view silhouette IoU');axes[0].set_ylim(.2,1)
        axes[1].plot(labels,pattern,'o-',color='#365e8d',label='Patterned');axes[1].plot(labels,white,'s-',color='#7f3f75',label='White');axes[1].set_title('Background robustness · held-out');axes[1].set_ylim(.1,1)
        for ax in axes:
            ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.22);ax.legend(fontsize=8,loc='best');ax.spines[['top','right']].set_visible(False)
        buffer=BytesIO();fig.savefig(buffer,format='png',dpi=140,bbox_inches='tight');plt.close(fig);buffer.seek(0);Image.open(buffer).convert('RGB').save(asset,lossless=True)
    return '<h2>Measured novel-view progress</h2>'+embedded(asset,'Held-out and fresh view quality across model versions, plus background robustness','width:100%;max-width:1000px')


def voxel_chart():
    """Compare actual held-out and fresh reconstruction quality across spatial routes."""
    paths=sorted([p for p in OUT.glob('*-scores.json') if '-spatial-' in p.name or '-joint-' in p.name],key=lambda p:p.stat().st_mtime)
    rows=[]
    for path in paths:
        data=json.loads(path.read_text());cohorts=data.get('cohorts',{});held=cohorts.get('held_out',{}).get('voxel',{});fresh=cohorts.get('fresh',{}).get('voxel',{})
        for route,score in held.items():
            if route=='baseline' or route not in fresh:continue
            if not rows: rows.append(('Parent',held['baseline']['iou'],fresh['baseline']['iou']))
            label=data.get('label',path.name.removesuffix('-scores.json')).replace('-spatial-',' ')
            rows.append((label,score['iou'],fresh[route]['iou']))
    if len(rows)<2:return ''
    path=OUT/'voxel-progress.webp'
    if not path.exists() or path.stat().st_mtime<max(p.stat().st_mtime for p in paths):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.ticker import PercentFormatter
        from io import BytesIO
        from PIL import Image
        import numpy as np
        labels=[x[0] for x in rows];held=[x[1] for x in rows];fresh=[x[2] for x in rows];y=np.arange(len(rows))
        fig,ax=plt.subplots(figsize=(8,max(2.5,.5*len(rows)+.8)),layout='constrained');ax.barh(y-.17,held,height=.3,color='#146b58',label='Held-out');ax.barh(y+.17,fresh,height=.3,color='#b15a24',label='Fresh')
        for i,(h,f) in enumerate(zip(held,fresh)):
            ax.text(h+.003,i-.17,f'{h:.1%}',va='center',fontsize=8);ax.text(f+.003,i+.17,f'{f:.1%}',va='center',fontsize=8)
        ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,max(held+fresh)+.055);ax.xaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='x',alpha=.22);ax.legend(loc='lower right',fontsize=8);ax.spines[['top','right']].set_visible(False);ax.set_title('Voxel reconstruction IoU')
        buffer=BytesIO();fig.savefig(buffer,format='png',dpi=140,bbox_inches='tight');plt.close(fig);buffer.seek(0);Image.open(buffer).convert('RGB').save(path,lossless=True)
    return '<h2>Reconstruction performance</h2>'+embedded(path,'Voxel IoU of the parent and spatial fusion trials','width:100%;max-width:800px')


def mesh_progress_chart():
    paths = sorted(OUT.glob('*-mesh-scores.json'), key=lambda p:p.stat().st_mtime)
    if not paths:
        return ''
    asset = OUT / 'mesh-progress.webp'
    if not asset.exists() or asset.stat().st_mtime < max(p.stat().st_mtime for p in paths):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.ticker import PercentFormatter
        from io import BytesIO
        from PIL import Image
        reports = [json.loads(path.read_text()) for path in paths]
        labels = [path.name.removesuffix('-mesh-scores.json') for path in paths]
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4), layout='constrained')
        for ax, metric, title in zip(axes, ('silhouette_iou', 'foreground_mae'), ('Actual mesh silhouette IoU', 'Actual mesh foreground RGB error')):
            for cohort, color, name in (('held_out_singles', '#146b58', 'Held-out'), ('fresh', '#b15a24', 'Fresh')):
                values = [report['cohorts'][cohort]['summary']['generator'][metric] for report in reports]
                parent = reports[0]['cohorts'][cohort]['summary']['baseline'][metric]
                ax.plot(labels, values, 'o-', color=color, label=name)
                ax.axhline(parent, ls='--', color=color, alpha=.6, label=f'Parent {name.lower()}')
            ax.set_title(title); ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.grid(axis='y',alpha=.22); ax.legend(fontsize=8); ax.spines[['top','right']].set_visible(False)
        buffer = BytesIO(); fig.savefig(buffer, format='png', dpi=140, bbox_inches='tight'); plt.close(fig); buffer.seek(0); Image.open(buffer).convert('RGB').save(asset, lossless=True)
    return '<h2>Novel views against mesh-raster targets</h2>'+embedded(asset, 'Actual mesh silhouette and foreground RGB comparison across generator versions', 'width:100%;max-width:1000px')
