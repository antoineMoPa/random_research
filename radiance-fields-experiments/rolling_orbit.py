"""Evaluate image-to-voxel geometry over a full orbit, with clean and noisy inputs."""
import argparse
import base64
from html import escape
from statistics import mean

import torch
from PIL import Image

from daytime_image_teacher import build_model
from daytime_fresh import fresh_objects
from latent_noise_probe import geometry
from opacity_calibration import held_out_examples, pipeline
from rolling_experiment import DATA, append, helpers

CAMERAS = tuple((yaw, 0) for yaw in range(0, 360, 45)) + ((0, 35), (90, -25), (180, 35), (270, -25))
CONDITIONS = ('clean', 'dark noise', 'patterned background')


def source_image(target, rgb, device):
    if rgb is None:
        rgb = pipeline.render_field(target, *pipeline.ISO, side=64)[0]
    rgb = rgb[None].to(device)
    background = rgb.new_tensor(pipeline.BACKGROUND)
    pixels = pipeline.quantize(rgb)
    return torch.where((pixels == pipeline.quantize(background)).all(-1, keepdim=True), background, pixels.float()/255)


def variants(source, generator, extended=False):
    bg = source.new_tensor(pipeline.BACKGROUND)
    matte = (pipeline.quantize(source)==pipeline.quantize(bg)).all(-1,keepdim=True)
    dark = (bg + .1*torch.randn(source.shape, device=source.device, generator=generator)).clamp(0,1)
    colors = torch.rand((2,3), device=source.device, generator=generator)*.75+.1
    stripe = (torch.arange(64,device=source.device)//8%2).long()
    pattern = colors[stripe][None,None].expand_as(source)
    pattern = (pattern + .03*torch.randn(source.shape,device=source.device,generator=generator)).clamp(0,1)
    result={'clean':source, 'dark noise':torch.where(matte,dark,source),
            'patterned background':torch.where(matte,pattern,source)}
    if extended:
        from torch.nn.functional import interpolate
        solid=torch.rand((1,1,1,3),device=source.device,generator=generator).expand_as(source)
        smooth=interpolate(torch.rand((1,3,4,4),device=source.device,generator=generator),
                           size=(64,64),mode='bilinear',align_corners=False).movedim(1,-1)
        result.update({'white background':torch.where(matte,torch.ones_like(source),source),
                       'solid color':torch.where(matte,solid,source),
                       'smooth texture':torch.where(matte,smooth,source)})
    return result


def shape_symmetry(field, target):
    predicted, occupied = field[...,3]>=.5, target[...,3]>=.5
    differences = []
    for axis in (1,3):
        ref = occupied.flip((axis,))
        symmetry = float((occupied & ref).sum()/(occupied | ref).sum().clamp_min(1))
        if symmetry >= .5:
            mirror = predicted.flip((axis,))
            score = float((predicted & mirror).sum()/(predicted | mirror).sum().clamp_min(1))
            differences.append(abs(score-symmetry))
    return mean(differences) if differences else None


def orbit_scores(field,target,references):
    silhouettes, rgb = [], []
    for camera,(reference,mask) in zip(CAMERAS,references,strict=True):
        prediction,opacity = pipeline.render_field(field,*camera,side=40,steps=48,return_alpha=True)
        a,b = opacity>=.5,mask>=.5
        silhouettes.append(float((a&b).sum()/(a|b).sum().clamp_min(1)))
        union = (a|b).float()
        rgb.append(float(((prediction-reference).abs().mean(-1)*union).sum()/union.sum().clamp_min(1)))
    sorted_views = sorted(silhouettes)
    return dict(**geometry(field,target), orbit_iou=mean(silhouettes), worst_views_iou=mean(sorted_views[:3]),
                orbit_rgb_mae=mean(rgb), symmetry_error=shape_symmetry(field,target),
                view_iou=silhouettes)


def save_mosaic(folder, group, name, target, field, condition):
    rows=[]
    for value in (target,field):
        views=[pipeline.render_field(value,*camera,side=56,steps=48)[0].flip(0) for camera in CAMERAS]
        rows.extend(torch.cat(views[i:i+6],dim=1) for i in range(0,len(views),6))
    image=torch.cat(rows,dim=0)
    path=folder/f'orbit-{group}-{condition.replace(" ","-")}.webp'
    Image.fromarray(pipeline.quantize(image).cpu().numpy()).save(path,lossless=True,exact=True)
    return dict(name=name,condition=condition,file=path.name)


def evaluate(model, examples, folder, cohort, device, extended=False):
    generator = torch.Generator(device=device).manual_seed(20261223)
    rows, gallery, shown = [], [], set()
    for group,name,target,rgb in examples:
        target=target[None].to(device)
        source=source_image(target,rgb,device)
        references=[pipeline.render_field(target,*camera,side=40,steps=48,return_alpha=True) for camera in CAMERAS]
        sample={}
        representative=group not in shown
        for condition,image in variants(source,generator,extended).items():
            field=model.image_field(image)
            sample[condition]=orbit_scores(field,target,references)
            if folder is not None and representative and condition in ('clean','patterned background'):
                gallery.append(save_mosaic(folder,f'{cohort}-{len(shown)}',name,target,field,condition))
        shown.add(group)
        rows.append(dict(group=group,name=name,scores=sample))
        print(cohort,name,{k:round(v['orbit_iou'],3) for k,v in sample.items()},flush=True)
    return rows,gallery


def summarize(rows):
    result={}
    for condition in rows[0]['scores']:
        measures=[row['scores'][condition] for row in rows]
        result[condition]={key:mean(v[key] for v in measures if v[key] is not None)
                           for key in measures[0] if key!='view_iou' and any(v[key] is not None for v in measures)}
        result[condition]['view_iou']=[mean(v['view_iou'][i] for v in measures) for i in range(len(CAMERAS))]
    return result


def fresh_examples():
    objects,_=fresh_objects()
    for obj in objects:
        field=pipeline.surface_field(obj,64,samples=640000,seed=731565)
        rgb,_=pipeline.target_images(obj,64,(pipeline.ISO,))
        yield 'Fresh',obj['spec']['name'],field,rgb[0]


def attach_report(folder):
    evidence=helpers.read(folder/'orbit-scores.json')
    rows=[]
    for cohort in ('held_out','fresh'):
        for condition,metrics in evidence['summary'][cohort].items():
            cells=''.join(f'<td>{metrics[key]:.1%}</td>' if key in metrics else '<td>—</td>'
                          for key in ('iou','orbit_iou','worst_views_iou','orbit_rgb_mae','symmetry_error'))
            rows.append(f'<tr><th>{cohort.replace("_"," ").title()} · {escape(condition)}</th>{cells}</tr>')
    gallery=[]
    for item in evidence['gallery']:
        asset=folder/item['file']
        if asset.is_file():
            encoded=base64.b64encode(asset.read_bytes()).decode('ascii')
            gallery.append(f'<figure><img data-report-asset="{escape(item["file"])}" src="data:image/webp;base64,{encoded}" '
                           f'alt="Rotating geometry comparison"><figcaption>{escape(item["name"])} · {escape(item["condition"])}</figcaption></figure>')
    gallery=''.join(gallery)
    section=('<section id="orbit-evaluation"><h2>Rotating geometry and background robustness</h2>'
             '<p>12 cameras around each held-out object, including elevated and lowered views. The three weakest views measure collapse from unfavorable angles. '
             'Noise changes only the original matte pixels; the reference field stays fixed. Symmetry error is measured for horizontal axes of symmetric target shapes.</p>'
             '<table><tr><th>Test input</th><th>Voxel IoU ↑</th><th>Orbit silhouette IoU ↑</th><th>Weakest 3 views ↑</th><th>Orbit RGB error ↓</th><th>Symmetry error ↓</th></tr>'
             +''.join(rows)+'</table><p>Each comparison shows two rows of target views followed by two rows of generated views.</p>'+gallery
             +'<p><a href="orbit-scores.json">Per-scene and per-camera measurements</a></p></section>')
    path=folder/'index.html'
    if path.exists():
        page=path.read_text()
        start=page.find('<section id="orbit-evaluation">')
        if start>=0:
            end=page.find('</section>',start)+len('</section>')
            page=page[:start]+page[end:]
        path.write_text(page.replace('</main>',section+'</main>',1))


def normalize_background(image, threshold):
    """Infer a constant background from the image border, without a target mask."""
    if threshold == 0:
        return image
    border=torch.cat((image[:, :4].flatten(1,2), image[:, -4:].flatten(1,2),
                      image[:,4:-4,:4].flatten(1,2), image[:,4:-4,-4:].flatten(1,2)),dim=1)
    estimate=border.median(dim=1).values[:,None,None,:]
    mask=(image-estimate).abs().amax(-1,keepdim=True)<=threshold
    return torch.where(mask,image.new_tensor(pipeline.BACKGROUND),image)


@torch.inference_mode()
def normalization_probe(model,device,record):
    import seen_comparison
    thresholds=(0.0,.025,.05,.1)
    conditions=('clean','white background','solid color','smooth texture')

    def collect(examples, candidates, include_orbit):
        generator=torch.Generator(device=device).manual_seed(20261223)
        rows=[]
        for group,name,target,rgb in examples:
            target=target[None].to(device)
            source=source_image(target,rgb,device)
            references=[pipeline.render_field(target,*camera,side=40,steps=48,return_alpha=True)
                        for camera in CAMERAS] if include_orbit else None
            input_variants=variants(source,generator,extended=True)
            scores={}
            for condition in conditions:
                scores[condition]={}
                for threshold in candidates:
                    output=model.image_field(normalize_background(input_variants[condition],threshold))
                    scores[condition][threshold]=orbit_scores(output,target,references) if include_orbit else geometry(output,target)
            rows.append(dict(group=group,name=name,scores=scores))
        return rows

    seen=collect(seen_comparison.examples(),thresholds,False)
    scores={threshold:mean(row['scores'][condition][threshold]['iou'] for row in seen for condition in conditions)
            for threshold in thresholds}
    selected=max(thresholds,key=lambda threshold:scores[threshold])
    choices=sorted(set((0.0,selected)))
    held=collect(held_out_examples(),choices,True)
    fresh=collect(fresh_examples(),choices,True)
    summary={}
    for cohort,rows in (('held_out',held),('fresh',fresh)):
        summary[cohort]={condition:{str(threshold):{metric:mean(row['scores'][condition][threshold][metric] for row in rows)
                                                   for metric in ('iou','orbit_iou','worst_views_iou')}
                                    for threshold in choices} for condition in conditions}
    append(dict(event='diagnostic',description='Infer background color from border pixels before image reconstruction',
                checkpoint_sha256=record['checkpoint_sha256'],selected_threshold=selected,seen=scores,summary=summary,
                status=f'Seen-selected border normalization threshold {selected:g}; evaluated on white, solid and textured backgrounds'))
    print('Border normalization results',selected,summary,flush=True)


@torch.inference_mode()
def main(number,device='cuda',record_log=False,extended_log=False,normalize_log=False):
    torch.set_num_threads(2)
    folder=DATA/number
    record=helpers.read(folder/'provenance.json')
    checkpoint=folder/record['checkpoint']
    assert pipeline.training.digest(checkpoint)==record['checkpoint_sha256']
    model=build_model(record['latent_dim'],variant=record['architecture']['variant'])
    model.load_state_dict(torch.load(checkpoint,weights_only=True,mmap=True,map_location='cpu')['state'],assign=True)
    model.requires_grad_(False).eval().to(device)
    if normalize_log:
        normalization_probe(model,device,record)
        return
    gallery_folder=None if extended_log else folder
    held,held_gallery=evaluate(model,held_out_examples(),gallery_folder,'held-out',device,extended_log)
    fresh,fresh_gallery=evaluate(model,fresh_examples(),gallery_folder,'fresh',device,extended_log)
    summary=dict(held_out=summarize(held),fresh=summarize(fresh))
    if extended_log:
        scores=summary['held_out']
        append(dict(event='diagnostic',description='Final accepted full-orbit robustness to unseen background types',
                    checkpoint_sha256=record['checkpoint_sha256'],summary=summary,scenes=dict(held_out=held,fresh=fresh),
                    status=f"Orbit IoU clean {scores['clean']['orbit_iou']:.3f}, white {scores['white background']['orbit_iou']:.3f}, solid {scores['solid color']['orbit_iou']:.3f}, texture {scores['smooth texture']['orbit_iou']:.3f}"))
        print(summary,flush=True)
        return
    result=dict(checkpoint_sha256=record['checkpoint_sha256'],cameras=CAMERAS,summary=summary,
                scenes=dict(held_out=held,fresh=fresh),gallery=held_gallery+fresh_gallery)
    helpers.write(folder/'orbit-scores.json',result)
    attach_report(folder)
    print(summary,flush=True)
    if record_log:
        append(dict(event='diagnostic',description='Accepted baseline full-orbit geometry and noisy-background benchmark',
                    checkpoint_sha256=record['checkpoint_sha256'],summary=summary,
                    status=f"Clean orbit {summary['held_out']['clean']['orbit_iou']:.3f}; weakest views {summary['held_out']['clean']['worst_views_iou']:.3f}; patterned orbit {summary['held_out']['patterned background']['orbit_iou']:.3f}"))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('number',choices=('baseline','experiment'))
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--log',action='store_true')
    parser.add_argument('--extended-log',action='store_true')
    parser.add_argument('--normalize-log',action='store_true')
    args=parser.parse_args()
    main(args.number,args.device,args.log,args.extended_log,args.normalize_log)
