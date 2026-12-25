"""Refresh both MoonTask reports from the actual current research checkpoint."""
import argparse
from datetime import datetime
import fcntl
from html import escape
import json
import time

import torch

from compact_geometry import ROOT, PARENT, SEED, publish_report_section, depth_target
from compact_local_detail import (
    DETAIL, CHANNELS, LocalDetail, direct_texture, embed_rows, field_and_maps,
    geometry_models, native_projection, pattern_field, view_detail, NovelDetailHead, render_rgba, image_detail,
)
from novel_view import pipeline, write_json
from novel_view_fusion import evaluation_examples
from opacity_calibration import held_out_examples
from rolling_orbit import fresh_examples, source_image
from latent_noise_probe import geometry


def current_phase(window):
    phases=window.get("phases",{})
    running=[(name,value) for name,value in phases.items() if value["status"]=="running"]
    return max(running or list(phases.items()),key=lambda item:item[1]["time"])


@torch.inference_mode()
def example_report(mode,checkpoint,geometry_mode):
    saved=torch.load(checkpoint,weights_only=True,map_location="cpu")
    head_state=None
    head_path=DETAIL/"refine-novel.pt"
    if mode in ("refine","cells-refine","cells-image") and head_path.is_file():
        for _ in range(3):
            head_state=torch.load(head_path,map_location="cpu",weights_only=True)
            compatible=mode=="cells-image" and saved.get("compatible_novel_head_sha256")==pipeline.training.digest(head_path)
            if head_state["steps"]==saved["steps"] or compatible:
                break
            time.sleep(.3)
            saved=torch.load(checkpoint,weights_only=True,map_location="cpu")
        if head_state["steps"]!=saved["steps"] and not compatible:
            head_state=None
    parent,depth,mask,fusion=geometry_models(geometry_mode,"cpu")
    cell_mode=mode.startswith("cells")
    if cell_mode:
        from compact_cell_detail import load_cell_model, cell_storage
        network=load_cell_model(checkpoint,"cpu",saved=saved)
    else:
        network=LocalDetail().eval()
        network.load_state_dict(saved["state"])
    calibration=DETAIL/"texture-calibration.json"
    setting=json.loads(calibration.read_text())["selected"]["1"] if calibration.is_file() else None
    parts=[]
    rows=[]
    direct_rows=[]
    mask_rows=[]
    novel_head=None
    if head_state is not None:
        novel_head=NovelDetailHead().eval()
        novel_head.load_state_dict(head_state["state"])
    cameras=(pipeline.ISO,(90,0),(180,0))
    for cohort,factory in (("held_out",held_out_examples),("fresh",fresh_examples),("patterned",fresh_examples)):
        _,name,target,rgb=next(iter(evaluation_examples("fresh" if cohort=="patterned" else cohort,factory)))
        target=target[None]
        if cohort=="patterned":
            target=pattern_field(target,SEED+900000)
            source=pipeline.render_field(target,*pipeline.ISO,side=64,alpha_aware=True)
        else:
            source=source_image(target,rgb,"cpu")
        images=source[:,None]
        base,d,m=field_and_maps(parent,depth,mask,fusion,images,(pipeline.ISO,))
        features=native_projection(base,images,(pipeline.ISO,),d,m)
        predictions={"stage19":base}
        mask_panel=None
        if setting is not None:
            predictions["direct-texture"]=direct_texture(base,features,setting["method"],setting["strength"])
        if cell_mode:
            common=parent.image_code(source)
            cell_features=features
            if network.source_mask_detail:
                cell_mask=network.refined_source_mask(base,images,(pipeline.ISO,),m)
                cell_features=native_projection(base,images,(pipeline.ISO,),d,cell_mask,source_weight=.45)
                prior=m if m is not None else depth_target(base,pipeline.ISO,side=64)[...,1:][:,None]
                if prior.shape[2:4]!=(64,64):
                    prior=torch.nn.functional.interpolate(prior[0].movedim(-1,1),size=(64,64),mode="bilinear",align_corners=False).movedim(1,-1)[None]
                reference=render_rgba(target,pipeline.ISO)[...,3]>=.5
                for label,value in (("prior",prior),("refined",cell_mask)):
                    binary=value[0,0,...,0]>=.5
                    mask_rows.append(dict(cohort=cohort,model=label,iou=float((binary&reference[0]).sum()/(binary|reference[0]).sum().clamp_min(1))))
                mask_panel=embed_rows([[source[0],reference[0,...,None].float().expand(-1,-1,3),
                    prior[0,0].expand(-1,-1,3),cell_mask[0,0].expand(-1,-1,3)]])
            projected=network.project_features(parent,base,cell_features,common,pipeline.ISO)
            code=network.encode_cells(base,projected,common)
            predictions[mode]=network.decode_cells(base,common,code)
        else:
            predictions[mode]=network(base,torch.zeros_like(features) if mode=="local-loss" else features)
        predictions[mode+"-color-only"]=torch.cat((predictions[mode][...,:3],base[...,3:]),-1)
        storage={}
        if cell_mode:
            storage[mode]=cell_storage(code)
            voxel_common=parent.encode(target)
            voxel_base=parent.reconstruct(voxel_common,True,pipeline.ISO)
            voxel_source=pipeline.render_field(target,*pipeline.ISO,side=64,alpha_aware=True)[:,None]
            voxel_depth=depth.render(depth.from_parent_latent(voxel_common,parent),(pipeline.ISO,)) if depth is not None else None
            voxel_mask=mask.render(mask.from_parent_latent(voxel_common,parent),(pipeline.ISO,)) if mask is not None else None
            voxel_mask=network.refined_source_mask(voxel_base,voxel_source,(pipeline.ISO,),voxel_mask)
            voxel_features=native_projection(voxel_base,voxel_source,(pipeline.ISO,),voxel_depth,voxel_mask)
            voxel_features=network.project_features(parent,voxel_base,voxel_features,voxel_common,pipeline.ISO)
            voxel_code=network.encode_cells(voxel_base,voxel_features,voxel_common,target)
            predictions["stage19 (voxel input)"]=voxel_base
            predictions[mode+" (voxel input)"]=network.decode_cells(voxel_base,voxel_common,voxel_code)
            storage[mode+" (voxel input)"]=cell_storage(voxel_code)
        for label,value in predictions.items():
            observed,first,second=[view_detail(value,target,camera) for camera in cameras]
            score=dict(cohort=cohort,model=label,iou=geometry(value,target)["iou"],
                       rgb=sum(float(v[1]) for v in (observed,first,second))/3,
                       observed_highpass=float(observed[3]),novel_highpass=(float(first[3])+float(second[3]))/2,
                       contour=(float(first[0])+float(second[0]))/2)
            if label in storage:
                score["cell_storage"]=storage[label]
            rows.append(score)
        image=embed_rows([[pipeline.render_field(value,*camera,side=128,alpha_aware=True)[0] for camera in cameras] for value in (target,*predictions.values())])
        storage_text="; ".join(f'{label}: {value["active_cells"]:,} active cells, {value["sparse_bytes"]/1024:.1f} KiB' for label,value in storage.items())
        parts.append(f'<h3>{escape(cohort)} · {escape(name)}</h3><p>Rows: reference, {escape(", ".join(predictions))}. Columns: observed and two novel views.</p><p>{escape(storage_text)}</p><img style="width:100%;max-width:680px" loading="lazy" src="{image}">')
        if mask_panel:
            parts.append(f'<p>Observed mask columns: source RGB, reference silhouette, prior, refined mask.</p><img style="width:100%;max-width:520px" loading="lazy" src="{mask_panel}">')
        if novel_head is not None:
            shared=parent.image_code(source)
            stage19=parent.novel_views(shared,cameras)
            refined=[novel_head(view,render_rgba(predictions[mode],camera)) for view,camera in zip(stage19.unbind(1),cameras,strict=True)]
            reference=[render_rgba(target,camera) for camera in cameras]
            for label,values in (("stage19 direct",stage19.unbind(1)),("refined direct",refined)):
                scores=[image_detail(view[...,:3],view[...,3],ref[...,:3],ref[...,3]) for view,ref in zip(values,reference,strict=True)]
                direct_rows.append(dict(cohort=cohort,model=label,rgb=sum(float(v[1]) for v in scores)/len(scores),
                    observed_highpass=float(scores[0][3]),novel_highpass=sum(float(v[3]) for v in scores[1:])/2,contour=sum(float(v[0]) for v in scores[1:])/2))
            direct_panel=embed_rows([[x[0,...,:3] for x in row] for row in (reference,stage19.unbind(1),refined)])
            parts.append(f'<p>Direct view rows: reference, stage 19, refined direct view.</p><img style="width:100%;max-width:680px" loading="lazy" src="{direct_panel}">')
    table="".join(f"<tr><td>{x['cohort']}</td><td>{x['model']}</td><td>{x['iou']:.2%}</td><td>{x['rgb']:.4f}</td><td>{x['observed_highpass']:.4f}</td><td>{x['novel_highpass']:.4f}</td><td>{x['contour']:.4f}</td></tr>" for x in rows)
    input_description="An RGB source and a separate voxel-input reconstruction are compared." if cell_mode else "One observed RGB source."
    body=f"<p>Actual retained checkpoint, {saved['steps']:,} steps. One fixed sample per cohort. {input_description} Lower errors are better. Sample benchmark updated during training.</p><table><tr><th>Cohort</th><th>Model</th><th>Voxel IoU</th><th>RGB MAE</th><th>Observed highpass</th><th>Novel highpass</th><th>Novel contour</th></tr>{table}</table>"+"".join(parts)
    if direct_rows:
        direct_table="".join(f"<tr><td>{x['cohort']}</td><td>{x['model']}</td><td>{x['rgb']:.4f}</td><td>{x['observed_highpass']:.4f}</td><td>{x['novel_highpass']:.4f}</td><td>{x['contour']:.4f}</td></tr>" for x in direct_rows)
        title="Frozen direct novel-view head" if mode=="cells-image" else "Matched direct novel-view head"
        body+=f"<h3>{title}</h3><table><tr><th>Cohort</th><th>Model</th><th>RGB MAE</th><th>Observed highpass</th><th>Novel highpass</th><th>Novel contour</th></tr>{direct_table}</table>"
    if mask_rows:
        mask_table="".join(f"<tr><td>{x['cohort']}</td><td>{x['model']}</td><td>{x['iou']:.2%}</td></tr>" for x in mask_rows)
        body+=f"<h3>Observed-image silhouette</h3><table><tr><th>Cohort</th><th>Model</th><th>Mask IoU</th></tr>{mask_table}</table>"
    return body,dict(steps=saved["steps"],rows=rows,mode=mode,direct_rows=direct_rows,mask_rows=mask_rows)


def main(interval):
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/"live-progress.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print("Live report monitor already running",flush=True)
            return
        previous_phase=None
        last_render=0.
        last_steps=-1
        while True:
            window=json.loads((ROOT/"window.json").read_text())
            if window.get("phases",{}).get("window",{}).get("status")=="complete":
                publish_report_section("live-progress","<h2>Research window complete</h2><p>Completed comparisons and architecture are shown in the report below.</p>",live=True)
                return
            phase,info=current_phase(window)
            changed=phase!=previous_phase
            if changed:
                last_steps=-1
                last_render=0.
            mode=phase.removeprefix("detail-")
            checkpoint=DETAIL/f"{mode}.pt"
            if changed or time.time()-last_render>=interval:
                stamp=datetime.now().strftime("%H:%M:%S local")
                status=escape(info["status"])
                geometry_mode=window.get("phases",{}).get("geometry-selection",{}).get("selected","stage19")
                refinement="63³ sparse local cell latents and a shared global code" if mode.startswith("cells") else "native pixel-aligned local refinement"
                body=f'<h2>Live research progress · {stamp}</h2><p><b>{escape(phase)}</b> — {status}. Architecture: frozen stage 19 geometry, selected {escape(geometry_mode)} source visibility, {refinement}.</p>'
                if phase.startswith("detail-") and checkpoint.is_file() and info["status"]=="running":
                    try:
                        saved=torch.load(checkpoint,weights_only=True,map_location="cpu")
                        if changed or saved["steps"]!=last_steps:
                            evidence,record=example_report(mode,checkpoint,geometry_mode)
                            body+=evidence
                            last_steps=record["steps"]
                            write_json(ROOT/"live-progress.json",dict(phase=phase,time=time.time(),**record))
                        else:
                            body=None
                    except Exception as exc:
                        print(f"Live sample failed: {exc}",flush=True)
                        body+=f"<p>Live sample pending: {escape(str(exc))}</p>"
                if body is not None:
                    publish_report_section("live-progress",body,live=True)
                    print(phase,stamp,last_steps,flush=True)
                last_render=time.time()
            previous_phase=phase
            if info["status"]=="failed":
                return
            time.sleep(30)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval",type=float,default=300)
    args=parser.parse_args()
    torch.set_num_threads(2)
    main(args.interval)
