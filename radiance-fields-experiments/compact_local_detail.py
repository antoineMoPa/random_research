"""Native-resolution pixel lifting and local geometry/color refinement experiments."""
import argparse
import base64
import json
import math
import signal
from html import escape
from io import BytesIO
from statistics import mean
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from compact_geometry import (
    ROOT, PARENT, SEED, GeometryFusion, TrainingRows, depth_target,
    evidence_for, load_aux, normalized_error, project_maps, save, publish_update, shared_decoder_path,
)
from compact_latent import load_compact
from compact_latent_progress import write_html
from novel_view import append, pipeline, pose, view_loss, write_json
from novel_view_fusion import evaluation_examples
from novel_view_spatial import loss
from rolling_orbit import CAMERAS, fresh_examples, source_image, orbit_scores
from opacity_calibration import held_out_examples
from daytime_image_teacher import models

DETAIL = ROOT / "detail"
CHANNELS = 10
EVAL_CAMERAS = (pipeline.ISO, (90, 0), (180, 0), (270, 0), (45, 35), (225, -25))


def load_fusion(mode,device="cuda"):
    model = GeometryFusion().to(device).eval()
    saved = torch.load(ROOT / f"fusion-{mode}.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(saved["state"])
    model.mode = mode
    return model.requires_grad_(False)


def geometry_models(mode,device="cuda"):
    parent = load_compact(PARENT,device)
    if mode == "stage19":
        return parent, None, None, None
    if mode == "stage19-mask-lift":
        mask=load_aux(parent,"mask",device,checkpoint=shared_decoder_path("mask"))
        window=json.loads((ROOT/"window.json").read_text())
        mask.lift_counts=window.get("phases",{}).get("geometry-selection",{}).get("mask_lift_counts",[1,3])
        return parent,None,mask,None
    base_mode=mode.removesuffix("-opacity-only").removesuffix("-shared-code")
    if base_mode=="mask":base_mode="mask-only"
    def checkpoint(kind):
        return shared_decoder_path(kind) if "-shared-code" in mode else None
    depth = load_aux(parent,"depth",device,checkpoint=checkpoint("depth")) if base_mode in ("depth","depth-cont","depth-mask") else None
    mask = load_aux(parent,"mask",device,checkpoint=checkpoint("mask")) if base_mode in ("depth-mask","mask-only") else None
    fusion=load_fusion(base_mode,device)
    fusion.shared_codes="-shared-code" in mode
    fusion.geometry_only=mode.endswith("-opacity-only") or base_mode in ("depth-cont","mask-only","depth-mask")
    return parent,depth,mask,fusion


@torch.no_grad()
def field_and_maps(parent, depth, mask, fusion, images, cameras):
    if fusion is None:
        common=parent.encode_images(images,cameras)
        field = parent.reconstruct(common, True, cameras[0])
        d=None
        m=mask.render(mask.from_parent_latent(common,parent),cameras) if mask is not None and len(cameras) in getattr(mask,"lift_counts",[1,3]) else None
    else:
        base, evidence, novel, dm, mm = evidence_for(parent, depth, mask, images, cameras,shared_codes=getattr(fusion,"shared_codes",False))
        if depth is None and getattr(fusion,"mode",None) == "parent-depth":
            dm = torch.stack([depth_target(base.float(),camera) for camera in novel],1)
            evidence[:,:8] = project_maps(dm,novel,"depth")
        field = fusion(base, evidence,geometry_only=getattr(fusion,"geometry_only",False))
        d = dm[:, :len(cameras)] if dm is not None else None
        m = mm[:, :len(cameras)] if mm is not None else None
    return field, d, m


def native_projection(field, images, cameras, depth=None, mask=None, source_weight=.65):
    """Sample observed color at each voxel, estimating visibility along its ray."""
    b, count = images.shape[:2]
    side = field.shape[1]
    axis = torch.linspace(-1, 1, side, device=field.device)
    xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    coordinates = pose(cameras, field.device)
    sy, cy, sp, cp = coordinates[:, :4].unbind(1)
    right = torch.stack((cy, torch.zeros_like(sy), -sy), -1)
    up = torch.stack((-sy * sp, cp, -cy * sp), -1)
    forward = torch.stack((-sy * cp, -sp, -cy * cp), -1)
    rgb = images.flatten(0, 1).movedim(-1, 1).float()
    highpass = rgb - F.avg_pool2d(rgb, 5, 1, 2)
    parent_maps = torch.stack([depth_target(field, camera, side=images.shape[2]) for camera in cameras], 1)
    def resize_maps(maps):
        if maps is None or maps.shape[2:4]==images.shape[2:4]:
            return maps
        resized=F.interpolate(maps.flatten(0,1).movedim(-1,1).float(),size=images.shape[2:4],mode="bilinear",align_corners=False)
        return resized.movedim(1,-1).unflatten(0,(b,count))
    depth,mask=resize_maps(depth),resize_maps(mask)
    if depth is None:
        depth = parent_maps
    else:
        # Anchor the surface lift to the current field and independently
        # predicted depth so uncertain geometry does not smear colors behind it.
        depth = depth.lerp(parent_maps, source_weight)
    if mask is None:
        mask = depth[..., 1:]
    else:
        mask = mask * .65 + depth[..., 1:] * .35
    values = torch.cat((rgb, highpass, depth.flatten(0, 1).movedim(-1, 1), mask.flatten(0, 1).movedim(-1, 1)), 1)
    grid = torch.stack((xyz @ right.T, xyz @ up.T), -1).transpose(0, 1) / 1.08
    sampled = F.grid_sample(values, grid[:, :, None].repeat(b, 1, 1, 1), align_corners=False)
    sampled = sampled.reshape(b, count, 9, side, side, side)
    world_depth = (xyz @ forward.T).T.reshape(1, count, 1, side, side, side) / (2*np.sqrt(3)) + .5
    delta = world_depth - sampled[:,:,6:7]
    confidence = sampled[:,:,7:8] * sampled[:,:,8:9]
    visible = confidence * torch.exp(-delta.square() / .0012)
    weights = visible / visible.sum(1, keepdim=True).clamp_min(1e-5)
    rgb = (sampled[:, :, :3] * weights).sum(1)
    high = (sampled[:, :, 3:6] * weights).sum(1)
    free = (confidence * torch.sigmoid(-delta * 50 - 1.8)).amax(1)
    surface = visible.amax(1)
    silhouette = sampled[:,:,8:9].mean(1)
    agreement = sampled[:,:,8:9].amin(1)
    return torch.cat((rgb, high, free, surface, silhouette, agreement), 1)


def direct_texture(field,features,method,strength):
    """Transfer only color seen by the source cameras; retain opacity exactly."""
    color=field[...,:3]
    confidence=features[:,7:8].movedim(1,-1)
    if method=="rgb":
        correction=features[:,:3].movedim(1,-1)-color
    else:
        correction=features[:,3:6].movedim(1,-1)
    return torch.cat(((color+strength*confidence*correction).clamp(0,1),field[...,3:]),-1)


def blend_local_shape(base,prediction,strength):
    if strength==1:
        return prediction
    opacity=base[...,3:] if strength==0 else base[...,3:].lerp(prediction[...,3:],strength)
    return torch.cat((prediction[...,:3],opacity),-1)


def blend_novel_highpass(direct,refined,strength):
    """Retain the refined color/alpha while calibrating its high-frequency RGB."""
    if strength==1:
        return refined
    original=direct[...,:3].movedim(-1,1)
    current=refined[...,:3].movedim(-1,1)
    low=F.avg_pool2d(current,5,1,2)
    high_original=original-F.avg_pool2d(original,5,1,2)
    high_current=current-low
    rgb=(low+high_original.lerp(high_current,strength)).clamp(0,1).movedim(1,-1)
    return torch.cat((rgb,refined[...,3:]),-1)


class LocalDetail(nn.Module):
    """A context residual plus a native-resolution local color/shape correction."""

    def __init__(self):
        super().__init__()
        self.coarse = nn.Sequential(
            nn.Conv3d(4 + CHANNELS, 32, 3, padding=1), nn.SiLU(),
            nn.Conv3d(32, 32, 3, padding=1), nn.SiLU(),
            nn.Conv3d(32, 12, 3, padding=1), nn.SiLU(),
            nn.ConvTranspose3d(12, 8, 4, stride=2, padding=1), nn.SiLU(),
        )
        self.native = nn.Sequential(
            nn.Conv3d(4 + CHANNELS + 8, 16, 1), nn.SiLU(),
            nn.Conv3d(16, 16, 3, padding=1, groups=4), nn.SiLU(),
            nn.Conv3d(16, 7, 1),
        )
        nn.init.zeros_(self.native[-1].weight)
        nn.init.zeros_(self.native[-1].bias)

    def forward(self, field, features):
        logits = torch.logit(field.float().movedim(-1, 1).clamp(1e-5, 1 - 1e-5))
        x = torch.cat((logits, features), 1)
        context = self.coarse(F.avg_pool3d(x, 2))
        correction = self.native(torch.cat((x, context), 1)).float()
        output = (logits + correction[:, :4]).sigmoid()
        # A bounded per-channel transfer copies directly observed detail when
        # the learned gate and projected surface both support it.
        gate = correction[:, 4:].tanh() * features[:, 7:8]
        color = (output[:, :3] + gate * (features[:, :3] - output[:, :3])).clamp(0, 1)
        return torch.cat((color,output[:,3:]),1).movedim(1,-1)


class NovelDetailHead(nn.Module):
    """Refine a direct novel-view prediction with the rendered detail field."""

    def __init__(self):
        super().__init__()
        self.network=nn.Sequential(
            nn.Conv2d(14,48,3,padding=1),nn.SiLU(),
            nn.Conv2d(48,48,3,padding=1),nn.SiLU(),
            nn.Conv2d(48,32,3,padding=1),nn.SiLU(),
            nn.Conv2d(32,4,3,padding=1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self,direct,rendered):
        a=direct.movedim(-1,1).float()
        b=rendered.movedim(-1,1).float()
        high_a=a[:,:3]-F.avg_pool2d(a[:,:3],5,1,2)
        high_b=b[:,:3]-F.avg_pool2d(b[:,:3],5,1,2)
        residual=self.network(torch.cat((a,b,high_a,high_b),1)).float()
        return (torch.logit(a.clamp(1e-5,1-1e-5))+residual).sigmoid().movedim(1,-1)


def render_rgba(field,camera):
    rgb,alpha=pipeline.render_field(field,*camera,side=64,steps=48,return_alpha=True,alpha_aware=True)
    return torch.cat((rgb,alpha[...,None]),-1)


def local_errors(prediction, target):
    opacity = target[..., 3]
    error = prediction[..., 3] - opacity
    boundary = (F.max_pool3d(opacity[:,None],3,1,1) + F.max_pool3d(-opacity[:,None],3,1,1))[:,0]
    boundary_error = normalized_error(error.abs(), boundary)
    gradient = []
    for axis in (1,2,3):
        gradient.append(error.diff(dim=axis).abs().mean())
    geometry_detail = mean_tensors(gradient)
    color_detail = models.color.color_detail(prediction[..., :3] - target[..., :3], opacity)
    return boundary_error, geometry_detail, color_detail


def mean_tensors(values):
    return torch.stack(values).mean()


def view_detail(prediction, target, camera):
    predicted, mask = pipeline.render_field(prediction, *camera, side=64, steps=48, return_alpha=True, alpha_aware=True)
    with torch.no_grad():
        reference, alpha = pipeline.render_field(target, *camera, side=64, steps=48, return_alpha=True, alpha_aware=True)
    return image_detail(predicted,mask,reference,alpha)


def summarize_view_details(details):
    return dict(view_boundary_mae=float(mean_tensors([v[0] for v in details])),
                view_rgb_mae=float(mean_tensors([v[1] for v in details])),
                view_color_detail=float(mean_tensors([v[2] for v in details])),
                novel_view_boundary_mae=float(mean_tensors([v[0] for v in details[1:]])),
                novel_view_color_detail=float(mean_tensors([v[2] for v in details[1:]])),
                observed_view_color_detail=float(details[0][2]),
                view_highpass_mae=float(mean_tensors([v[3] for v in details])),
                novel_highpass_mae=float(mean_tensors([v[3] for v in details[1:]])),
                observed_highpass_mae=float(details[0][3]))


def image_detail(predicted,mask,reference,alpha):
    residual = predicted - reference
    edges = (F.max_pool2d(alpha[:,None],3,1,1) + F.max_pool2d(-alpha[:,None],3,1,1))[:,0]
    interior = -F.max_pool2d(-alpha[:,None],3,1,1)[:,0]
    channels=residual.movedim(-1,1)
    highpass=(channels-F.avg_pool2d(channels,5,1,2)).movedim(1,-1)
    return (
        normalized_error((mask - alpha).abs(), edges),
        models.color.weighted_error(residual, alpha),
        models.color.color_detail(residual, interior),
        models.color.weighted_error(highpass,interior),
    )


def pattern_field(field, seed, geometry=True, checker=None):
    """Introduce known local stripes/checkers and small missing surface patches."""
    rng = np.random.default_rng(seed)
    side = field.shape[1]
    axis = torch.linspace(-1, 1, side, device=field.device)
    xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1)
    output = field.clone()
    for i in range(len(field)):
        # Smooth and discrete bands span roughly 3–12 voxels, across varied axes.
        direction = torch.tensor(rng.normal(size=3), device=field.device, dtype=field.dtype)
        direction = F.normalize(direction, dim=0)
        frequency = float(rng.uniform(3, 8))
        stripes = ((xyz @ direction) * frequency + float(rng.uniform(-1,1))).floor().remainder(2)
        use_checker=checker if checker is not None else bool(i%2)
        if use_checker:
            second = torch.tensor(rng.normal(size=3), device=field.device, dtype=field.dtype)
            stripes = (stripes + ((xyz @ F.normalize(second, dim=0))*frequency).floor()).remainder(2)
        palette = field.new_tensor(rng.uniform(.1,.95,size=(2,3)))
        color = palette[0] * (1-stripes[...,None]) + palette[1] * stripes[...,None]
        output[i,...,:3] = field[i,...,:3].lerp(color, .8)
        if geometry:
            occupancy=field[i,...,3]>.5
            # Pick existing surface cells so the additions and cuts remain
            # attached to the object and preserve its large-scale proportions.
            interior=-F.max_pool3d(-occupancy.float()[None,None],3,1,1)[0,0]>.5
            boundary=torch.nonzero(occupancy & ~interior)
            if len(boundary):
                for feature in range(2):
                    center=axis[boundary[int(rng.integers(len(boundary)))]]
                    radius=float(rng.uniform(.055,.115))
                    patch=(xyz-center).square().sum(-1)<radius**2
                    if (feature+i)%2==0:
                        output[i,...,3]*=~patch
                    else:
                        output[i,...,3]=torch.maximum(output[i,...,3],patch.float()*.9)
    return output


def train(mode, geometry, deadline, steps=100000, batch=2, start_from=None):
    DETAIL.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    parent, depth, mask, fusion = geometry_models(geometry)
    network = LocalDetail().cuda()
    initial_texture_gate=0.
    if start_from:
        network.load_state_dict(torch.load(DETAIL / f"{start_from}.pt", weights_only=True, map_location="cpu")["state"])
    elif mode=="pixels":
        calibration=DETAIL/"texture-calibration.json"
        if calibration.is_file():
            settings=json.loads(calibration.read_text())["selected"]
            if all(value["method"]=="rgb" for value in settings.values()):
                initial_texture_gate=mean(value["strength"] for value in settings.values())
                with torch.no_grad():
                    network.native[-1].bias[4:].fill_(math.atanh(min(initial_texture_gate,.99)))
    optimizer = torch.optim.AdamW(network.parameters(), lr=.00015 if start_from else .0003, fused=True)
    novel_head=NovelDetailHead().cuda() if mode=="refine" else None
    novel_optimizer=torch.optim.AdamW(novel_head.parameters(),lr=.0003,fused=True) if novel_head is not None else None
    rows = TrainingRows()
    recipe=dict(mode=mode,geometry=geometry,parent=start_from,seed=SEED,batch_size=batch,
                deadline=deadline,max_steps=steps,parent_sha256=pipeline.training.digest(PARENT),
                dataset_sha256=rows.fields.digest,parameters=sum(p.numel() for p in network.parameters()),
                rate=.00015 if start_from else .0003,
                source_projection=mode!="local-loss",pattern_augmentation=mode in ("patterns","refine"),
                initial_texture_gate=initial_texture_gate,geometry_retention_loss=mode!="local-loss",
                novel_head_parameters=sum(p.numel() for p in novel_head.parameters()) if novel_head is not None else 0)
    write_json(ROOT/f"detail-{mode}-recipe.json",recipe)
    history = []
    novel_history=[]
    started = time.time()
    step = 0
    stopping=False
    def finish_current_step(_signal,_frame):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,finish_current_step)
    while step < steps and time.time() < deadline and not stopping:
        step += 1
        images, cameras, target = rows.batch(batch, multiple=step % 3 == 0)
        pattern_interval=3 if mode=="patterns" or start_from=="patterns" else 6
        patterned = mode in ("patterns", "refine") and step % pattern_interval == 0
        if patterned:
            target = pattern_field(target, SEED + step)
            images = torch.stack([pipeline.render_field(target, *camera, side=64, alpha_aware=True) for camera in cameras], 1)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            field, d, m = field_and_maps(parent, depth, mask, fusion, images, cameras)
        field = field.float()
        with torch.no_grad():
            features = native_projection(field, images, cameras, d, m, source_weight=.45 if mode == "refine" else .65) if mode != "local-loss" else field.new_zeros((len(field), CHANNELS, 64,64,64))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = network(field, features)
        objective = loss(prediction, target, orbit=step%4==0, visible_color_weight=.2, visible_detail_weight=.3)
        border, gradient, color = local_errors(prediction, target)
        objective = objective + .75*border + 5*gradient + .8*color
        if mode!="local-loss":
            # Preserve parent cells that already match the target, allowing
            # corrections where there is actual geometric or color error.
            accurate=(field[...,3]-target[...,3]).abs()<.08
            objective=objective+.5*normalized_error((prediction[...,3]-field[...,3]).abs(),accurate.float())
            predicted_coarse=F.avg_pool3d(prediction[...,3:4].movedim(-1,1),4)
            target_coarse=F.avg_pool3d(target[...,3:4].movedim(-1,1),4)
            objective=objective+.5*F.l1_loss(predicted_coarse,target_coarse)
        if step % 2 == 0:
            if mode=="local-loss":
                camera=cameras[0] if step%4==0 else CAMERAS[int(rows.rng.integers(len(CAMERAS)))]
            else:
                unobserved=[camera for camera in CAMERAS if camera not in cameras]
                camera=cameras[0] if step%6==0 else unobserved[int(rows.rng.integers(len(unobserved)))]
            silhouette, rgb_error, local_rgb,highpass = view_detail(prediction, target, camera)
            objective = objective + .6*silhouette + .5*rgb_error + 1.2*local_rgb + 1.4*highpass
        objective.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1)
        optimizer.step()
        if novel_head is not None:
            camera=CAMERAS[int(rows.rng.integers(len(CAMERAS)))]
            with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
                direct=parent.novel_views(parent.encode_images(images,cameras),[camera])[:,0]
                rendered=render_rgba(prediction.detach(),camera)
                reference=render_rgba(target,camera)
            novel_optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                refined=novel_head(direct,rendered)
            residual=refined[...,:3]-reference[...,:3]
            novel_objective=view_loss(refined,reference,detail=.5,overlap=.5)+.7*models.color.color_detail(residual,reference[...,3])
            novel_objective=novel_objective+image_detail(refined[...,:3],refined[...,3],reference[...,:3],reference[...,3])[3]
            novel_objective.backward()
            novel_optimizer.step()
            novel_history.append(float(novel_objective.detach()))
        history.append(float(objective.detach()))
        if step == 1 or step % 100 == 0:
            print(mode, step, "loss", round(mean(history[-100:]),4), "novel",round(mean(novel_history[-100:]),4) if novel_history else None,
                  "seconds", round(time.time()-started), flush=True)
        if step % 500 == 0:
            save(network, DETAIL / f"{mode}.pt", steps=step, mode=mode, geometry=geometry)
            if novel_head is not None:
                save(novel_head,DETAIL/"refine-novel.pt",steps=step,geometry=geometry)
    if step:
        save(network, DETAIL / f"{mode}.pt", steps=step, mode=mode, geometry=geometry)
        write_json(DETAIL / f"{mode}-training.json", dict(steps=step, history=history[::10], geometry=geometry, parent=start_from,
                                                        start=started, end=time.time(),novel_loss=novel_history[::10]))
        recipe.update(steps_completed=step,checkpoint_sha256=pipeline.training.digest(DETAIL/f"{mode}.pt"),
                      stopped_for_evaluation=stopping)
        if novel_head is not None:
            save(novel_head,DETAIL/"refine-novel.pt",steps=step,geometry=geometry)
            recipe["novel_checkpoint_sha256"]=pipeline.training.digest(DETAIL/"refine-novel.pt")
        write_json(ROOT/f"detail-{mode}-recipe.json",recipe)


def local_metrics(field, target, refs):
    scores = orbit_scores(field, target, refs)
    border, gradient, color = local_errors(field, target)
    views = [view_detail(field, target, camera) for camera in EVAL_CAMERAS]
    scores.update(boundary_mae=float(border), voxel_gradient_mae=float(gradient),
                  voxel_color_detail=float(color), view_boundary_mae=float(mean_tensors([v[0] for v in views])),
                  view_rgb_mae=float(mean_tensors([v[1] for v in views])),
                  view_color_detail=float(mean_tensors([v[2] for v in views])),
                  novel_view_color_detail=float(mean_tensors([v[2] for v in views[1:]])),
                  novel_view_boundary_mae=float(mean_tensors([v[0] for v in views[1:]])),
                  observed_view_color_detail=float(views[0][2]),
                  view_highpass_mae=float(mean_tensors([v[3] for v in views])),
                  novel_highpass_mae=float(mean_tensors([v[3] for v in views[1:]])),
                  observed_highpass_mae=float(views[0][3]))
    return scores


def embed_rows(rows):
    canvas = torch.cat([torch.cat([x.flip(0) for x in row],1) for row in rows],0)
    stream = BytesIO()
    Image.fromarray(pipeline.quantize(canvas).cpu().numpy()).save(stream, format="WEBP", quality=93)
    return "data:image/webp;base64,"+base64.b64encode(stream.getvalue()).decode()


def paired_detail(rows_by_cohort):
    rng=np.random.default_rng(SEED+101)
    summaries=[]
    for cohort,rows in rows_by_cohort.items():
        for count in sorted({row["sources"] for row in rows}):
            selected=[row for row in rows if row["sources"]==count]
            sample=rng.integers(len(selected),size=(2000,len(selected)))
            for mode in selected[0]["scores"]:
                if mode=="stage19":
                    continue
                metrics={}
                for metric in ("iou","orbit_iou","novel_highpass_mae","novel_view_color_detail","novel_view_boundary_mae"):
                    delta=np.array([row["scores"][mode][metric]-row["scores"]["stage19"][metric] for row in selected])
                    low,high=np.quantile(delta[sample].mean(1),(.025,.975))
                    metrics[metric]=dict(delta=float(delta.mean()),low=float(low),high=float(high))
                summaries.append(dict(cohort=cohort,sources=count,mode=mode,scenes=len(selected),metrics=metrics))
            for direct_key,label in (("direct_refined","direct-novel-head"),("direct_calibrated","direct-novel-highpass-calibrated"),("direct_image","direct-image-encoder")):
                if selected[0].get(direct_key) is None:
                    continue
                metrics={}
                for metric in ("novel_highpass_mae","novel_view_color_detail","novel_view_boundary_mae"):
                    delta=np.array([row[direct_key][metric]-row["direct_stage19"][metric] for row in selected])
                    low,high=np.quantile(delta[sample].mean(1),(.025,.975))
                    metrics[metric]=dict(delta=float(delta.mean()),low=float(low),high=float(high))
                summaries.append(dict(cohort=cohort,sources=count,mode=label,scenes=len(selected),metrics=metrics))
    return summaries


@torch.inference_mode()
def evaluate(geometry, variants, limit=None, tag=None):
    parent, depth, mask, fusion = geometry_models(geometry)
    from compact_cell_detail import load_cell_model,cell_storage,sparse_cell_payload,restore_cell_payload
    networks = {}
    for mode in variants:
        path = DETAIL / f"{mode}.pt"
        if path.is_file():
            if mode.startswith("cells"):
                network=load_cell_model(path)
            else:
                network=LocalDetail().cuda().eval()
                network.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["state"])
            networks[mode]=network
    has_cells=any(mode.startswith("cells") for mode in networks)
    counts=(1,3,0) if has_cells else (1,3)
    shape_calibration=None
    if tag=="final" and "cells-refine" in networks:
        shape_calibration=calibrate_cell_shape(geometry,parent,depth,mask,fusion,networks["cells-refine"])
    refined_mode=next((mode for mode in ("cells-refine","refine") if mode in networks),None)
    novel_head=None
    if refined_mode is not None and (DETAIL/"refine-novel.pt").is_file():
        novel_head=NovelDetailHead().cuda().eval()
        novel_head.load_state_dict(torch.load(DETAIL/"refine-novel.pt",weights_only=True,map_location="cpu")["state"])
    novel_calibration=None
    if tag=="final" and refined_mode=="cells-refine" and novel_head is not None:
        novel_calibration=calibrate_novel_highpass(geometry,parent,depth,mask,fusion,networks[refined_mode],novel_head)
    texture_path=DETAIL/"texture-calibration.json"
    calibrated=json.loads(texture_path.read_text())["selected"] if texture_path.is_file() else None
    results, gallery, mask_gallery = {}, [], []
    cell_replay={}
    cohorts = (("held_out",held_out_examples), ("fresh",fresh_examples), ("patterned",fresh_examples))
    if has_cells:
        cohorts+=(("checkered",fresh_examples),)
    for cohort, factory in cohorts:
        result=[]
        cache_cohort = "fresh" if cohort in ("patterned","checkered") else cohort
        examples=list(evaluation_examples(cache_cohort,factory))
        indices=np.linspace(0,len(examples)-1,min(limit,len(examples)),dtype=int) if limit is not None else range(len(examples))
        for i,index in enumerate(indices):
            group,name,field,rgb=examples[index]
            target=field[None].cuda()
            if cohort in ("patterned","checkered"):
                target=pattern_field(target, SEED + (950000 if cohort=="checkered" else 900000) + i,checker=cohort=="checkered")
                source=pipeline.render_field(target,*pipeline.ISO,side=64,alpha_aware=True)
            else:
                source=source_image(target,rgb,"cuda")
            refs=[pipeline.render_field(target,*camera,side=40,steps=48,return_alpha=True) for camera in CAMERAS]
            for count in counts:
                cameras=(pipeline.ISO,) if count==1 else (pipeline.ISO,(0,0),(90,0))
                if count==0:
                    images=torch.stack([pipeline.render_field(target,*camera,side=64,alpha_aware=True) for camera in cameras],1)
                    common=parent.encode(target)
                else:
                    images=torch.stack([source,*[pipeline.render_field(target,*camera,side=64) for camera in cameras[1:]]],1)
                    common=parent.encode_images(images,cameras)
                original=parent.reconstruct(common,True,cameras[0])
                direct=parent.novel_views(common,EVAL_CAMERAS)
                direct_detail=[]
                for view,camera in zip(direct.unbind(1),EVAL_CAMERAS,strict=True):
                    reference,alpha=pipeline.render_field(target,*camera,side=64,steps=48,return_alpha=True,alpha_aware=True)
                    direct_detail.append(image_detail(view[...,:3],view[...,3],reference,alpha))
                direct_metrics=summarize_view_details(direct_detail)
                if count==0:
                    field=original
                    d=depth.render(depth.from_parent_latent(common,parent),cameras) if depth is not None else None
                    m=mask.render(mask.from_parent_latent(common,parent),cameras) if mask is not None else None
                else:
                    field,d,m=field_and_maps(parent,depth,mask,fusion,images,cameras)
                predictions={"stage19":original}
                storage={}
                mask_scores={}
                if geometry not in ("stage19","stage19-mask-lift"):
                    predictions[geometry]=field
                pixels=native_projection(field,images,cameras,d,m)
                if calibrated is not None:
                    setting=calibrated[str(count or 3)]
                    predictions["direct-texture"]=direct_texture(field,pixels,setting["method"],setting["strength"])
                for mode,network in networks.items():
                    features = torch.zeros_like(pixels) if mode=="local-loss" else pixels
                    if mode in ("refine","cells-refine","cells-image"):
                        observed_mask=network.refined_source_mask(field,images,cameras,m) if mode.startswith("cells") else m
                        features=native_projection(field,images,cameras,d,observed_mask,source_weight=.45)
                        if mode=="cells-refine" and network.source_mask_detail:
                            reference_mask=torch.stack([pipeline.render_field(target,*camera,side=64,steps=48,return_alpha=True,alpha_aware=True)[1] for camera in cameras],1)[...,None]
                            parent_mask=m if m is not None else torch.stack([depth_target(field,camera,side=64)[...,1:] for camera in cameras],1)
                            parent_mask=F.interpolate(parent_mask.flatten(0,1).movedim(-1,1).float(),size=(64,64),mode="bilinear",align_corners=False).movedim(1,-1).unflatten(0,reference_mask.shape[:2])
                            edges=(F.max_pool2d(reference_mask.flatten(0,1).movedim(-1,1),3,1,1)+F.max_pool2d(-reference_mask.flatten(0,1).movedim(-1,1),3,1,1)).movedim(1,-1).unflatten(0,reference_mask.shape[:2])
                            target_binary=reference_mask>=.5
                            for label,mask_value in (("prior",parent_mask),("refined",observed_mask)):
                                binary=mask_value>=.5
                                mask_scores[label]=dict(iou=float((binary&target_binary).sum()/(binary|target_binary).sum().clamp_min(1)),contour=float(((mask_value-reference_mask).abs()*edges).sum()/edges.sum().clamp_min(1)))
                            if i<2 and count==1:
                                mask_gallery.append((cohort,name,embed_rows([[images[0,0],reference_mask[0,0].expand(-1,-1,3),parent_mask[0,0].expand(-1,-1,3),observed_mask[0,0].expand(-1,-1,3)]])))
                    if mode.startswith("cells"):
                        projected=network.project_features(parent,field,features,common,cameras[0])
                        code=network.encode_cells(field,projected,common,target if count==0 else None)
                        predictions[mode]=network.decode_cells(field,common,code)
                        storage[mode]=cell_storage(code)
                        if mode=="cells-refine" and shape_calibration is not None:
                            prior_features=native_projection(field,images,cameras,d,m,source_weight=.45)
                            prior_features=network.project_features(parent,field,prior_features,common,cameras[0])
                            predictions[mode+"-prior-mask"]=network(field,prior_features,common,target if count==0 else None)
                            setting=shape_calibration["selected"].get(str(count),dict(mask="refined",strength=1.))
                            source_prediction=predictions[mode+"-prior-mask"] if setting["mask"]=="prior" else predictions[mode]
                            predictions[mode+"-calibrated"]=blend_local_shape(field,source_prediction,setting["strength"])
                        if network.novel_evidence and ((mode==tag and tag in ("cells-patterns","cells-stable")) or (mode=="cells-image" and tag=="cells-image-views")):
                            for view_count in (0,4,8):
                                alternate=network.project_features(parent,field,features,common,cameras[0],view_count)
                                predictions[f"{mode}-views{view_count}"]=network(field,alternate,common,target if count==0 else None)
                        if mode=="cells-refine" and tag=="final":
                            # Compare resolution using the same rendered source
                            # images and the same downsampled global latent.
                            native=torch.stack([pipeline.render_field(target,*camera,side=128,steps=64,alpha_aware=True) for camera in cameras],1)
                            low=F.avg_pool2d(native.flatten(0,1).movedim(-1,1),2).movedim(1,-1).unflatten(0,native.shape[:2])
                            if count==0:
                                native_base,native_common,native_depth,native_mask=field,common,d,m
                            else:
                                native_common=parent.encode_images(low,cameras)
                                native_base,native_depth,native_mask=field_and_maps(parent,depth,mask,fusion,low,cameras)
                            for resolution,source_pixels in ((64,low),(128,native)):
                                resolution_mask=network.refined_source_mask(native_base,source_pixels,cameras,native_mask)
                                lifted=native_projection(native_base,source_pixels,cameras,native_depth,resolution_mask,source_weight=.45)
                                lifted=network.project_features(parent,native_base,lifted,native_common,cameras[0])
                                predictions[f"{mode}-render{resolution}"]=network(native_base,lifted,native_common,target if count==0 else None)
                        if mode not in cell_replay and count==1 and cohort=="held_out":
                            # Quantize the global code before cell encoding, then
                            # replay from just that code and the sparse cell array.
                            quantized=common.half().float()
                            replay_base=parent.reconstruct(quantized,True,cameras[0])
                            replay_features=network.project_features(parent,replay_base,features,quantized,cameras[0])
                            code=network.encode_cells(replay_base,replay_features,quantized)
                            indices_,values=sparse_cell_payload(code)
                            restored=restore_cell_payload(indices_,values,common.device)
                            assert torch.equal(code,restored)
                            pred=network.decode_cells(replay_base,quantized,code).half()
                            replay=network.decode_cells(replay_base,quantized,restored).half()
                            if not torch.equal(pred,replay):
                                raise RuntimeError("Replayed local cell codes changed the decoded field")
                            archive=DETAIL/f"{mode}{'-views' if tag=='cells-image-views' else ''}-sample-latent.npz"
                            metadata=dict(parent_sha256=pipeline.training.digest(PARENT),
                                          cell_sha256=pipeline.training.digest(DETAIL/f"{mode}.pt"),
                                          source_camera=cameras[0],cell_side=63,channels=network.channels)
                            np.savez_compressed(archive,global_latent=quantized[0].half().cpu().numpy(),
                                                indices=indices_,values=values,metadata=json.dumps(metadata))
                            cell_replay[mode]=dict(archive_bytes=archive.stat().st_size,exact_fp16_field=True,**metadata)
                    else:
                        predictions[mode]=network(field,features)
                    predictions[mode+"-color-only"]=torch.cat((predictions[mode][...,:3],field[...,3:]),-1)
                scores={mode:local_metrics(pred,target,refs) for mode,pred in predictions.items()}
                refined_direct_metrics=None
                calibrated_direct_metrics=None
                image_direct_metrics=None
                refined_views=[]
                calibrated_views=[]
                image_views=[]
                if novel_head is not None:
                    detail_views=[]
                    for view,camera in zip(direct.unbind(1),EVAL_CAMERAS,strict=True):
                        refined=novel_head(view,render_rgba(predictions[refined_mode],camera))
                        refined_views.append(refined)
                        reference=render_rgba(target,camera)
                        detail_views.append(image_detail(refined[...,:3],refined[...,3],reference[...,:3],reference[...,3]))
                    refined_direct_metrics=summarize_view_details(detail_views)
                    if novel_calibration is not None:
                        strength=novel_calibration["selected"].get(str(count),1.)
                        calibrated_views=[blend_novel_highpass(view,refined,strength) for view,refined in zip(direct.unbind(1),refined_views,strict=True)]
                        calibrated_metrics=[image_detail(view[...,:3],view[...,3],reference[...,:3],reference[...,3])
                            for view,reference in zip(calibrated_views,[render_rgba(target,camera) for camera in EVAL_CAMERAS],strict=True)]
                        calibrated_direct_metrics=summarize_view_details(calibrated_metrics)
                    if "cells-image" in predictions:
                        strength=novel_calibration["selected"].get(str(count),1.) if novel_calibration is not None else 1.
                        image_views=[blend_novel_highpass(view,novel_head(view,render_rgba(predictions["cells-image"],camera)),strength) for view,camera in zip(direct.unbind(1),EVAL_CAMERAS,strict=True)]
                        image_direct_metrics=summarize_view_details([image_detail(view[...,:3],view[...,3],reference[...,:3],reference[...,3]) for view,reference in zip(image_views,[render_rgba(target,camera) for camera in EVAL_CAMERAS],strict=True)])
                result.append(dict(name=name,group=group,sources=count,scores=scores,direct_stage19=direct_metrics,
                                   direct_refined=refined_direct_metrics,direct_calibrated=calibrated_direct_metrics,direct_image=image_direct_metrics,cell_storage=storage,observed_masks=mask_scores))
                if (i<3 and count==1) or (i<2 and count==0):
                    render_cameras=(pipeline.ISO,(90,0),(180,0))
                    image=embed_rows([[pipeline.render_field(value,*c,side=128,alpha_aware=True)[0] for c in render_cameras]
                                      for value in (target,*predictions.values())])
                    direct_panel=None
                    if refined_views:
                        direct_rows=[[render_rgba(target,c)[0,...,:3] for c in EVAL_CAMERAS[:3]],
                                                 [x[...,:3] for x in direct[0,:3]],
                                                 [x[0,...,:3] for x in refined_views[:3]]]
                        if calibrated_views:
                            direct_rows.append([x[0,...,:3] for x in calibrated_views[:3]])
                        if image_views:
                            direct_rows.append([x[0,...,:3] for x in image_views[:3]])
                        direct_panel=embed_rows(direct_rows)
                    gallery.append((cohort,f"{name} ({'voxel input' if count==0 else 'one image'})",list(predictions),image,direct_panel))
            if i%10==0:
                print("detail eval",cohort,i,flush=True)
        results[cohort]=result
    metrics=("iou","orbit_iou","orbit_rgb_mae","boundary_mae","voxel_gradient_mae","voxel_color_detail","view_boundary_mae","view_rgb_mae","view_color_detail","novel_view_color_detail",
             "novel_view_boundary_mae","observed_view_color_detail","view_highpass_mae","novel_highpass_mae","observed_highpass_mae")
    summary={cohort:{str(count):{mode:{metric:mean(row["scores"][mode][metric] for row in rows if row["sources"]==count)
              for metric in metrics} for mode in rows[0]["scores"]} for count in counts} for cohort,rows in results.items()}
    tag=tag or "-".join(variants)
    direct_summary={cohort:{str(count):{metric:mean(row["direct_stage19"][metric] for row in rows if row["sources"]==count)
                   for metric in rows[0]["direct_stage19"]} for count in counts} for cohort,rows in results.items()}
    refined_summary=None
    if novel_head is not None:
        refined_summary={cohort:{str(count):{metric:mean(row["direct_refined"][metric] for row in rows if row["sources"]==count)
                         for metric in rows[0]["direct_refined"]} for count in counts} for cohort,rows in results.items()}
    calibrated_direct_summary=None
    if novel_calibration is not None:
        calibrated_direct_summary={cohort:{str(count):{metric:mean(row["direct_calibrated"][metric] for row in rows if row["sources"]==count)
                         for metric in rows[0]["direct_calibrated"]} for count in counts} for cohort,rows in results.items()}
    image_direct_summary=None
    if "cells-image" in networks and novel_head is not None:
        image_direct_summary={cohort:{str(count):{metric:mean(row["direct_image"][metric] for row in rows if row["sources"]==count)
                         for metric in rows[0]["direct_image"]} for count in counts} for cohort,rows in results.items()}
    window_path=ROOT/"window.json"
    window=json.loads(window_path.read_text()) if window_path.is_file() else {}
    geometry_storage=window.get("phases",{}).get("geometry-selection",{}).get("storage",{})
    checkpoints={mode:dict(bytes=(DETAIL/f"{mode}.pt").stat().st_size,sha256=pipeline.training.digest(DETAIL/f"{mode}.pt"))
                 for mode in networks}
    if novel_head is not None:
        checkpoints["refine-novel"]=dict(bytes=(DETAIL/"refine-novel.pt").stat().st_size,sha256=pipeline.training.digest(DETAIL/"refine-novel.pt"))
    record=dict(summary=summary,direct_stage19=direct_summary,direct_refined=refined_summary,
                rows=results,geometry=geometry,variants=variants,limit=limit,paired=paired_detail(results),
                parent_sha256=pipeline.training.digest(PARENT),geometry_storage=geometry_storage,checkpoints=checkpoints,
                texture_calibration=calibrated,cell_replay=cell_replay)
    if shape_calibration is not None:
        record["shape_calibration"]=shape_calibration
    if novel_calibration is not None:
        record.update(novel_calibration=novel_calibration,direct_calibrated=calibrated_direct_summary)
    if image_direct_summary is not None:
        record["direct_image"]=image_direct_summary
    mask_summary={}
    if refined_mode=="cells-refine" and networks[refined_mode].source_mask_detail:
        mask_summary={cohort:{str(count):{mode:{metric:mean(row["observed_masks"][mode][metric] for row in rows if row["sources"]==count)
                         for metric in ("iou","contour")} for mode in ("prior","refined")} for count in counts} for cohort,rows in results.items()}
        record["observed_mask_summary"]=mask_summary
    write_json(DETAIL/f"{tag}-evaluation.json",record)
    table="".join(f"<tr><td>{cohort}</td><td>{'Voxel' if count=='0' else count}</td><td>{mode}</td><td>{v['iou']:.2%}</td><td>{v['orbit_iou']:.2%}</td><td>{v['view_rgb_mae']:.4f}</td><td>{v['view_color_detail']:.4f}</td><td>{v['view_boundary_mae']:.4f}</td><td>{v['novel_view_color_detail']:.4f}</td><td>{v['novel_view_boundary_mae']:.4f}</td><td>{v['novel_highpass_mae']:.4f}</td><td>{v['voxel_color_detail']:.4f}</td></tr>"
                   for cohort,groups in summary.items() for count,group in groups.items() for mode,v in group.items())
    view_variants={"Stage 19":direct_summary}
    if refined_summary is not None:
        view_variants["Refined novel view"]=refined_summary
    if calibrated_direct_summary is not None:
        view_variants["Refined novel view, calibrated highpass"]=calibrated_direct_summary
    if image_direct_summary is not None:
        view_variants["Dedicated image encoder, reused novel head"]=image_direct_summary
    direct_table="".join(f"<tr><td>{cohort}</td><td>{count}</td><td>{mode}</td><td>{v['observed_view_color_detail']:.4f}</td><td>{v['novel_view_color_detail']:.4f}</td><td>{v['novel_view_boundary_mae']:.4f}</td><td>{v['novel_highpass_mae']:.4f}</td></tr>"
                         for mode,cohorts in view_variants.items() for cohort,group in cohorts.items() for count,v in group.items())
    weight_table="".join(f"<tr><td>{mode}</td><td>{v['bytes']/1e6:.3f} MB</td><td>{(geometry_storage.get('checkpoint_bytes',PARENT.stat().st_size)+v['bytes']+(checkpoints.get(refined_mode,{}).get('bytes',0) if mode=='refine-novel' else 0))/1e6:.2f} MB</td></tr>"
                         for mode,v in checkpoints.items())
    diagram="<div style='display:flex;gap:12px;flex-wrap:wrap'>"+"".join(
        f"<div style='padding:12px;border:1px solid #aab7b0;flex:1'><b>{name}</b><br>{description}</div>"
        for name,description in (("Inputs","1 or 3 posed RGB images"),
             ("Frozen geometry",f"Stage 19 shared latent, {escape(geometry)} route"),
             ("Native evidence","64³ projected actual RGB, highpass color, depth/mask visibility"),
             ("Context and detail","32³ convolutional context + 64³ local color/opacity residual"),
             ("Novel-view head","Optional direct RGBA + rendered detail field → 64² refinement")))+"</div>"
    cell_html=""
    if has_cells:
        cell_diagram=(("Encoder inputs","RGB sources + predicted views, or actual 64³ RGBα voxels"),
            ("Global latent","Stage 19, 26,624 values; global and spatial context"),
            ("Local encoder","63³ cells × four or eight values; eight RGBA corners per cell"),
            ("Stored representation","Global FP16 + occupied-cell indices and FP16 codes"),
            ("Local decoder","Global context + local codes → eight corner residuals → 64³ field"),
            ("Output","Reconstructed voxel grid and novel rendered views"))
        diagram+="<h2>Local latent architecture</h2><div style='display:flex;gap:12px;flex-wrap:wrap'>"+"".join(f"<div style='padding:12px;border:1px solid #aab7b0;flex:1'><b>{name}</b><br>{description}</div>" for name,description in cell_diagram)+"</div>"
        cell_rows=""
        for cohort,rows in results.items():
            for count in counts:
                selected=[row for row in rows if row["sources"]==count]
                for mode in networks:
                    if not mode.startswith("cells"):continue
                    storage=[row["cell_storage"][mode] for row in selected]
                    cell_rows+=f"<tr><td>{cohort}</td><td>{'Voxel' if count==0 else count}</td><td>{mode}</td><td>{storage[0]['dense_values']:,}</td><td>{mean(x['active_cells'] for x in storage):,.0f}</td><td>{mean(x['sparse_bytes'] for x in storage)/1024:.1f} KiB</td></tr>"
        generated_architecture=" The eight-channel continuation independently projects generated RGB, high-frequency color and silhouette evidence from zero, four, eight or twelve candidate views. Its default benchmark uses twelve generated views; same-checkpoint view-count ablations carry their count in the row label." if any(getattr(network,"novel_evidence",False) for network in networks.values()) else ""
        if "cells-refine" in networks and tag=="final":
            generated_architecture+=" The render64 and render128 rows compare the same source-camera render at two pixel resolutions, with an identical downsampled global code; only the local pixel projection changes. The standard image rows use the original 64² benchmark source."
        if "cells-image" in networks:
            generated_architecture+=" The image-only continuation duplicates and trains the RGB-input cell encoder, freezing the original voxel encoder, global/spatial context, decoder and source mask weights. Both encoders use the same sparse local code format and decoder."
        cell_html=f"<h2>63³ separately encoded local cells</h2><p>250,047 cells each encode eight adjacent RGBA corner samples, projected source evidence and the original shared latent context. A decoder scatters cell-local residuals into the 64³ vertex grid and averages shared-corner contributions. The original global 26,624-value code remains available; cell codes are sparse around occupied geometry. Decoding a saved sparse cell code and global code does not require the source images.{generated_architecture}</p><table><tr><th>Cohort</th><th>Input</th><th>Mode</th><th>Dense cell values</th><th>Average active cells</th><th>Average sparse FP16+index storage</th></tr>{cell_rows}</table><p>Sample compressed global+local archives: {', '.join(f'{mode} {v["archive_bytes"]/1024:.1f} KiB (exact FP16 replay)' for mode,v in cell_replay.items())}.</p>"
    paired_table="".join(f"<tr><td>{v['cohort']}</td><td>{v['sources']}</td><td>{v['mode']}</td><td>{v['metrics']['novel_highpass_mae']['delta']:+.4f} [{v['metrics']['novel_highpass_mae']['low']:+.4f}, {v['metrics']['novel_highpass_mae']['high']:+.4f}]</td><td>{v['metrics']['novel_view_boundary_mae']['delta']:+.4f}</td></tr>" for v in record["paired"])
    page=f"""<!doctype html><meta charset=utf-8><title>Local color and shape reconstruction</title>
    <style>body{{font:16px system-ui;max-width:1200px;margin:2rem auto}}table{{border-collapse:collapse}}td,th{{padding:.5rem;border-bottom:1px solid #ccc}}img{{width:100%;max-width:760px}}</style>
    <h1>Local color and shape reconstruction</h1><p>The direct-texture control transfers RGB or highpass color through predicted source visibility, without changing voxel opacity. Color-only variants reuse each learned checkpoint's RGB prediction and preserve the original field opacity exactly. Its strength is calibrated on seen scenes. Stage 19 field → geometry evidence (if selected) → 64³ pixel-aligned actual source RGB, highpass and visibility → 32³ contextual convolution and native 64³ color/shape correction. Local losses compare occupied-cell RGB gradients, silhouette edges and surface boundary error. Patterned test objects use a separate fixed seed and known stripes/checkers, small notches and attached surface protrusions.</p>
    {diagram}{cell_html}<h2>Model sizes</h2><table><tr><th>Variant</th><th>Added FP16 checkpoint</th><th>Total checkpoint files</th></tr>{weight_table}</table>
    <table><tr><th>Cohort</th><th>Sources</th><th>Model</th><th>Voxel IoU</th><th>Orbit IoU</th><th>View color MAE ↓</th><th>View color detail ↓</th><th>View contour MAE ↓</th><th>Novel color detail ↓</th><th>Novel contour MAE ↓</th><th>Novel highpass MAE ↓</th><th>Voxel color detail ↓</th></tr>{table}</table>
    <h2>Direct novel-view reconstruction</h2><p>The final trial additionally learns a small 2D residual head that combines the original view generator with rendered detail voxels.</p><table><tr><th>Cohort</th><th>Sources</th><th>Model</th><th>Observed color detail ↓</th><th>Novel color detail ↓</th><th>Novel contour MAE ↓</th><th>Novel highpass MAE ↓</th></tr>{direct_table}</table>
    <h2>Paired local-detail changes</h2><p>Changes against the corresponding stage 19 voxel or direct rendering, with 95% paired scene-bootstrap intervals for high-frequency color error. Lower errors are better.</p>
    <table><tr><th>Cohort</th><th>Sources</th><th>Variant</th><th>Novel highpass error change</th><th>Novel contour error change</th></tr>{paired_table}</table>"""
    if mask_summary:
        mask_rows="".join(f"<tr><td>{cohort}</td><td>{'Voxel' if count=='0' else count}</td><td>{v['prior']['iou']:.2%}</td><td>{v['refined']['iou']:.2%}</td><td>{v['prior']['contour']:.4f}</td><td>{v['refined']['contour']:.4f}</td></tr>" for cohort,routes in mask_summary.items() for count,v in routes.items())
        page+=f"<h2>Observed-image silhouette refinement</h2><p>A small native-resolution RGB and highpass mask residual is trained against the observed alpha and contour, anchored to the existing geometry prior.</p><table><tr><th>Cohort</th><th>Sources</th><th>Prior IoU</th><th>Refined IoU</th><th>Prior contour MAE</th><th>Refined contour MAE</th></tr>{mask_rows}</table>"
        for cohort,name,panel in mask_gallery:
            page+=f'<h3>{escape(cohort)} · {escape(name)}</h3><p>Source RGB, reference silhouette, prior mask and refined mask.</p><img style="max-width:520px" src="{panel}">'
    if shape_calibration is not None:
        one,three=(shape_calibration["selected"][str(count)] for count in (1,3))
        page+=f"<h2>Image-input local shape calibration</h2><p>On eight seen scenes, select the prior or refined source mask and a scalar between zero and one for the local opacity correction. One-source: {one['mask']} mask, strength {one['strength']:.2f}; three-source: {three['mask']} mask, strength {three['strength']:.2f}. The held-out, fresh and patterned comparisons above use these fixed settings; voxel input uses the full local shape correction.</p>"
    if novel_calibration is not None:
        page+=f"<h2>Direct novel-view highpass calibration</h2><p>Seen scenes select whether the refined direct view retains the original generator's high-frequency RGB or its own learned high-frequency prediction. One-image refined highpass strength {novel_calibration['selected']['1']:.2f}; three-image strength {novel_calibration['selected']['3']:.2f}. The refined low-frequency RGB and alpha are retained.</p>"
    for cohort,name,labels,image,direct_panel in gallery:
        page+=f'<h3>{escape(cohort)} · {escape(name)}</h3><p>Rows: target, {escape(", ".join(labels))}. Columns: observed and two novel angles.</p><img src="{image}">'
        if direct_panel:
            extra=", calibrated highpass" if novel_calibration is not None else ""
            if image_direct_summary is not None:
                extra+=", dedicated image encoder with reused head"
            page+=f'<p>Direct novel-view rows: reference, stage 19, refined novel view{extra}.</p><img src="{direct_panel}">'
    write_html(DETAIL/f"{tag}.html",page)
    publish_update("local-detail-view-count" if tag=="cells-image-views" else "local-detail",page,record)
    append(dict(event="diagnostic", description=f"Compact local detail: {tag}", evidence=summary))
    print(summary,flush=True)
    if tag=="final":
        photo_gallery(geometry,variants)


@torch.inference_mode()
def photo_gallery(geometry, variants, directory=None):
    """Compare actual unseen photos without claiming unavailable ground truth."""
    from PIL import ImageOps
    from novel_view_internet_report import prepare_photo, image_tag
    from compact_latent import EXPERIMENT,offset_cameras
    directory = directory or ROOT / "photo-inputs"
    if not (directory/"sources.json").is_file():
        print("External photo inputs unavailable",flush=True)
        return
    parent, depth, mask, fusion = geometry_models(geometry)
    networks = {}
    from compact_cell_detail import load_cell_model
    for mode in variants:
        if mode.startswith("cells"):
            network=load_cell_model(DETAIL/f"{mode}.pt")
        else:
            network=LocalDetail().cuda().eval()
            network.load_state_dict(torch.load(DETAIL/f"{mode}.pt",weights_only=True,map_location="cpu")["state"])
        networks[mode]=network
    refined_mode=next((mode for mode in ("cells-refine","refine") if mode in networks),None)
    novel_head=None
    if refined_mode is not None and (DETAIL/"refine-novel.pt").is_file():
        novel_head=NovelDetailHead().cuda().eval()
        novel_head.load_state_dict(torch.load(DETAIL/"refine-novel.pt",weights_only=True,map_location="cpu")["state"])
    texture_path=DETAIL/"texture-calibration.json"
    calibrated=json.loads(texture_path.read_text())["selected"] if texture_path.is_file() else None
    shape_path=DETAIL/"cell-shape-calibration.json"
    shape_calibration=json.loads(shape_path.read_text())["selected"] if "cells-refine" in networks and shape_path.is_file() else None
    novel_path=DETAIL/"cell-novel-calibration.json"
    novel_calibration=json.loads(novel_path.read_text())["selected"] if refined_mode=="cells-refine" and novel_path.is_file() else None
    cameras=offset_cameras(pipeline.ISO,12,"rings")
    parts=["<h1>Geometry and local-detail experiments on the same real photographs</h1>",
           "<p>Unseen real RGB inputs, twelve evenly spaced camera offsets on two elevation rings. These images provide qualitative comparisons; no unseen-side ground truth is available.</p>"]
    for entry in json.loads((directory/"sources.json").read_text()):
        with Image.open(directory/(entry["id"]+".jpg")) as file:
            photo=ImageOps.exif_transpose(file).convert("RGB")
        thumb=photo.copy();thumb.thumbnail((250,250))
        prepared=prepare_photo(photo)
        prepared_native=prepare_photo(photo,128)
        image=torch.from_numpy(np.asarray(prepared)[::-1].copy()).cuda()[None,None].float()/255
        image_native=torch.from_numpy(np.asarray(prepared_native)[::-1].copy()).cuda()[None,None].float()/255
        source_cameras=(pipeline.ISO,)
        latent=parent.encode_images(image,source_cameras)
        field,d,m=field_and_maps(parent,depth,mask,fusion,image,source_cameras)
        base=parent.reconstruct(latent,True)
        predictions={"Stage 19 voxel reconstruction":base}
        if geometry not in ("stage19","stage19-mask-lift"):
            predictions[geometry]=field
        pixels=native_projection(field,image,source_cameras,d,m)
        if calibrated is not None:
            setting=calibrated["1"]
            predictions["direct-texture"]=direct_texture(field,pixels,setting["method"],setting["strength"])
        for mode,network in networks.items():
            features=torch.zeros_like(pixels) if mode=="local-loss" else pixels
            if mode in ("refine","cells-refine","cells-image"):
                observed_mask=network.refined_source_mask(field,image,source_cameras,m) if mode.startswith("cells") else m
                features=native_projection(field,image,source_cameras,d,observed_mask,source_weight=.45)
            if mode.startswith("cells"):
                features=network.project_features(parent,field,features,latent,source_cameras[0])
                predictions[mode]=network(field,features,latent)
                if mode=="cells-refine" and shape_calibration is not None:
                    prior_features=native_projection(field,image,source_cameras,d,m,source_weight=.45)
                    prior_features=network.project_features(parent,field,prior_features,latent,source_cameras[0])
                    predictions[mode+"-prior-mask"]=network(field,prior_features,latent)
                    setting=shape_calibration["1"]
                    source_prediction=predictions[mode+"-prior-mask"] if setting["mask"]=="prior" else predictions[mode]
                    predictions[mode+"-calibrated"]=blend_local_shape(field,source_prediction,setting["strength"])
                if mode in ("cells-refine","cells-image"):
                    native_mask=network.refined_source_mask(field,image_native,source_cameras,m)
                    native=native_projection(field,image_native,source_cameras,d,native_mask,source_weight=.45)
                    native=network.project_features(parent,field,native,latent,source_cameras[0])
                    predictions[mode+"-native128"]=network(field,native,latent)
            else:
                predictions[mode]=network(field,features)
            predictions[mode+"-color-only"]=torch.cat((predictions[mode][...,:3],field[...,3:]),-1)
        direct_rgba=parent.novel_views(latent,cameras)
        rows=[list(direct_rgba[0,...,:3])]
        rows.extend([pipeline.render_field(value,*camera,side=64,alpha_aware=True)[0] for camera in cameras] for value in predictions.values())
        labels=["Stage 19 direct novel views",*predictions]
        if novel_head is not None:
            refined=[novel_head(direct_rgba[:,i],render_rgba(predictions[refined_mode],camera)) for i,camera in enumerate(cameras)]
            rows.append([view[0,...,:3] for view in refined])
            labels.append("Refined direct novel views")
            if novel_calibration is not None:
                rows.append([blend_novel_highpass(original,view,novel_calibration["1"])[0,...,:3] for original,view in zip(direct_rgba.unbind(1),refined,strict=True)])
                labels.append("Refined direct novel views, calibrated highpass")
            if "cells-image" in predictions:
                strength=novel_calibration["1"] if novel_calibration is not None else 1.
                rows.append([blend_novel_highpass(original,novel_head(original,render_rgba(predictions["cells-image"],camera)),strength)[0,...,:3] for original,camera in zip(direct_rgba.unbind(1),cameras,strict=True)])
                labels.append("Dedicated image encoder, reused direct novel-view head")
        panel=embed_rows(rows)
        labels=", ".join(labels)
        native_input=image_tag(prepared_native,"128×128 local projection input","input") if "cells-refine" in networks else ""
        parts.append(f'<article><h2>{escape(entry["title"])}</h2><p>{escape(entry["credit"])} · <a href="{escape(entry["source"],quote=True)}">Original CC0 photo</a></p>{image_tag(thumb,"Original photo","photo")}{image_tag(prepared,"64×64 actual input","input")}{native_input}<p>Rows: {escape(labels)}.</p><img style="width:100%;max-width:760px" src="{panel}"></article>')
        print("Real-photo detail",entry["id"],flush=True)
    section="<!-- local-detail-photos-start -->"+"".join(parts)+"<!-- local-detail-photos-end -->"
    report=EXPERIMENT/"stage-19-internet-objects.html"
    page=report.read_text()
    if "<!-- local-detail-photos-start -->" in page:
        page=page[:page.index("<!-- local-detail-photos-start -->")]+section+page[page.index("<!-- local-detail-photos-end -->")+len("<!-- local-detail-photos-end -->"):]
    else:
        page=page.replace("</main>",section+"</main>",1)
    write_html(report,page)


@torch.inference_mode()
def calibrate_novel_highpass(geometry,parent,depth,mask,fusion,network,head,limit=8,persist=True):
    """Select direct high-frequency blending on training scenes only."""
    from seen_comparison import examples as seen_examples
    scenes=list(evaluation_examples("seen",seen_examples))
    rows=[]
    strengths=(0.,.25,.5,.75,1.)
    device=next(parent.parameters()).device
    for index in np.linspace(0,len(scenes)-1,min(limit,len(scenes)),dtype=int):
        _,name,target,rgb=scenes[index]
        target=target[None].to(device)
        source=source_image(target,rgb,device)
        references=[render_rgba(target,camera) for camera in EVAL_CAMERAS]
        for count in (1,3):
            cameras=(pipeline.ISO,) if count==1 else (pipeline.ISO,(0,0),(90,0))
            images=torch.stack([source,*[pipeline.render_field(target,*camera,side=64) for camera in cameras[1:]]],1)
            common=parent.encode_images(images,cameras)
            base,d,m=field_and_maps(parent,depth,mask,fusion,images,cameras)
            m=network.refined_source_mask(base,images,cameras,m)
            features=native_projection(base,images,cameras,d,m,source_weight=.45)
            features=network.project_features(parent,base,features,common,cameras[0])
            field=network(base,features,common)
            direct=parent.novel_views(common,EVAL_CAMERAS).unbind(1)
            refined=[head(view,render_rgba(field,camera)) for view,camera in zip(direct,EVAL_CAMERAS,strict=True)]
            scores={}
            for strength in strengths:
                views=[blend_novel_highpass(original,new,strength) for original,new in zip(direct,refined,strict=True)]
                scores[str(strength)]=summarize_view_details([image_detail(view[...,:3],view[...,3],ref[...,:3],ref[...,3]) for view,ref in zip(views,references,strict=True)])
            rows.append(dict(name=name,sources=count,scores=scores))
    selected={}
    for count in (1,3):
        candidates=[row for row in rows if row["sources"]==count]
        selected[str(count)]=min(strengths,key=lambda strength:mean(row["scores"][str(strength)]["novel_highpass_mae"]+.3*row["scores"][str(strength)]["novel_view_color_detail"]+.2*row["scores"][str(strength)]["view_rgb_mae"] for row in candidates))
    record=dict(geometry=geometry,limit=limit,selected=selected,rows=rows)
    if persist:
        record["checkpoint_sha256"]=pipeline.training.digest(DETAIL/"refine-novel.pt")
        write_json(DETAIL/"cell-novel-calibration.json",record)
    print("direct novel highpass calibration",selected,flush=True)
    return record


@torch.inference_mode()
def calibrate_cell_shape(geometry,parent,depth,mask,fusion,network,limit=8,persist=True):
    """Choose image-side opacity strength on known scenes before the test split."""
    from seen_comparison import examples as seen_examples
    scenes=list(evaluation_examples("seen",seen_examples))
    rows=[]
    strengths=(0.,.25,.5,.75,1.)
    cameras_eval=(pipeline.ISO,(90,0),(180,0))
    device=next(parent.parameters()).device
    for index in np.linspace(0,len(scenes)-1,min(limit,len(scenes)),dtype=int):
        _,name,target,rgb=scenes[index]
        target=target[None].to(device)
        source=source_image(target,rgb,device)
        target_binary=target[...,3]>=.5
        for count in (1,3):
            cameras=(pipeline.ISO,) if count==1 else (pipeline.ISO,(0,0),(90,0))
            images=torch.stack([source,*[pipeline.render_field(target,*camera,side=64) for camera in cameras[1:]]],1)
            common=parent.encode_images(images,cameras)
            base,d,m=field_and_maps(parent,depth,mask,fusion,images,cameras)
            scores={}
            for mask_mode,observed_mask in (("prior",m),("refined",network.refined_source_mask(base,images,cameras,m))):
                features=native_projection(base,images,cameras,d,observed_mask,source_weight=.45)
                features=network.project_features(parent,base,features,common,cameras[0])
                raw=network(base,features,common)
                for strength in strengths:
                    predicted=blend_local_shape(base,raw,strength)
                    binary=predicted[...,3]>=.5
                    iou=float((binary&target_binary).sum()/(binary|target_binary).sum().clamp_min(1))
                    metrics=[view_detail(predicted,target,camera) for camera in cameras_eval]
                    contours=[float(v[0]) for v in metrics]
                    scores[f"{mask_mode}/{strength}"]=dict(iou=iou,observed_contour=contours[0],novel_contour=mean(contours[1:]),rgb=mean(float(v[1]) for v in metrics))
            rows.append(dict(name=name,sources=count,scores=scores))
    selected={}
    for count in (1,3):
        candidates=[row for row in rows if row["sources"]==count]
        means={setting:{metric:mean(row["scores"][setting][metric] for row in candidates)
                         for metric in ("iou","observed_contour","novel_contour","rgb")} for setting in candidates[0]["scores"]}
        baseline=means["prior/0.0"]
        acceptable=[setting for setting,v in means.items() if v["iou"]>=baseline["iou"]-.003 and v["novel_contour"]<=baseline["novel_contour"]+.002]
        best=max(acceptable,key=lambda setting:2*means[setting]["iou"]-.3*means[setting]["observed_contour"]-.3*means[setting]["novel_contour"]-.15*means[setting]["rgb"])
        mask_mode,strength=best.split("/")
        selected[str(count)]=dict(mask=mask_mode,strength=float(strength))
    record=dict(geometry=geometry,limit=limit,selected=selected,rows=rows)
    if persist:
        record["checkpoint_sha256"]=pipeline.training.digest(DETAIL/"cells-refine.pt")
        write_json(DETAIL/"cell-shape-calibration.json",record)
    print("cell shape calibration",selected,flush=True)
    return record


@torch.inference_mode()
def calibrate_texture(geometry,limit=8):
    """Calibrate native RGB/highpass transfer using known training scenes only."""
    from seen_comparison import examples as seen_examples
    DETAIL.mkdir(parents=True,exist_ok=True)
    parent,depth,mask,fusion=geometry_models(geometry)
    settings=[("rgb",0.)]+[(method,strength) for method in ("rgb","highpass")
                         for strength in ((.25,.5,.75,1.) if method=="rgb" else (.25,.5,1.,2.))]
    rows=[]
    examples=list(evaluation_examples("seen",seen_examples))
    for i,index in enumerate(np.linspace(0,len(examples)-1,min(limit,len(examples)),dtype=int)):
        group,name,target,rgb=examples[index]
        target=target[None].cuda()
        source=source_image(target,rgb,"cuda")
        references=[render_rgba(target,camera) for camera in EVAL_CAMERAS]
        for count in (1,3):
            cameras=(pipeline.ISO,) if count==1 else (pipeline.ISO,(0,0),(90,0))
            images=torch.stack([source,*[pipeline.render_field(target,*camera,side=64) for camera in cameras[1:]]],1)
            field,d,m=field_and_maps(parent,depth,mask,fusion,images,cameras)
            features=native_projection(field,images,cameras,d,m)
            scores={}
            for method,strength in settings:
                prediction=direct_texture(field,features,method,strength)
                metrics=[]
                for camera,reference in zip(EVAL_CAMERAS,references,strict=True):
                    view=render_rgba(prediction,camera)
                    metrics.append(image_detail(view[...,:3],view[...,3],reference[...,:3],reference[...,3]))
                scores[f"{method}/{strength}"]=dict(rgb=float(mean_tensors([m[1] for m in metrics])),
                                                   detail=float(mean_tensors([m[2] for m in metrics])),highpass=float(mean_tensors([m[3] for m in metrics])))
            rows.append(dict(name=name,sources=count,scores=scores))
        print("texture calibration",i,flush=True)
    selected={}
    for count in (1,3):
        candidates=[row for row in rows if row["sources"]==count]
        best=min(candidates[0]["scores"],key=lambda name:mean(row["scores"][name]["detail"]+row["scores"][name]["highpass"]+.5*row["scores"][name]["rgb"] for row in candidates))
        method,strength=best.split("/")
        selected[str(count)]=dict(method=method,strength=float(strength))
    write_json(DETAIL/"texture-calibration.json",dict(selected=selected,rows=rows,geometry=geometry,limit=limit))
    print("texture calibration",selected,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("train","evaluate","photos","calibrate"))
    parser.add_argument("--mode",choices=("local-loss","pixels","patterns","refine"),default="pixels")
    parser.add_argument("--geometry",choices=("stage19","stage19-mask-lift","control","parent-depth","depth","depth-cont","depth-mask","mask-only","depth-shared-code","depth-mask-shared-code","mask-shared-code","control-opacity-only","parent-depth-opacity-only","depth-opacity-only","depth-shared-code-opacity-only"),default="stage19")
    parser.add_argument("--variants",nargs="+",default=["local-loss","pixels","patterns","refine"])
    parser.add_argument("--start-from")
    parser.add_argument("--deadline",type=float,default=time.time()+3600)
    parser.add_argument("--steps",type=int,default=100000)
    parser.add_argument("--batch",type=int,default=2)
    parser.add_argument("--limit",type=int)
    parser.add_argument("--tag")
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if args.action=="train":
        train(args.mode,args.geometry,args.deadline,args.steps,args.batch,args.start_from)
    elif args.action=="evaluate":
        evaluate(args.geometry,args.variants,args.limit,args.tag)
    elif args.action=="photos":
        photo_gallery(args.geometry,args.variants)
    else:
        calibrate_texture(args.geometry,args.limit or 8)


if __name__=="__main__":
    main()
