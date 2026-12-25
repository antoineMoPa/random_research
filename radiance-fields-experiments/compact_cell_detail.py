"""A 63³ grid of separately encoded local cells over the stage 19 global latent."""
import argparse
from copy import deepcopy
import itertools
import json
import math
from pathlib import Path
import signal
from statistics import mean
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from compact_geometry import ROOT,PARENT,SEED,TrainingRows,save,depth_target
from compact_latent import GLOBAL_SIZE,load_compact,offset_cameras
from compact_local_detail import (
    DETAIL,CHANNELS,LocalDetail,NovelDetailHead,field_and_maps,geometry_models,
    native_projection,local_errors,view_detail,pattern_field,render_rgba,image_detail,blend_local_shape,blend_novel_highpass,
)
from novel_view import pipeline,view_loss,write_json
from novel_view_spatial import loss
from rolling_orbit import CAMERAS
from daytime_image_teacher import models

CELL_SIDE=63


class CellLatentDetail(nn.Module):
    """Encode adjacent 2³ voxel samples into small codes, then decode their corners."""

    def __init__(self, channels=4, novel_evidence=False, bounded_codes=False, source_mask_detail=False,separate_image_encoder=False):
        super().__init__()
        if channels<4:
            raise ValueError("The local cell code needs at least four RGBA residual values")
        self.channels=channels
        self.novel_evidence=novel_evidence
        self.bounded_codes=bounded_codes
        self.source_mask_detail=source_mask_detail
        self.separate_image_encoder=separate_image_encoder
        self.pixel_prior=LocalDetail().requires_grad_(False)
        self.global_context=nn.Sequential(nn.Linear(GLOBAL_SIZE,8),nn.SiLU())
        self.spatial_context=nn.Sequential(nn.Conv3d(48,8,1),nn.SiLU())
        self.encoder=nn.Sequential(
            nn.Conv3d(32+CHANNELS*(2 if novel_evidence else 1)+16,24,1),nn.SiLU(),
            nn.Conv3d(24,24,3,padding=1,groups=6),nn.SiLU(),
            nn.Conv3d(24,channels,1),
        )
        self.decoder=nn.Sequential(
            nn.Conv3d(channels+16+4,24,1),nn.SiLU(),
            nn.Conv3d(24,24,3,padding=1,groups=6),nn.SiLU(),
            nn.Conv3d(24,32,1),
        )
        if source_mask_detail:
            self.mask_refiner=nn.Sequential(nn.Conv2d(7,16,3,padding=1),nn.SiLU(),
                nn.Conv2d(16,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,1,1))
            nn.init.zeros_(self.mask_refiner[-1].weight)
            nn.init.zeros_(self.mask_refiner[-1].bias)
        for final in (self.encoder[-1],self.decoder[-1]):
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)
        if separate_image_encoder:
            self.image_encoder=deepcopy(self.encoder)

    def contexts(self,common):
        global_code=self.global_context(common[:,:GLOBAL_SIZE])[:,:,None,None,None].expand(-1,-1,CELL_SIDE,CELL_SIDE,CELL_SIDE)
        spatial=common[:,GLOBAL_SIZE:].reshape(len(common),48,8,8,8)
        spatial=F.interpolate(self.spatial_context(spatial),size=CELL_SIDE,mode="trilinear",align_corners=True)
        return torch.cat((global_code,spatial),1)

    @torch.no_grad()
    def project_features(self,parent,base,features,common,anchor,count=12):
        """Keep actual pixels and generated view evidence in separate channels."""
        if not self.novel_evidence:
            return features
        if count==0:
            synthetic=torch.zeros_like(features)
        else:
            cameras=offset_cameras(anchor,count,"rings")
            generated=parent.novel_views(common,cameras).float()
            synthetic=native_projection(base,generated[...,:3],cameras,mask=generated[...,3:])
        return torch.cat((features,synthetic),1)

    def refined_source_mask(self,base,images,cameras,mask):
        """Observed-image mask residual, anchored to the existing geometry prior."""
        if not self.source_mask_detail:
            return mask
        b,n=images.shape[:2]
        if mask is None:
            mask=torch.stack([depth_target(base,camera,side=images.shape[2])[...,1:] for camera in cameras],1)
        rgb=images.flatten(0,1).movedim(-1,1).float()
        prior=mask.flatten(0,1).movedim(-1,1).float()
        if prior.shape[-2:]!=rgb.shape[-2:]:
            prior=F.interpolate(prior,size=rgb.shape[-2:],mode="bilinear",align_corners=False)
        highpass=rgb-F.avg_pool2d(rgb,5,1,2)
        correction=self.mask_refiner(torch.cat((rgb,highpass,prior),1)).float()
        refined=(torch.logit(prior.clamp(1e-5,1-1e-5))+correction).sigmoid()
        return refined.movedim(1,-1).unflatten(0,(b,n))

    @staticmethod
    def cell_corners(field):
        corners=field.movedim(-1,1).unfold(2,2,1).unfold(3,2,1).unfold(4,2,1)
        return corners.permute(0,1,5,6,7,2,3,4).reshape(len(field),32,CELL_SIDE,CELL_SIDE,CELL_SIDE)

    def encode_cells(self,base,features,common,voxel_input=None):
        # Image input uses a frozen learned pixel reconstruction as its local
        # observation. Voxel input can encode the original eight corner samples.
        with torch.no_grad():
            if voxel_input is None:
                prior=self.pixel_prior(base,features[:,:CHANNELS])
                # The pixel trial improves observed color but can move the
                # coarse surface. Keep stage 19 opacity in the local source
                # prior and leave shape corrections to the cell decoder.
                observed=torch.cat((prior[...,:3],base[...,3:]),-1)
            else:
                observed=voxel_input
        context=self.contexts(common)
        corners=self.cell_corners(observed)
        local_features=F.avg_pool3d(features,2,1)
        encoder=self.image_encoder if self.separate_image_encoder and voxel_input is None else self.encoder
        residual=encoder(torch.cat((corners,local_features,context),1)).float()
        if self.bounded_codes:
            residual=8*torch.tanh(residual/8)
        base_logits=torch.logit(base.movedim(-1,1).float().clamp(1e-5,1-1e-5))
        observed_logits=torch.logit(observed.movedim(-1,1).float().clamp(1e-5,1-1e-5))
        difference=(observed_logits-base_logits).clamp(-8,8)
        opacity=observed[...,3:4].movedim(-1,1).float()
        color_mass=F.avg_pool3d(difference[:,:3]*opacity,2,1)
        color=color_mass/F.avg_pool3d(opacity,2,1).clamp_min(1e-5)
        shape=F.avg_pool3d(difference[:,3:],2,1)
        # Color is defined only on occupied corner samples. Empty corners
        # must not darken a nearby visible surface during voxel encoding.
        initial=torch.cat((color,shape),1)
        initial=F.pad(initial,(0,0,0,0,0,0,0,self.channels-4))
        occupancy=torch.maximum(base[...,3],observed[...,3])[:,None]
        support=F.max_pool3d(F.max_pool3d(occupancy,2,1),3,1,1)>.035
        code=(initial+residual)*support
        return code+(code.half().float()-code).detach()

    def decode_cells(self,base,common,code):
        context=self.contexts(common)
        base_logits=torch.logit(base.movedim(-1,1).float().clamp(1e-5,1-1e-5))
        base_cells=F.avg_pool3d(base_logits,2,1)
        learned=self.decoder(torch.cat((code,context,base_cells),1)).float()
        if self.bounded_codes:
            learned=8*torch.tanh(learned/8)
        learned=learned.reshape(len(base),4,2,2,2,CELL_SIDE,CELL_SIDE,CELL_SIDE)
        support=code.abs().amax(1,keepdim=True)>0
        offsets=itertools.product((0,1),repeat=3)
        accumulated=base_logits.new_zeros(base_logits.shape)
        normalization=base_logits.new_zeros((len(base),1,64,64,64))
        for x,y,z in offsets:
            padding=(z,1-z,y,1-y,x,1-x)
            corner=(code[:,:4]+learned[:,:,x,y,z])*support
            accumulated=accumulated+F.pad(corner,padding)
            normalization=normalization+F.pad(support.float(),padding)
        corrected=base_logits+accumulated/normalization.clamp_min(1)
        return corrected.sigmoid().movedim(1,-1)

    def forward(self,base,features,common,voxel_input=None):
        return self.decode_cells(base,common,self.encode_cells(base,features,common,voxel_input))


def load_cell_model(path,device="cuda",saved=None):
    state=saved if saved is not None else torch.load(path,map_location="cpu",weights_only=True)
    model=CellLatentDetail(state.get("channels",4),state.get("novel_evidence",False),state.get("bounded_codes",False),state.get("source_mask_detail",False),state.get("separate_image_encoder",False)).to(device).eval()
    model.load_state_dict(state["state"])
    return model


def recover_pixel_prior(checkpoint,output):
    """Extract exactly the frozen pixel prior incorporated into a cell model."""
    saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
    prefix="pixel_prior."
    state={name.removeprefix(prefix):value for name,value in saved["state"].items() if name.startswith(prefix)}
    LocalDetail().load_state_dict(state)
    torch.save(dict(state=state,mode="pixels-cell-prior",geometry=saved["geometry"],
                    source_cell_sha256=pipeline.training.digest(checkpoint)),output)


def widen_cells(previous,channels,novel_evidence=None,bounded_codes=None,source_mask_detail=None,separate_image_encoder=None):
    """Keep the original cell code and decoder while giving new channels gradients."""
    if channels<previous.channels:
        raise ValueError("A cell continuation can widen the local code")
    novel_evidence=previous.novel_evidence if novel_evidence is None else novel_evidence
    bounded_codes=previous.bounded_codes if bounded_codes is None else bounded_codes
    source_mask_detail=previous.source_mask_detail if source_mask_detail is None else source_mask_detail
    separate_image_encoder=previous.separate_image_encoder if separate_image_encoder is None else separate_image_encoder
    if previous.novel_evidence and not novel_evidence:
        raise ValueError("A continuation must retain its generated-view features")
    if channels==previous.channels and novel_evidence==previous.novel_evidence and bounded_codes==previous.bounded_codes and source_mask_detail==previous.source_mask_detail and separate_image_encoder==previous.separate_image_encoder:
        return previous
    device=next(previous.parameters()).device
    model=CellLatentDetail(channels,novel_evidence,bounded_codes,source_mask_detail,separate_image_encoder).to(device)
    old=previous.state_dict()
    state=model.state_dict()
    for key,value in old.items():
        if state[key].shape==value.shape:
            state[key].copy_(value)
    if novel_evidence and not previous.novel_evidence:
        original=state["encoder.0.weight"]
        original.zero_()
        original[:,:32+CHANNELS].copy_(old["encoder.0.weight"][:,:32+CHANNELS])
        original[:,32+2*CHANNELS:].copy_(old["encoder.0.weight"][:,32+CHANNELS:])
    state["encoder.4.weight"][:previous.channels].copy_(old["encoder.4.weight"])
    state["encoder.4.bias"][:previous.channels].copy_(old["encoder.4.bias"])
    state["decoder.0.weight"][:,:previous.channels].copy_(old["decoder.0.weight"][:,:previous.channels])
    state["decoder.0.weight"][:,channels:].copy_(old["decoder.0.weight"][:,previous.channels:])
    if separate_image_encoder and not previous.separate_image_encoder:
        for key in model.encoder.state_dict():
            state["image_encoder."+key].copy_(state["encoder."+key])
    model.load_state_dict(state)
    return model


def sparse_cell_payload(code):
    flat=code[0].detach().movedim(0,-1).reshape(-1,code.shape[1])
    indices=torch.nonzero(flat.abs().amax(1)>0,as_tuple=False)[:,0]
    return indices.cpu().numpy().astype(np.int32),flat[indices].half().cpu().numpy()


def restore_cell_payload(indices,values,device):
    if (indices.ndim!=1 or values.ndim!=2 or len(indices)!=len(values)
            or values.shape[1]<4 or not np.isfinite(values).all()
            or not np.issubdtype(indices.dtype,np.integer)
            or (len(indices) and (indices[0]<0 or indices[-1]>=CELL_SIDE**3 or np.any(indices[1:]<=indices[:-1])))):
        raise ValueError("Invalid sparse cell latent payload")
    code=torch.zeros((CELL_SIDE**3,values.shape[-1]),device=device,dtype=torch.float32)
    code[torch.from_numpy(indices).to(device).long()]=torch.from_numpy(values).to(device).float()
    return code.reshape(CELL_SIDE,CELL_SIDE,CELL_SIDE,-1).movedim(-1,0)[None]


def quantize_local_values(values):
    """Symmetric per-channel INT8 storage for sparse local codes."""
    scale=np.maximum(np.max(np.abs(values.astype(np.float32)),axis=0,initial=0)/127,1e-6).astype(np.float32)
    quantized=np.clip(np.rint(values.astype(np.float32)/scale),-127,127).astype(np.int8)
    return quantized,scale


def decode_local_values(values,scale):
    if values.dtype!=np.int8 or values.ndim!=2 or scale.shape!=(values.shape[1],) or not np.isfinite(scale).all() or (scale<=0).any():
        raise ValueError("Invalid INT8 local code layout or scale")
    return values.astype(np.float32)*scale


def cell_storage(code):
    indices,values=sparse_cell_payload(code)
    return dict(cells=CELL_SIDE**3,channels=code.shape[1],active_cells=len(indices),
                dense_values=CELL_SIDE**3*code.shape[1],dense_fp16_bytes=CELL_SIDE**3*code.shape[1]*2,
                sparse_values=values.size,sparse_bytes=indices.nbytes+values.nbytes)


def train(mode,geometry,deadline,batch=1,steps=100000,start_from=None,channels=None):
    DETAIL.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(SEED)
    parent,depth,mask,fusion=geometry_models(geometry)
    warm_channels=None
    image_only=mode=="cells-image"
    stable=mode in ("cells-stable","cells-refine","cells-image")
    teacher_network=None
    if start_from and start_from.startswith("cells"):
        network=load_cell_model(DETAIL/f"{start_from}.pt").train()
        warm_channels=network.channels
        if stable:
            teacher_network=load_cell_model(DETAIL/f"{start_from}.pt").requires_grad_(False)
        network=widen_cells(network,channels or network.channels,network.novel_evidence or mode in ("cells-patterns","cells-stable"),network.bounded_codes or stable,network.source_mask_detail or mode=="cells-refine",network.separate_image_encoder or image_only)
    else:
        network=CellLatentDetail(channels or 4).cuda()
        prior=start_from or "pixels"
        network.pixel_prior.load_state_dict(torch.load(DETAIL/f"{prior}.pt",map_location="cpu",weights_only=True)["state"])
    network.pixel_prior.eval().requires_grad_(False)
    if image_only:
        network.requires_grad_(False)
        network.image_encoder.requires_grad_(True)
    optimizer=torch.optim.AdamW([param for param in network.parameters() if param.requires_grad],lr=.0003 if mode=="cells" else .00015,fused=True)
    novel_head=NovelDetailHead().cuda() if mode=="cells-refine" else None
    novel_optimizer=torch.optim.AdamW(novel_head.parameters(),lr=.0003,fused=True) if novel_head is not None else None
    rows=TrainingRows()
    compatible_head=pipeline.training.digest(DETAIL/"refine-novel.pt") if image_only and (DETAIL/"refine-novel.pt").is_file() else None
    recipe=dict(mode=mode,geometry=geometry,parent=start_from or "pixels",channels=network.channels,
                cell_side=CELL_SIDE,cell_count=CELL_SIDE**3,seed=SEED,batch_size=batch,deadline=deadline,warm_channels=warm_channels,
                parent_sha256=pipeline.training.digest(PARENT),dataset_sha256=rows.fields.digest,
                pixel_or_cell_checkpoint_sha256=pipeline.training.digest(DETAIL/f"{start_from or 'pixels'}.pt"),
                encode="8 corner RGBA samples + spatially projected image features + global and spatial stage 19 latent",
                decode="FP16 local codes + stage 19 latent and field → eight corner residuals, mean at shared vertices",
                field_input_fraction=0 if image_only else .2,source_prior_preserves_opacity=True,pattern_augmentation=mode in ("cells-patterns","cells-stable","cells-refine","cells-image"),
                generated_view_counts=[0,4,8,12] if network.novel_evidence else [],generated_view_layout="rings",
                image_cell_teacher_weight=.25 if image_only else .12 if network.novel_evidence or stable else 0,teacher_frozen=stable,
                bounded_codes=network.bounded_codes,code_regularization=.003 if stable else .0001,image_correct_occupancy_retention=2.0 if image_only else 1.0 if stable else 0,
                training_patterns="alternating stripes and checkers with cuts and protrusions" if mode in ("cells-patterns","cells-stable","cells-refine","cells-image") else None,
                pattern_step_rule="step mod 7 in 0,1,2" if mode in ("cells-refine","cells-image") else "step mod 3 = 0" if mode in ("cells-patterns","cells-stable") else None,
                native_source_resolutions=[64,128] if mode in ("cells-refine","cells-image") else [64],
                source_mask_detail=network.source_mask_detail,source_mask_supervision="observed alpha and contour" if network.source_mask_detail and not image_only else None,
                separate_image_encoder=network.separate_image_encoder,frozen_voxel_codec=image_only,compatible_novel_head_sha256=compatible_head,
                parameters=sum(param.numel() for param in network.parameters()),trainable_parameters=sum(param.numel() for param in network.parameters() if param.requires_grad))
    write_json(ROOT/f"detail-{mode}-recipe.json",recipe)
    history=[];novel_history=[];step=0;started=time.time();stopping=False
    def stop(_signum,_frame):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,stop)
    while step<steps and time.time()<deadline and not stopping:
        step+=1
        images,cameras,target=rows.batch(batch,multiple=step%3==0)
        pattern_step=(step%7 in (0,1,2)) if mode in ("cells-refine","cells-image") else (mode in ("cells-patterns","cells-stable") and step%3==0)
        if pattern_step:
            target=pattern_field(target,SEED+step,checker=step%2==0)
            images=torch.stack([pipeline.render_field(target,*camera,side=64,alpha_aware=True) for camera in cameras],1)
        from_voxels=not image_only and step%5==0
        if from_voxels:
            images=torch.stack([pipeline.render_field(target,*camera,side=64,alpha_aware=True) for camera in cameras],1)
        native_images=images
        if mode in ("cells-refine","cells-image") and step%2==1 and not from_voxels:
            native_images=torch.stack([pipeline.render_field(target,*camera,side=128,steps=64,alpha_aware=True) for camera in cameras],1)
            images=F.avg_pool2d(native_images.flatten(0,1).movedim(-1,1),2).movedim(1,-1).unflatten(0,native_images.shape[:2])
        with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
            if from_voxels:
                common=parent.encode(target)
                base=parent.reconstruct(common,True,cameras[0])
                d=depth.render(depth.from_parent_latent(common,parent),cameras) if depth is not None else None
                m=mask.render(mask.from_parent_latent(common,parent),cameras) if mask is not None else None
            else:
                common=parent.encode_images(images,cameras)
                base,d,m=field_and_maps(parent,depth,mask,fusion,images,cameras)
        base=base.float();common=common.float()
        mask_objective=base.new_zeros(())
        if network.source_mask_detail and image_only:
            with torch.no_grad():
                m=network.refined_source_mask(base,native_images,cameras,m)
        elif network.source_mask_detail:
            with torch.autocast("cuda",dtype=torch.bfloat16):
                predicted_mask=network.refined_source_mask(base,native_images,cameras,m)
            with torch.no_grad():
                target_mask=torch.stack([pipeline.render_field(target,*camera,side=native_images.shape[2],steps=48,return_alpha=True,alpha_aware=True)[1] for camera in cameras],1)[...,None]
                edges=(F.max_pool2d(target_mask.flatten(0,1).movedim(-1,1),3,1,1)+F.max_pool2d(-target_mask.flatten(0,1).movedim(-1,1),3,1,1)).movedim(1,-1).unflatten(0,target_mask.shape[:2])
            mask_objective=F.binary_cross_entropy(predicted_mask.clamp(1e-5,1-1e-5),target_mask,weight=1+3*edges)+((predicted_mask-target_mask).abs()*edges).sum()/edges.sum().clamp_min(1)
            m=predicted_mask.detach()
        with torch.no_grad():
            features=native_projection(base,native_images,cameras,d,m,source_weight=.45 if mode in ("cells-refine","cells-image") else .65)
            features=network.project_features(parent,base,features,common,cameras[0],(0,4,8,12)[step%4])
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            code=network.encode_cells(base,features,common,target if from_voxels else None)
            prediction=network.decode_cells(base,common,code)
        objective=loss(prediction,target,orbit=step%4==0,visible_color_weight=.3,visible_detail_weight=.3)
        border,gradient,color=local_errors(prediction,target)
        objective=objective+.7*border+4*gradient+.8*color+(.003 if stable else .0001)*code.abs().mean()+.5*mask_objective
        if (network.novel_evidence or stable) and not from_voxels:
            # Teach image-side local codes against a real corner observation
            # under the same global image latent, without leaking that target
            # into the image encoder or inference path.
            with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
                teacher_model=teacher_network if teacher_network is not None else network
                teacher_features=features if teacher_model.novel_evidence else features[:,:CHANNELS]
                teacher=teacher_model.encode_cells(base,teacher_features,common,target)
            support=(teacher.abs().amax(1,keepdim=True)>0)|(code.detach().abs().amax(1,keepdim=True)>0)
            latent_error=F.smooth_l1_loss(code[:,:4],teacher[:,:4],reduction="none")
            objective=objective+(.25 if image_only else .12)*(latent_error*support).sum()/(4*support.sum().clamp_min(1))
            if stable:
                base_alpha=base[...,3]
                correct=(base_alpha>=.5)==(target[...,3]>=.5)
                crossing=F.relu((.5-prediction[...,3])*torch.sign(base_alpha-.5))
                weight=correct*(base_alpha+target[...,3])
                objective=objective+(2. if image_only else 1.)*(crossing*weight).sum()/weight.sum().clamp_min(1)
        accurate=(base[...,3]-target[...,3]).abs()<.08
        objective=objective+.5*((prediction[...,3]-base[...,3]).abs()*accurate).sum()/accurate.sum().clamp_min(1)
        if step%2==0:
            novel=[camera for camera in CAMERAS if camera not in cameras]
            camera=cameras[0] if step%6==0 else novel[int(rows.rng.integers(len(novel)))]
            silhouette,rgb_error,local_rgb,highpass=view_detail(prediction,target,camera)
            objective=objective+.6*silhouette+.5*rgb_error+1.2*local_rgb+1.4*highpass
        objective.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(),1)
        optimizer.step()
        if novel_head is not None:
            camera=CAMERAS[int(rows.rng.integers(len(CAMERAS)))]
            with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
                direct=parent.novel_views(common,[camera])[:,0]
                rendered=render_rgba(prediction.detach(),camera)
                reference=render_rgba(target,camera)
            novel_optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                refined=novel_head(direct,rendered)
            residual=refined[...,:3]-reference[...,:3]
            novel_objective=view_loss(refined,reference,detail=.5,overlap=.5)+.7*models.color.color_detail(residual,reference[...,3])
            novel_objective=novel_objective+image_detail(refined[...,:3],refined[...,3],reference[...,:3],reference[...,3])[3]
            novel_objective.backward();novel_optimizer.step();novel_history.append(float(novel_objective.detach()))
        history.append(float(objective.detach()))
        if step==1 or step%100==0:
            print(mode,step,"loss",round(mean(history[-100:]),4),"cells",int((code.detach().abs().amax(1)>0).sum()/len(code)),
                  "seconds",round(time.time()-started),flush=True)
        if step%500==0:
            save(network,DETAIL/f"{mode}.pt",steps=step,mode=mode,geometry=geometry,channels=network.channels,novel_evidence=network.novel_evidence,bounded_codes=network.bounded_codes,source_mask_detail=network.source_mask_detail,separate_image_encoder=network.separate_image_encoder,compatible_novel_head_sha256=compatible_head)
            write_json(DETAIL/f"{mode}-training.json",dict(steps=step,history=history[::10],geometry=geometry,complete=False))
            if novel_head is not None:
                save(novel_head,DETAIL/"refine-novel.pt",steps=step,geometry=geometry)
    if step:
        save(network,DETAIL/f"{mode}.pt",steps=step,mode=mode,geometry=geometry,channels=network.channels,novel_evidence=network.novel_evidence,bounded_codes=network.bounded_codes,source_mask_detail=network.source_mask_detail,separate_image_encoder=network.separate_image_encoder,compatible_novel_head_sha256=compatible_head)
        write_json(DETAIL/f"{mode}-training.json",dict(steps=step,history=history[::10],novel_loss=novel_history[::10],
                    geometry=geometry,start=started,end=time.time(),complete=True,stopped_for_evaluation=stopping))
        recipe.update(steps_completed=step,checkpoint_sha256=pipeline.training.digest(DETAIL/f"{mode}.pt"),stopped_for_evaluation=stopping)
        if novel_head is not None:
            save(novel_head,DETAIL/"refine-novel.pt",steps=step,geometry=geometry)
            recipe["novel_checkpoint_sha256"]=pipeline.training.digest(DETAIL/"refine-novel.pt")
        write_json(ROOT/f"detail-{mode}-recipe.json",recipe)


@torch.inference_mode()
def replay(archive,checkpoint,output,device,novel_count=12,novel_head_checkpoint=None,novel_highpass_strength=None,projected_checkpoint=None):
    from compact_latent_infer import image_file
    parent=load_compact(PARENT,device)
    network=load_cell_model(checkpoint,device)
    with np.load(archive,allow_pickle=False) as saved:
        metadata=json.loads(str(saved["metadata"].item()))
        if metadata["parent_sha256"]!=pipeline.training.digest(PARENT) or metadata["cell_sha256"]!=pipeline.training.digest(checkpoint):
            raise ValueError("The local cells belong to incompatible model weights")
        common=saved["global_latent"]
        if common.shape!=(parent.latent_size,) or common.dtype!=np.float16 or not np.isfinite(common).all():
            raise ValueError("Invalid shared global latent")
        common=torch.from_numpy(common).to(device).float()[None]
        values=saved["values"]
        indices=saved["indices"]
        serialized_bytes=indices.nbytes+values.nbytes
        bits=metadata.get("cell_bits",16)
        if bits==8:
            scale=saved["scale"]
            serialized_bytes+=scale.nbytes
            values=decode_local_values(values,scale)
        elif bits!=16 or values.dtype!=np.float16:
            raise ValueError("Unexpected stored local code precision")
        code=restore_cell_payload(indices,values,device)
        if code.shape[1]!=network.channels or metadata["cell_side"]!=CELL_SIDE:
            raise ValueError("Unexpected local cell latent layout")
        projection=metadata.get("projected_sha256")
        if (projection is None)!=(projected_checkpoint is None):
            raise ValueError("Supply --projected only for an archive encoded with that decoder")
        if projection is not None:
            if pipeline.training.digest(projected_checkpoint)!=projection:
                raise ValueError("Projected decoder checkpoint does not match the archive")
            planes=saved["feature_planes"]
            poses=np.asarray(metadata["source_cameras"],dtype=float)
            if (poses.ndim!=2 or poses.shape[1]!=2 or len(poses)<1 or not np.isfinite(poses).all()
                    or (abs(poses[:,1])>90).any() or poses[0].tolist()!=metadata["source_camera"]
                    or planes.shape!=(len(poses),8,64,64) or planes.dtype!=np.float16 or not np.isfinite(planes).all()):
                raise ValueError("Invalid projected feature planes or input poses")
            serialized_bytes+=planes.nbytes
    anchor=tuple(metadata["source_camera"])
    if len(anchor)!=2 or not np.isfinite(anchor).all() or abs(anchor[1])>90:
        raise ValueError("Invalid stored source camera")
    base=parent.reconstruct(common,True,anchor)
    result=network.decode_cells(base,common,code)
    if projection is not None:
        from precision.projected import load_projected
        decoder=load_projected(projected_checkpoint,metadata["cell_sha256"],device)
        result=decoder.decode(torch.from_numpy(planes).to(device).float()[None],poses.tolist(),code,base,result)
    strength=metadata.get("shape_strength",0. if metadata.get("color_only") else 1.)
    if not 0<=strength<=1:
        raise ValueError("Local shape strength must be between zero and one")
    result=blend_local_shape(base,result,strength)
    output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/"field.npz",rgba=result[0].half().cpu().numpy())
    cameras=offset_cameras(anchor,novel_count,"rings")
    for i,camera in enumerate(cameras):
        image_file(pipeline.render_field(result,*camera,side=64,alpha_aware=True)[0],output/f"view-{i:02}.webp")
    if novel_head_checkpoint is not None:
        highpass=metadata.get("view_highpass_strength",1.) if novel_highpass_strength is None else novel_highpass_strength
        if not 0<=highpass<=1:
            raise ValueError("Direct novel-view highpass strength must be between zero and one")
        head_digest=pipeline.training.digest(novel_head_checkpoint)
        if metadata.get("novel_head_sha256",head_digest)!=head_digest:
            raise ValueError("The archive specifies a different novel-view head")
        head_state=torch.load(novel_head_checkpoint,map_location="cpu",weights_only=True)
        cell_state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        compatible=cell_state.get("separate_image_encoder") and cell_state.get("compatible_novel_head_sha256")==head_digest
        if head_state["geometry"]!=cell_state["geometry"] or (head_state["steps"]!=cell_state["steps"] and not compatible):
            raise ValueError("Use the novel-view head saved with this cell checkpoint")
        head=NovelDetailHead().to(device).eval()
        head.load_state_dict(head_state["state"])
        direct=parent.novel_views(common,cameras)
        for i,camera in enumerate(cameras):
            refined=blend_novel_highpass(direct[:,i],head(direct[:,i],render_rgba(result,camera)),highpass)
            image_file(refined[0,...,:3],output/f"direct-view-{i:02}.webp")
        metadata["novel_head_sha256"]=head_digest
        metadata["view_highpass_strength"]=highpass
    storage=cell_storage(code)
    storage.update(serialized_payload_bytes=serialized_bytes,stored_cell_bits=bits)
    write_json(output/"result.json",dict(metadata,storage=storage,target_cameras=cameras,direct_views_saved=novel_head_checkpoint is not None))
    print(f"Decoded {CELL_SIDE**3:,} local cell codes and one shared global latent",flush=True)


@torch.inference_mode()
def encode_input(args):
    """Encode a source set or RGBA grid once, then verify source-free decoding."""
    from compact_latent_infer import source_tensor
    from compact_geometry_infer import load_field
    checkpoint=args.checkpoint
    digest=pipeline.training.digest(checkpoint)
    saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
    parent,depth,mask,fusion=geometry_models(saved["geometry"],args.device)
    if fusion is not None:
        raise ValueError("This replay format requires a geometry model with a shared-latent base field")
    network=load_cell_model(checkpoint,args.device)
    if pipeline.training.digest(checkpoint)!=digest:
        raise RuntimeError("Cell checkpoint changed during initialization; use a completed checkpoint")
    if args.image:
        cameras=tuple(tuple(camera) for camera in (args.camera or (pipeline.ISO,)))
        if len(cameras)!=len(args.image) or any(not np.isfinite(camera).all() or abs(camera[1])>90 for camera in cameras):
            raise ValueError("Provide one finite --camera YAW PITCH per image")
        native_images=torch.stack([source_tensor(path,args.device,args.source_resolution) for path in args.image])[None]
        low=native_images
        if args.source_resolution==128:
            low=F.avg_pool2d(native_images.flatten(0,1).movedim(-1,1),2).movedim(1,-1).unflatten(0,native_images.shape[:2])
        target=None
        common=parent.encode_images(low,cameras)
    else:
        cameras=(pipeline.ISO,)
        target=load_field(args.voxel,args.device)
        common=parent.encode(target)
        native_images=torch.stack([pipeline.render_field(target,*camera,side=args.source_resolution,alpha_aware=True) for camera in cameras],1)
    common=common.half().float()
    base=parent.reconstruct(common,True,cameras[0])
    d=depth.render(depth.from_parent_latent(common,parent),cameras) if depth is not None else None
    m=mask.render(mask.from_parent_latent(common,parent),cameras) if mask is not None and (target is not None or len(cameras) in getattr(mask,"lift_counts",[1,3])) else None
    if not args.prior_mask:
        m=network.refined_source_mask(base,native_images,cameras,m)
    features=native_projection(base,native_images,cameras,d,m,source_weight=.45 if network.source_mask_detail else .65)
    features=network.project_features(parent,base,features,common,cameras[0],args.generated_count)
    code=network.encode_cells(base,features,common,target)
    indices,values=sparse_cell_payload(code)
    payload={"indices":indices,"values":values}
    if args.cell_bits==8:
        quantized,scale=quantize_local_values(values)
        active=np.any(quantized!=0,axis=1)
        indices,quantized=indices[active],quantized[active]
        payload.update(indices=indices,values=quantized,scale=scale)
        code=restore_cell_payload(indices,decode_local_values(quantized,scale),args.device)
    expected=network.decode_cells(base,common,code)
    if args.projected:
        from precision.projected import load_projected
        projected_digest=pipeline.training.digest(args.projected)
        decoder=load_projected(args.projected,digest,args.device)
        planes=decoder.planes(low,cameras,expected)
        payload["feature_planes"]=planes[0].half().cpu().numpy()
        expected=decoder.decode(planes,cameras,code,base,expected)
    strength=0. if args.color_only else args.shape_strength if args.shape_strength is not None else 1.
    expected=blend_local_shape(base,expected,strength)
    args.output.mkdir(parents=True,exist_ok=True)
    archive=args.output/"local-latents.npz"
    metadata=dict(parent_sha256=pipeline.training.digest(PARENT),cell_sha256=digest,source_camera=cameras[0],source_cameras=cameras,
                  cell_side=CELL_SIDE,channels=network.channels,cell_bits=args.cell_bits,input_route="image" if args.image else "voxel",
                  color_only=strength==0,shape_strength=strength,source_resolution=args.source_resolution,
                  source_mask="prior" if args.prior_mask or not network.source_mask_detail else "refined",generated_view_count=args.generated_count if network.novel_evidence else 0)
    if args.projected:
        metadata["projected_sha256"]=projected_digest
    if args.novel_head:
        metadata["novel_head_sha256"]=pipeline.training.digest(args.novel_head)
        metadata["view_highpass_strength"]=args.view_highpass_strength if args.view_highpass_strength is not None else 1.
    np.savez_compressed(archive,global_latent=common[0].half().cpu().numpy(),metadata=json.dumps(metadata),**payload)
    replay(archive,checkpoint,args.output,args.device,args.novel_count,args.novel_head,args.view_highpass_strength,args.projected)
    with np.load(args.output/"field.npz",allow_pickle=False) as decoded:
        if not np.array_equal(expected[0].half().cpu().numpy(),decoded["rgba"]):
            raise RuntimeError("Source-free replay changed the stored FP16 field")
    result_path=args.output/"result.json"
    result=json.loads(result_path.read_text())
    result.update(exact_fp16_replay=True,archive_bytes=archive.stat().st_size)
    write_json(result_path,result)


@torch.inference_mode()
def quantization_probe(checkpoint,device="cpu",limit=3):
    """Measure sparse INT8 precision on the same held/fresh/local-pattern inputs."""
    from io import BytesIO
    from compact_geometry import publish_report_section
    from novel_view_fusion import evaluation_examples
    from opacity_calibration import held_out_examples
    from rolling_orbit import fresh_examples,source_image
    from latent_noise_probe import geometry as voxel_geometry
    saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
    parent,depth,mask,fusion=geometry_models(saved["geometry"],device)
    network=load_cell_model(checkpoint,device,saved)
    if fusion is not None:
        raise ValueError("The local quantization probe requires a replayable shared base field")
    rows=[]
    def archive_size(common,indices,values,scale=None):
        stream=BytesIO()
        payload=dict(global_latent=common[0].half().cpu().numpy(),indices=indices,values=values)
        if scale is not None:
            payload["scale"]=scale
        np.savez_compressed(stream,**payload)
        return stream.tell()
    for cohort,factory in (("held_out",held_out_examples),("fresh",fresh_examples),("patterned",fresh_examples),("checkered",fresh_examples)):
        examples=list(evaluation_examples("fresh" if cohort in ("patterned","checkered") else cohort,factory))
        selected=np.linspace(0,len(examples)-1,min(limit,len(examples)),dtype=int)
        for i,index in enumerate(selected):
            _,name,target,rgb=examples[index]
            target=target[None].to(device)
            if cohort in ("patterned","checkered"):
                target=pattern_field(target,SEED+(950000 if cohort=="checkered" else 900000)+i,checker=cohort=="checkered")
                source=pipeline.render_field(target,*pipeline.ISO,side=64,alpha_aware=True)
            else:
                source=source_image(target,rgb,device)
            for count in (1,3,0):
                cameras=(pipeline.ISO,) if count==1 else (pipeline.ISO,(0,0),(90,0))
                images=torch.stack([source,*[pipeline.render_field(target,*camera,side=64,alpha_aware=True) for camera in cameras[1:]]],1)
                common=parent.encode(target) if count==0 else parent.encode_images(images,cameras)
                common=common.half().float()
                base=parent.reconstruct(common,True,cameras[0])
                d=depth.render(depth.from_parent_latent(common,parent),cameras) if depth is not None else None
                m=mask.render(mask.from_parent_latent(common,parent),cameras) if mask is not None and (count==0 or len(cameras) in getattr(mask,"lift_counts",[1,3])) else None
                m=network.refined_source_mask(base,images,cameras,m)
                features=native_projection(base,images,cameras,d,m,source_weight=.45 if network.source_mask_detail else .65)
                features=network.project_features(parent,base,features,common,cameras[0],0 if count==0 else 4)
                code=network.encode_cells(base,features,common,target if count==0 else None)
                indices,values=sparse_cell_payload(code)
                quantized,scale=quantize_local_values(values)
                active=np.any(quantized!=0,axis=1)
                qindices,quantized=indices[active],quantized[active]
                compressed=restore_cell_payload(qindices,decode_local_values(quantized,scale),device)
                predictions=(network.decode_cells(base,common,code),network.decode_cells(base,common,compressed))
                metrics=[]
                for prediction in predictions:
                    views=[view_detail(prediction,target,camera) for camera in (pipeline.ISO,(90,0),(180,0))]
                    metrics.append(dict(iou=voxel_geometry(prediction,target)["iou"],rgb=mean(float(v[1]) for v in views),novel_highpass=mean(float(v[3]) for v in views[1:])))
                rows.append(dict(cohort=cohort,name=name,sources=count,fp16=metrics[0],int8=metrics[1],
                    fp16_bytes=archive_size(common,indices,values),int8_bytes=archive_size(common,qindices,quantized,scale),
                    field_mae=float((predictions[0]-predictions[1]).abs().mean())))
            print("quantization probe",cohort,i+1,flush=True)
    summary={}
    body=f"<h2>Sparse INT8 local latent benchmark · {checkpoint.stem}</h2><p>Same checkpoint and global FP16 latent, per-channel INT8 local values. Up to {limit} fixed scenes per cohort; four generated candidates on image inputs and zero on voxel input. Archive estimates include actual compressed arrays.</p><table><tr><th>Cohort</th><th>Input</th><th>FP16 bytes</th><th>INT8 bytes</th><th>FP16 IoU</th><th>INT8 IoU</th><th>Novel highpass change</th></tr>"
    for cohort in dict.fromkeys(row["cohort"] for row in rows):
        summary[cohort]={}
        for count in (1,3,0):
            selected=[row for row in rows if row["cohort"]==cohort and row["sources"]==count]
            record=dict(fp16_bytes=mean(row["fp16_bytes"] for row in selected),int8_bytes=mean(row["int8_bytes"] for row in selected),
                        fp16_iou=mean(row["fp16"]["iou"] for row in selected),int8_iou=mean(row["int8"]["iou"] for row in selected),
                        rgb_change=mean(row["int8"]["rgb"]-row["fp16"]["rgb"] for row in selected),
                        highpass_change=mean(row["int8"]["novel_highpass"]-row["fp16"]["novel_highpass"] for row in selected))
            summary[cohort][str(count)]=record
            body+=f'<tr><td>{cohort}</td><td>{"Voxel" if count==0 else count}</td><td>{record["fp16_bytes"]:,.0f}</td><td>{record["int8_bytes"]:,.0f}</td><td>{record["fp16_iou"]:.2%}</td><td>{record["int8_iou"]:.2%}</td><td>{record["highpass_change"]:+.5f}</td></tr>'
    write_json(DETAIL/f"cell-quantization-{checkpoint.stem}-benchmark.json",dict(checkpoint_sha256=pipeline.training.digest(checkpoint),limit=limit,summary=summary,rows=rows))
    publish_report_section(f"cell-quantization-benchmark-{checkpoint.stem}",body+"</table>")


@torch.inference_mode()
def probe(device="cpu",limit=3):
    """Test initial cell-basis precision and replay before fitting the decoder."""
    from compact_geometry import load_aux,shared_decoder_path,publish_report_section
    from compact_local_detail import embed_rows
    from novel_view import pipeline
    from novel_view_fusion import evaluation_examples
    from opacity_calibration import held_out_examples
    from rolling_orbit import fresh_examples,source_image
    from latent_noise_probe import geometry as voxel_geometry
    from html import escape
    parent=load_compact(PARENT,device)
    mask=load_aux(parent,"mask",device,shared_decoder_path("mask"))
    pixel_checkpoint=torch.load(DETAIL/"pixels.pt",weights_only=True,map_location="cpu")
    model=CellLatentDetail().to(device).eval()
    model.pixel_prior.load_state_dict(pixel_checkpoint["state"])
    results={};panels=[]
    for cohort,factory in (("held_out",held_out_examples),("fresh",fresh_examples)):
        rows=[]
        for i,(group,name,target,rgb) in enumerate(evaluation_examples(cohort,factory)):
            if i>=limit:break
            target=target[None].to(device)
            source=source_image(target,rgb,device)
            for route in ("one-image","voxel-input"):
                if route=="voxel-input":
                    cameras=(pipeline.ISO,(0,0),(90,0))
                    images=torch.stack([pipeline.render_field(target,*c,side=64,alpha_aware=True) for c in cameras],1)
                    common=parent.encode(target);m=None
                else:
                    cameras=(pipeline.ISO,);images=source[:,None];common=parent.encode_images(images,cameras)
                    m=mask.render(mask.from_parent_latent(common,parent),cameras)
                common=common.half().float()
                base=parent.reconstruct(common,True,cameras[0])
                features=native_projection(base,images,cameras,mask=m)
                pixel=model.pixel_prior(base,features)
                code=model.encode_cells(base,features,common,target if route=="voxel-input" else None)
                pred=model.decode_cells(base,common,code)
                indices,values=sparse_cell_payload(code)
                restored=restore_cell_payload(indices,values,device)
                if not torch.equal(code,restored) or not torch.equal(model.decode_cells(base,common,restored),pred):
                    raise RuntimeError("Initial cell latent replay failed")
                scores={}
                for label,value in (("stage19",base),("pixel-prior",pixel),("untrained-cells",pred)):
                    views=[view_detail(value,target,camera) for camera in (pipeline.ISO,(90,0),(180,0))]
                    scores[label]=dict(iou=voxel_geometry(value,target)["iou"],rgb=mean(float(v[1]) for v in views),
                                       novel_highpass=mean(float(v[3]) for v in views[1:]))
                rows.append(dict(name=name,route=route,scores=scores,storage=cell_storage(code)))
                if i==0:
                    panels.append((cohort,name,route,embed_rows([[pipeline.render_field(value,*camera,side=128,alpha_aware=True)[0] for camera in (pipeline.ISO,(90,0),(180,0))] for value in (target,base,pixel,pred)])))
        results[cohort]=rows
    summary={c:{route:{mode:{metric:mean(row["scores"][mode][metric] for row in rows if row["route"]==route)
                    for metric in rows[0]["scores"][mode]} for mode in rows[0]["scores"]}
                    for route in ("one-image","voxel-input")} for c,rows in results.items()}
    storage={c:{route:mean(row["storage"]["sparse_bytes"] for row in rows if row["route"]==route)
                for route in ("one-image","voxel-input")} for c,rows in results.items()}
    write_json(DETAIL/"cell-initial-diagnostic.json",dict(pixel_prior_steps=pixel_checkpoint["steps"],cells=CELL_SIDE**3,channels=4,
               summary=summary,storage=storage,rows=results,exact_sparse_replay=True))
    body=f"<h2>63³ local cell latent — initial representation check</h2><p>250,047 local cells, four FP16 values each. The global stage 19 latent supplies context. Each cell encodes eight adjacent corner samples and projected RGB evidence; color differences are weighted by occupied corner samples before decoding. The pixel prior is at {pixel_checkpoint['steps']:,} steps; the cell residual network itself is not yet trained. Sparse cell codes replay exactly.</p><table><tr><th>Cohort</th><th>Input</th><th>Model</th><th>Voxel IoU</th><th>RGB MAE</th><th>Novel highpass MAE</th></tr>"
    for cohort,group in summary.items():
        for route,values in group.items():
            for label,v in values.items():
                body+=f"<tr><td>{cohort}</td><td>{route}</td><td>{label}</td><td>{v['iou']:.2%}</td><td>{v['rgb']:.4f}</td><td>{v['novel_highpass']:.4f}</td></tr>"
    body+="</table><p>Dense cell code 2,000,376 bytes raw FP16. Average sparse index+FP16 storage: "+", ".join(f"{c} {route}: {size/1024:.1f} KiB" for c,g in storage.items() for route,size in g.items())+".</p>"
    for cohort,name,route,img in panels:
        body+=f'<h3>{escape(cohort)} · {escape(name)} · {route}</h3><p>Rows: target, stage 19, learned pixel prior, initial cell latent.</p><img style="width:720px;max-width:100%" src="{img}">'
    publish_report_section("cell-initial",body)
    print(summary,storage,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("cells","cells-patterns","cells-stable","cells-refine","cells-image","encode","replay","probe","quantization-probe","recover-pixel-prior"))
    parser.add_argument("--geometry")
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--limit",type=int,default=3)
    parser.add_argument("--novel-count",type=int,choices=(4,6,8,12),default=12)
    parser.add_argument("--projected",type=Path,help="Image-only projected feature decoder checkpoint")
    parser.add_argument("--novel-head",type=Path,help="Use the matched direct novel-view refinement checkpoint")
    parser.add_argument("--view-highpass-strength",type=float,help="Use the recorded or specified direct novel-view highpass blend (0–1)")
    source=parser.add_mutually_exclusive_group()
    source.add_argument("--image",type=Path,action="append")
    source.add_argument("--voxel",type=Path)
    parser.add_argument("--camera",nargs=2,type=float,action="append",metavar=("YAW","PITCH"))
    parser.add_argument("--source-resolution",type=int,choices=(64,128),default=64)
    parser.add_argument("--generated-count",type=int,choices=(0,4,8,12),help="Default 0 with --projected, otherwise 12")
    parser.add_argument("--cell-bits",type=int,choices=(8,16),default=16)
    parser.add_argument("--color-only",action="store_true")
    parser.add_argument("--shape-strength",type=float,help="Blend local opacity correction with the global field (0–1)")
    parser.add_argument("--prior-mask",action="store_true",help="Use the original source visibility mask")
    parser.add_argument("--start-from")
    parser.add_argument("--channels",type=int)
    parser.add_argument("--deadline",type=float,default=time.time()+3600)
    parser.add_argument("--batch",type=int,default=1)
    parser.add_argument("--steps",type=int,default=100000)
    args=parser.parse_args()
    if args.generated_count is None:
        args.generated_count=0 if args.projected else 12
    if args.projected and (args.mode not in ("encode","replay") or args.voxel):
        parser.error("Projected decoding applies only to image encoding and archive replay")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if args.view_highpass_strength is not None and not 0<=args.view_highpass_strength<=1:
        parser.error("Direct novel-view highpass strength must be between zero and one")
    if args.mode=="replay":
        if not all((args.archive,args.checkpoint,args.output)):
            parser.error("Replay requires --archive, --checkpoint and --output")
        with torch.backends.cudnn.flags(enabled=torch.backends.cudnn.enabled,benchmark=False,deterministic=True,allow_tf32=torch.backends.cudnn.allow_tf32):
            replay(args.archive,args.checkpoint,args.output,args.device,args.novel_count,args.novel_head,args.view_highpass_strength,args.projected)
    elif args.mode=="encode":
        if not (args.checkpoint and args.output and (args.image or args.voxel)):
            parser.error("Encoding requires --checkpoint, --output and --image or --voxel")
        if args.shape_strength is not None and (not 0<=args.shape_strength<=1 or (args.color_only and args.shape_strength!=0)):
            parser.error("Shape strength must be between zero and one, and zero for color-only mode")
        with torch.backends.cudnn.flags(enabled=torch.backends.cudnn.enabled,benchmark=False,deterministic=True,allow_tf32=torch.backends.cudnn.allow_tf32):
            encode_input(args)
    elif args.mode=="probe":
        probe(args.device,args.limit)
    elif args.mode=="quantization-probe":
        if not args.checkpoint:
            parser.error("Quantization probe requires --checkpoint")
        quantization_probe(args.checkpoint,args.device,args.limit)
    elif args.mode=="recover-pixel-prior":
        if not all((args.checkpoint,args.output)):
            parser.error("Pixel prior recovery requires --checkpoint and --output")
        recover_pixel_prior(args.checkpoint,args.output)
    else:
        if not args.geometry:
            parser.error("Training requires --geometry")
        train(args.mode,args.geometry,args.deadline,args.batch,args.steps,args.start_from,args.channels)


if __name__=="__main__":
    main()
