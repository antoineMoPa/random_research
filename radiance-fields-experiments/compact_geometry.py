"""Train a compact posed depth or silhouette latent and evaluate voxel fusion."""
import argparse
import copy
import fcntl
import json
from html import escape
from statistics import mean
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from compact_latent import EXPERIMENT, GLOBAL_SIZE, load_compact, offset_cameras
from compact_latent_progress import TASK, write_html
from novel_view import TargetRows, VIEWS, append, arrays, pipeline, pose, write_json
from novel_view_fusion import evaluation_examples
from novel_view_spatial import loss
from rolling_orbit import source_image, CAMERAS, orbit_scores
from opacity_calibration import held_out_examples
from seen_comparison import examples as seen_examples
from rolling_orbit import fresh_examples
from radiance_cycle.core import ray_samples

ROOT = EXPERIMENT / "geometry"
PARENT = EXPERIMENT / "stage-19-inference.pt"
SEED = 20261224


class GeometryLatent(nn.Module):
    """Independent RGB encoder, compact world latent and posed geometry decoder."""

    def __init__(self, parent, kind, shared_only=False, native_mask=True):
        super().__init__()
        self.kind = kind
        self.shared_only=shared_only
        self.generator = copy.deepcopy(parent.generator)
        if shared_only:
            # These layers are only used for encoding an independent RGB image.
            # A parent-shared latent already contains both global and spatial codes.
            for name in ("encoder","source_film","world_grid","world_lift"):
                if hasattr(self.generator,name):
                    delattr(self.generator,name)
        self.compress = copy.deepcopy(parent.latent_compress)
        self.expand = copy.deepcopy(parent.latent_expand)
        self.spatial_shape = parent.latent_shape
        # A depth-specific global residual lets the auxiliary model learn
        # geometry context without enlarging the stored shared latent.
        width = 4608 if kind == "depth" else 1024
        self.global_context = nn.Sequential(
            nn.LayerNorm(GLOBAL_SIZE), nn.Linear(GLOBAL_SIZE, width), nn.SiLU(),
            nn.Linear(width, GLOBAL_SIZE),
        )
        nn.init.zeros_(self.global_context[-1].weight)
        nn.init.zeros_(self.global_context[-1].bias)
        if kind=="mask" and native_mask:
            self.mask_spatial=nn.Sequential(
                nn.Conv2d(16*16,48,1),nn.SiLU(),
                nn.Conv2d(48,32,3,padding=1),nn.SiLU(),
                nn.ConvTranspose2d(32,16,4,stride=2,padding=1),nn.SiLU(),
                nn.Conv2d(16,1,3,padding=1),
            )
            nn.init.zeros_(self.mask_spatial[-1].weight)
            nn.init.zeros_(self.mask_spatial[-1].bias)

    def encode(self, images, cameras):
        if self.shared_only:
            raise ValueError("Decoder-only geometry weights require a stage 19 shared latent")
        batch, count = images.shape[:2]
        coordinates = pose(cameras, images.device).repeat(batch, 1)
        flat = images.flatten(0, 1)
        global_code = self.generator.encode_source(flat, coordinates)
        spatial = self.generator.world_features(global_code, flat, coordinates)
        global_code = global_code.reshape(batch, count, GLOBAL_SIZE).mean(1)
        global_code = global_code + self.global_context(global_code)
        spatial = self.compress(spatial).reshape(batch, count, *self.spatial_shape).mean(1)
        return torch.cat((global_code, spatial.flatten(1)), 1)

    def from_parent_latent(self, latent, parent):
        """Repack a stored stage 19 code without running a second image encoder."""
        global_code, world = parent.unpack(latent)
        global_code = global_code + self.global_context(global_code)
        return torch.cat((global_code, self.compress(world).flatten(1)), 1)

    def encode_voxels(self, field, parent):
        return self.from_parent_latent(parent.encode(field), parent)

    def render(self, latent, cameras):
        batch, count = len(latent), len(cameras)
        global_code = latent[:, :GLOBAL_SIZE]
        spatial = self.expand(latent[:, GLOBAL_SIZE:].reshape(batch, *self.spatial_shape))
        coordinates = pose(cameras, latent.device).repeat(batch, 1)
        code = self.generator.condition_features(
            global_code.repeat_interleave(count, 0), coordinates,
            spatial.repeat_interleave(count, 0),
        )
        logits=self.generator.decoder(code).float().movedim(1,-1)
        if self.kind=="mask" and hasattr(self,"mask_spatial"):
            rays=[]
            for camera in cameras:
                xyz,delta=ray_samples(*camera,32,16,latent.device)
                grid=xyz[..., [2,1,0]].reshape(1,32,32,16,3).expand(batch,-1,-1,-1,-1)
                values=F.grid_sample(spatial.float(),grid,align_corners=True)
                valid=(delta>0).reshape(1,1,32,32,1)
                rays.append((values*valid).permute(0,1,4,2,3).flatten(1,2))
            detail=self.mask_spatial(torch.stack(rays,1).flatten(0,1)).float().movedim(1,-1)
            output=(logits[...,3:]+detail).sigmoid()
        elif self.kind=="mask":
            output=logits[...,3:].sigmoid()
        else:
            output=logits[..., (0,3)].sigmoid()
        return output.unflatten(0, (batch, count))


def depth_target(field, camera, side=64, steps=48):
    """Expected first-hit depth, in world-camera coordinates, and ray opacity."""
    xyz, delta = ray_samples(*camera, side, steps, field.device)
    grid = xyz[..., [2, 1, 0]].reshape(1, side, side, steps, 3).expand(len(field), -1, -1, -1, -1)
    occupancy = F.grid_sample(field[..., 3].unsqueeze(1), grid, align_corners=True)[:, 0]
    sigma = -torch.log1p(-occupancy.clamp(0, 1 - 1e-6)) / (2 / (field.shape[1] - 1))
    alpha = -torch.expm1(-sigma * delta.reshape(1, side, side, 1))
    trans = torch.cumprod(torch.cat((torch.ones_like(alpha[..., :1]), 1 - alpha + 1e-10), -1), -1)
    weights = alpha * trans[..., :-1]
    coordinates = pose([camera], field.device)[0]
    sy, cy, sp, cp = coordinates[:4]
    forward = torch.stack((-sy * cp, -sp, -cy * cp))
    relative = ((xyz @ forward) / (2 * np.sqrt(3)) + .5).reshape(1, side, side, steps)
    mask = weights.sum(-1).clamp(0, 1)
    depth = (weights * relative).sum(-1) / mask.clamp_min(1e-6)
    return torch.stack((depth, mask), -1)


def normalized_error(value, weight):
    return (value * weight).sum() / weight.sum().clamp_min(1)


def auxiliary_loss(prediction, target, kind):
    mask = target[..., 1]
    alpha = prediction[..., -1].clamp(1e-5, 1 - 1e-5)
    result = F.binary_cross_entropy(alpha, mask) + .5 * (1 - (2 * (alpha * mask).sum() + 1) / (alpha.sum() + mask.sum() + 1))
    if kind == "mask":
        contour=(F.max_pool2d(mask[:,None],3,1,1)+F.max_pool2d(-mask[:,None],3,1,1))[:,0]
        residual=alpha-mask
        result=result+.8*normalized_error(residual.abs(),contour)
        for axis in (-1,-2):
            width=mask.shape[axis]-1
            neighbors=torch.maximum(contour.narrow(axis,0,width),contour.narrow(axis,1,width))
            result=result+.25*normalized_error(residual.diff(dim=axis).abs(),neighbors)
    if kind == "depth":
        residual = prediction[..., 0] - target[..., 0]
        result = result + 5 * normalized_error(residual.abs(), mask)
        for axis in (-1, -2):
            border = mask.diff(dim=axis).abs()
            valid = mask.narrow(axis, 0, mask.shape[axis] - 1) * (1 - border)
            result = result + normalized_error(residual.diff(dim=axis).abs(), valid)
    return result


def save(module, path, **metadata):
    pending = path.with_suffix(".pending")
    torch.save(dict(state={key: value.detach().half().cpu() for key, value in module.state_dict().items()}, **metadata), pending)
    pending.replace(path)


def load_geometry_state(model,state):
    """Warm-start the native mask projection from a previous low-resolution mask."""
    missing,unexpected=model.load_state_dict(state,strict=False)
    expected={key for key in model.state_dict() if key.startswith("mask_spatial.")}
    if unexpected or (missing and set(missing)!=expected):
        raise ValueError(f"Incompatible geometry checkpoint: missing {missing}, unexpected {unexpected}")


def load_aux(parent, kind, device="cuda", checkpoint=None):
    saved = torch.load(checkpoint or ROOT / f"{kind}.pt", weights_only=True, map_location="cpu")
    model = GeometryLatent(parent,kind,shared_only=saved.get("shared_only",False),
                           native_mask=any(key.startswith("mask_spatial.") for key in saved["state"]))
    load_geometry_state(model,saved["state"])
    return model.to(device).eval().requires_grad_(False)


def shared_decoder_path(kind):
    path=ROOT/f"{kind}-shared-decoder.pt"
    verification=ROOT/f"{kind}-shared-decoder-verification.json"
    if not path.is_file() or not verification.is_file():
        return None
    record=json.loads(verification.read_text())
    if (record["exact_output_equal"] and record["source_checkpoint"]==pipeline.training.digest(ROOT/f"{kind}.pt")
            and record["checkpoint_sha256"]==pipeline.training.digest(path)):
        return path
    return None


def export_shared_geometry(kind,device="cpu"):
    """Remove independent encoder weights and verify the shared decoder is exact."""
    parent=load_compact(PARENT,device)
    checkpoint=ROOT/f"{kind}.pt"
    model=load_aux(parent,kind,device,checkpoint)
    original=torch.load(checkpoint,weights_only=True,map_location="cpu")
    prefixes=tuple(f"generator.{name}." for name in ("encoder","source_film","world_grid","world_lift"))
    reduced=GeometryLatent(parent,kind,shared_only=True,native_mask=hasattr(model,"mask_spatial")).to(device).eval()
    load_geometry_state(reduced,{k:v for k,v in original["state"].items() if not k.startswith(prefixes)})
    source,views,_,_=arrays(include_codes=False)
    ids=np.array([42,1024])
    images=torch.from_numpy(source[ids]).to(device).float()[:,None]/255
    extra=torch.from_numpy(views[ids[:,None],np.array([0,2])[None,:],...,:3]).to(device).float()/255
    cameras=(pipeline.ISO,)
    requested=parent.candidate_cameras()
    field=next(iter(evaluation_examples("held_out",held_out_examples)))[2][None].to(device)
    with torch.inference_mode():
        codes={"one-image":parent.encode_images(images,cameras),
               "three-images":parent.encode_images(torch.cat((images,extra),1),(pipeline.ISO,VIEWS[0],VIEWS[2])),
               "voxel-input":parent.encode(field)}
        for route,common in codes.items():
            full=model.render(model.from_parent_latent(common,parent),requested)
            compact=reduced.render(reduced.from_parent_latent(common,parent),requested)
            if not torch.equal(full,compact):
                raise ValueError(f"Shared decoder changed {route} outputs")
    path=ROOT/f"{kind}-shared-decoder.pt"
    save(reduced,path,kind=kind,shared_only=True,steps=original["steps"],
         parameters=sum(p.numel() for p in reduced.parameters()),source_checkpoint=pipeline.training.digest(checkpoint))
    evidence=dict(kind=kind,bytes=path.stat().st_size,original_bytes=checkpoint.stat().st_size,
                   checkpoint_sha256=pipeline.training.digest(path),source_checkpoint=pipeline.training.digest(checkpoint),
                   exact_output_equal=True,device=device,source_rows=[42,1024],routes=list(codes))
    write_json(ROOT/f"{kind}-shared-decoder-verification.json",evidence)
    print(evidence,flush=True)


class TrainingRows:
    def __init__(self):
        self.source, self.views, _, ready = arrays(include_codes=False)
        self.ids = np.flatnonzero(ready)
        self.fields = TargetRows()
        self.rng = np.random.default_rng(SEED)
        self.noise = torch.Generator(device="cuda").manual_seed(SEED + 1)

    def batch(self, count, multiple=False):
        indices = self.rng.choice(self.ids, count, replace=False)
        if self.rng.random() < .5:
            images = torch.from_numpy(self.source[indices]).cuda().float() / 255
            cameras = [pipeline.ISO]
        else:
            index = int(self.rng.integers(len(VIEWS)))
            images = torch.from_numpy(self.views[indices, index, ..., :3]).cuda().float() / 255
            cameras = [VIEWS[index]]
        images = images[:, None]
        if multiple:
            extra = self.rng.choice(len(VIEWS), 2, replace=False)
            additional = torch.from_numpy(self.views[indices[:, None], extra[None, :], ..., :3]).cuda().float() / 255
            images = torch.cat((images, additional), 1)
            cameras += [VIEWS[int(index)] for index in extra]
        background = images.new_tensor(pipeline.BACKGROUND)
        clean = torch.where((pipeline.quantize(images) == pipeline.quantize(background)).all(-1, keepdim=True), background, images)
        images = pipeline.noisy_background(clean.flatten(0, 1), background, pipeline.quantize(background), .5, .1, self.noise, diverse=True).unflatten(0, clean.shape[:2])
        fields = torch.stack([self.fields.row(int(index)) for index in indices])
        return images, cameras, fields


def train_aux(kind, deadline, batch_size=6, max_steps=100000, rate=.00015, resume=False,native_mask=True):
    ROOT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED + (kind == "mask"))
    parent = load_compact(PARENT)
    model = GeometryLatent(parent,kind,native_mask=native_mask).cuda().train().requires_grad_(True)
    previous = ROOT / f"{kind}.pt"
    previous_steps = 0
    earlier_history = []
    warm_start=None
    if resume:
        state = torch.load(previous, weights_only=True, map_location="cpu")
        load_geometry_state(model,state["state"])
        previous_steps = state["steps"]
        warm_start=dict(steps=previous_steps,sha256=pipeline.training.digest(previous))
        earlier_history = json.loads((ROOT/f"{kind}-training.json").read_text()).get("loss",[])
        rate *= .5
    rows = TrainingRows()
    rows.rng = np.random.default_rng(SEED + previous_steps)
    rows.noise.manual_seed(SEED + previous_steps + 1)
    field_mix = .2 if resume or kind=="mask" else 0.
    if not field_mix:
        del parent
    parameters = sum(p.numel() for p in model.parameters())
    recipe = dict(kind=kind, parameters=parameters, fp16_weight_bytes=2*parameters,
                  parent_sha256=pipeline.training.digest(PARENT), dataset_sha256=rows.fields.digest,
                  seed=SEED + (kind=="mask"), rate=rate, batch_size=batch_size, max_steps=max_steps,
                  field_mix=field_mix, previous_steps=previous_steps,warm_start=warm_start,
                  native_mask_projection=kind=="mask" and native_mask,shared_image_mix=.2 if kind=="mask" else 0.,
                  deadline=deadline, latent_values=GLOBAL_SIZE+int(np.prod(model.spatial_shape)),
                  target="expected first-hit depth and ray opacity" if kind=="depth" else "ray opacity",
                  source_plan="1 or 3 posed RGB inputs; observed target every third step",
                  loss="opacity BCE/Dice; depth foreground absolute and gradient error" if kind=="depth" else "opacity BCE/Dice with contour-band and local silhouette gradient errors")
    write_json(ROOT/f"{kind}-recipe.json",recipe)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, fused=True)
    history = []
    start = time.time()
    step = previous_steps
    while time.time() < deadline and step < max_steps:
        step += 1
        images, cameras, field = rows.batch(batch_size, multiple=step % 5 == 0)
        target_camera = cameras[0] if step % 3 == 0 else VIEWS[int(rows.rng.integers(len(VIEWS)))]
        with torch.no_grad():
            target = depth_target(field, target_camera)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            from_voxels = field_mix and step%5==0
            if from_voxels:
                latent = model.encode_voxels(field, parent)
            elif kind=="mask" and step%5==1:
                latent = model.from_parent_latent(parent.encode_images(images,cameras),parent)
            else:
                latent = model.encode(images, cameras)
            prediction = model.render(latent, [target_camera])[:, 0]
        objective = auxiliary_loss(prediction, target, kind)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        history.append(float(objective.detach()))
        if step == 1 or step % 100 == 0:
            print(kind, step, "loss", round(mean(history[-100:]), 4), "seconds", round(time.time() - start), flush=True)
        if step % 500 == 0:
            save(model, previous, kind=kind, steps=step, parameters=parameters)
            write_json(ROOT / f"{kind}-training.json", dict(steps=step, parameters=parameters, loss=earlier_history+history[::10], start=start))
    if step > previous_steps:
        save(model, previous, kind=kind, steps=step, parameters=parameters)
        write_json(ROOT / f"{kind}-training.json", dict(steps=step, parameters=parameters, loss=earlier_history+history[::10], start=start, end=time.time()))
        recipe.update(steps_completed=step, checkpoint_sha256=pipeline.training.digest(previous))
        write_json(ROOT/f"{kind}-recipe.json",recipe)
    return step


def project_maps(maps, cameras, kind, side=32):
    """Lift camera depth/silhouette measurements to voxel-aligned evidence."""
    b, v = maps.shape[:2]
    coordinates = pose(cameras, maps.device)
    sy, cy, sp, cp = coordinates[:, :4].unbind(1)
    right = torch.stack((cy, torch.zeros_like(sy), -sy), -1)
    up = torch.stack((-sy * sp, cp, -cy * sp), -1)
    forward = torch.stack((-sy * cp, -sp, -cy * cp), -1)
    axis = torch.linspace(-1, 1, side, device=maps.device)
    xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    grid = torch.stack((xyz @ right.T, xyz @ up.T), -1).transpose(0, 1) / 1.08
    sampled = F.grid_sample(maps.flatten(0, 1).movedim(-1, 1).float(),
                            grid[:, :, None].repeat(b, 1, 1, 1), align_corners=False)
    sampled = sampled.reshape(b, v, maps.shape[-1], side, side, side)
    confidence = sampled[:, :, -1:]
    if kind == "mask":
        return torch.cat((confidence.mean(1), confidence.amin(1), confidence.amax(1)), 1)
    depth = (xyz @ forward.T).T.reshape(1, v, 1, side, side, side) / (2 * np.sqrt(3)) + .5
    difference = depth - sampled[:, :, :1]
    surface = confidence * torch.exp(-difference.square() / .0015)
    free = confidence * torch.sigmoid(-difference * 40 - 1.5)
    behind = confidence * torch.sigmoid(difference * 40 - 1.5)
    return torch.cat(tuple(torch.cat((x.mean(1), x.amax(1)), 1) for x in (surface, free, behind, confidence)), 1)


class GeometryFusion(nn.Module):
    def __init__(self, evidence_channels=11):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv3d(4 + evidence_channels, 32, 3, padding=1), nn.SiLU(),
            nn.Conv3d(32, 32, 3, padding=1), nn.SiLU(),
            nn.Conv3d(32, 24, 3, padding=1), nn.SiLU(),
            nn.ConvTranspose3d(24, 12, 4, 2, 1), nn.SiLU(),
            nn.Conv3d(12, 4, 3, padding=1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, field, evidence, geometry_only=False):
        logits = torch.logit(field.float().movedim(-1, 1).clamp(1e-5, 1 - 1e-5))
        residual = self.network(torch.cat((F.avg_pool3d(logits, 2), evidence), 1))
        refined=(logits + residual.float()).sigmoid().movedim(1,-1)
        return torch.cat((field[...,:3],refined[...,3:]),-1) if geometry_only else refined


def evidence_for(parent, depth, mask, images, cameras, candidate_limit=None, shared_codes=False):
    latent = parent.encode_images(images, cameras)
    result = parent.reconstruct(latent, True, cameras[0])
    candidates = parent.candidate_cameras(cameras[0])
    if candidate_limit is not None:
        candidates = tuple(candidates[i] for i in np.linspace(0,len(candidates)-1,candidate_limit,dtype=int)) if candidate_limit else ()
    novel = tuple(dict.fromkeys((*cameras, *candidates)))
    def auxiliary_code(model):
        return model.from_parent_latent(latent,parent) if shared_codes else model.encode(images,cameras)
    depth_maps = depth.render(auxiliary_code(depth), novel) if depth else None
    mask_maps = mask.render(auxiliary_code(mask), novel) if mask else None
    zero = result.new_zeros
    d = project_maps(depth_maps, novel, "depth") if depth_maps is not None else zero((len(images), 8, 32, 32, 32))
    m = project_maps(mask_maps, novel, "mask") if mask_maps is not None else zero((len(images), 3, 32, 32, 32))
    return result, torch.cat((d, m), 1), novel, depth_maps, mask_maps


def evidence_for_voxels(parent, depth, mask, field, candidate_limit=None):
    """A matching auxiliary geometry route for the existing voxel-to-latent input."""
    latent = parent.encode(field)
    result = parent.reconstruct(latent, True)
    novel = parent.candidate_cameras()
    if candidate_limit is not None and candidate_limit:
        novel = tuple(novel[i] for i in np.linspace(0,len(novel)-1,candidate_limit,dtype=int))
    elif candidate_limit == 0:
        novel = (pipeline.ISO,)
    dmaps = depth.render(depth.encode_voxels(field,parent), novel) if depth else None
    mmaps = mask.render(mask.encode_voxels(field,parent), novel) if mask else None
    d = project_maps(dmaps, novel, "depth") if dmaps is not None else field.new_zeros((len(field),8,32,32,32))
    m = project_maps(mmaps, novel, "mask") if mmaps is not None else field.new_zeros((len(field),3,32,32,32))
    return result, torch.cat((d,m),1), novel, dmaps, mmaps


def train_fusion(kind, deadline, max_steps=100000, batch_size=3):
    torch.manual_seed(SEED)
    parent = load_compact(PARENT)
    depth = load_aux(parent, "depth")
    mask = load_aux(parent, "mask") if kind == "depth-mask" else None
    modes = ("control", "parent-depth", kind) if kind == "depth" else ("depth-cont", "mask-only", kind)
    models = {mode: GeometryFusion().cuda() for mode in modes}
    if kind == "depth-mask":
        state = torch.load(ROOT / "fusion-depth.pt", weights_only=True, map_location="cpu")["state"]
        for model in models.values():
            model.load_state_dict(state)
    optimizers = {mode: torch.optim.AdamW(model.parameters(), lr=.0003, fused=True) for mode, model in models.items()}
    rows = TrainingRows()
    recipe = dict(kind=kind, modes=list(modes), seed=SEED, batch_size=batch_size,
                  rate=.0003, deadline=deadline, max_steps=max_steps,geometry_only=kind=="depth-mask",
                  parent_sha256=pipeline.training.digest(PARENT), dataset_sha256=rows.fields.digest,
                  auxiliary={name:pipeline.training.digest(ROOT/f"{name}.pt") for name in ("depth","mask") if (ROOT/f"{name}.pt").is_file()})
    write_json(ROOT/f"fusion-{kind}-recipe.json",recipe)
    history = {mode: [] for mode in modes}
    step = 0
    while time.time() < deadline and step < max_steps:
        step += 1
        images, cameras, target = rows.batch(batch_size, multiple=step % 3 == 0)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            candidate_limit = 0 if step%5==0 else 3 if step%5==1 else None
            if step%5==2:
                baseline, evidence, novel, _, _ = evidence_for_voxels(parent,depth,mask,target,candidate_limit)
            else:
                baseline, evidence, novel, _, _ = evidence_for(parent, depth, mask, images, cameras, candidate_limit,shared_codes=step%5==3)
            if kind == "depth":
                maps = torch.stack([depth_target(baseline.float(), camera) for camera in novel], 1)
                parent_evidence = torch.cat((project_maps(maps, novel, "depth"), torch.zeros_like(evidence[:,8:])), 1)
        for mode, model in models.items():
            optimizer = optimizers[mode]
            optimizer.zero_grad(set_to_none=True)
            feature = evidence
            if mode == "control":
                feature = torch.zeros_like(evidence)
            elif mode == "parent-depth":
                feature = parent_evidence
            elif mode == "depth-cont":
                feature = evidence.clone()
                feature[:, 8:] = 0
            elif mode == "mask-only":
                feature = evidence.clone()
                feature[:, :8] = 0
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = model(baseline, feature, geometry_only=kind=="depth-mask")
            objective = loss(prediction, target, orbit=step % 4 == 0, visible_color_weight=.2, visible_detail_weight=.15)
            objective.backward()
            optimizer.step()
            history[mode].append(float(objective.detach()))
        if step == 1 or step % 100 == 0:
            print("fusion", step, {mode: round(mean(values[-100:]), 4) for mode, values in history.items()}, flush=True)
        if step % 500 == 0:
            for mode, model in models.items():
                save(model, ROOT / f"fusion-{mode}.pt", steps=step)
    if step:
        for mode, model in models.items():
            save(model, ROOT / f"fusion-{mode}.pt", steps=step)
        write_json(ROOT / f"fusion-{kind}-training.json", dict(steps=step, loss={m: v[::10] for m, v in history.items()}))
        recipe.update(steps_completed=step, checkpoints={mode:pipeline.training.digest(ROOT/f"fusion-{mode}.pt") for mode in modes})
        write_json(ROOT/f"fusion-{kind}-recipe.json",recipe)
    return step


def paired_reconstruction(rows_by_cohort):
    """Scene-paired uncertainty intervals for the marginal auxiliary contribution."""
    comparisons=(("depth","control"),("depth","parent-depth"),
                 ("depth-shared-code","depth"),("depth-observed-only","depth"),
                 ("depth-three","depth"),("depth-twelve","depth"),("depth-opacity-only","depth"),("depth-opacity-only","control-opacity-only"),
                 ("depth-mask","depth-cont"),("mask-only","depth-cont"),("depth-mask","mask-only"),
                 ("depth-mask-shared-code","depth-mask"),("mask-shared-code","mask-only"))
    rng=np.random.default_rng(SEED+83)
    result=[]
    for cohort,rows in rows_by_cohort.items():
        for count in (1,3,0):
            selected=[row for row in rows if row["sources"]==count]
            for candidate,baseline in comparisons:
                if candidate not in selected[0]["modes"] or baseline not in selected[0]["modes"]:
                    continue
                sample=rng.integers(len(selected),size=(2000,len(selected)))
                metrics={}
                for metric in ("iou","orbit_iou","orbit_rgb_mae"):
                    differences=np.array([row["modes"][candidate][metric]-row["modes"][baseline][metric] for row in selected])
                    interval=np.quantile(differences[sample].mean(1),(.025,.975))
                    metrics[metric]=dict(delta=float(differences.mean()),low=float(interval[0]),high=float(interval[1]))
                result.append(dict(cohort=cohort,sources=count,candidate=candidate,baseline=baseline,
                                   scenes=len(selected),metrics=metrics))
    return result


@torch.inference_mode()
def evaluate(kind, limit=None):
    from PIL import Image
    import base64
    from io import BytesIO
    parent = load_compact(PARENT)
    depth = load_aux(parent, "depth")
    mask = load_aux(parent, "mask") if kind == "depth-mask" else None
    mask_lowres=load_aux(parent,"mask",checkpoint=ROOT/"mask-lowres.pt") if mask is not None and (ROOT/"mask-lowres.pt").is_file() else None
    image_only = None
    comparison = ROOT/"depth-image-only.pt"
    if comparison.is_file():
        image_only = GeometryLatent(parent,"depth").cuda().eval()
        image_only.load_state_dict(torch.load(comparison,weights_only=True,map_location="cpu")["state"])
    modes = ["control", "parent-depth", "depth"] + (["depth-cont", "mask-only", "depth-mask"] if kind == "depth-mask" else [])
    models = {}
    for mode in modes:
        path = ROOT / f"fusion-{mode}.pt"
        if path.is_file():
            model = GeometryFusion().cuda().eval()
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["state"])
            models[mode] = model
    result = {}
    gallery = []

    def embed(images):
        pixels = torch.cat([torch.cat(row, 1) for row in images], 0)
        buffer = BytesIO()
        Image.fromarray(pipeline.quantize(pixels.clamp(0, 1)).cpu().numpy()).save(buffer, format="WEBP", quality=92)
        return "data:image/webp;base64," + base64.b64encode(buffer.getvalue()).decode()

    for cohort, factory in (("held_out", held_out_examples), ("fresh", fresh_examples)):
        rows = []
        for index, (group, name, field, rgb) in enumerate(evaluation_examples(cohort, factory)):
            if limit is not None and index >= limit:
                break
            target = field[None].cuda()
            source = source_image(target, rgb, "cuda")
            refs = [pipeline.render_field(target, *camera, side=40, steps=48, return_alpha=True) for camera in CAMERAS]
            contour_cameras=(pipeline.ISO,(90,0),(180,0))
            contour_refs=[pipeline.render_field(target,*camera,side=64,steps=48,return_alpha=True)[1] for camera in contour_cameras]
            contour_bands=[(F.max_pool2d(alpha[:,None],3,1,1)+F.max_pool2d(-alpha[:,None],3,1,1))[:,0] for alpha in contour_refs]
            for count in (1, 3, 0):
                cameras = (pipeline.ISO,) if count == 1 else (pipeline.ISO, (0, 0), (90, 0))
                if count == 0:
                    base,evidence,novel,dm,mm=evidence_for_voxels(parent,depth,mask,target)
                    cameras=novel[:1]
                else:
                    images = torch.stack([source, *[pipeline.render_field(target, *c, side=64) for c in cameras[1:]]], 1)
                    base, evidence, novel, dm, mm = evidence_for(parent, depth, mask, images, cameras)
                predictions = {"stage19": base}
                baseline_maps = torch.stack([depth_target(base, c) for c in novel], 1)
                for mode, model in models.items():
                    feature = evidence.clone()
                    if mode == "control":
                        feature.zero_()
                    elif mode == "parent-depth":
                        feature[:, :8] = project_maps(baseline_maps, novel, "depth")
                        feature[:, 8:] = 0
                    elif mode in ("depth", "depth-cont"):
                        feature[:, 8:] = 0
                    elif mode=="mask-only":
                        feature[:,:8]=0
                    geometry_only=mode in ("depth-cont","mask-only","depth-mask")
                    predictions[mode] = model(base, feature, geometry_only=geometry_only)
                    if mode in ("control","parent-depth","depth"):
                        predictions[mode+"-opacity-only"]=model(base,feature,geometry_only=True)
                if count == 0:
                    shared_evidence=evidence
                else:
                    _,shared_evidence,_,_,_=evidence_for(parent,depth,mask,images,cameras,shared_codes=True)
                if "depth" in models:
                    sd=shared_evidence.clone();sd[:,8:]=0
                    predictions["depth-shared-code"]=models["depth"](base,sd)
                    predictions["depth-shared-code-opacity-only"]=models["depth"](base,sd,geometry_only=True)
                    only_observed = torch.cat((project_maps(dm[:,:len(cameras)], cameras, "depth"),
                                               torch.zeros_like(evidence[:,8:])), 1)
                    predictions["depth-observed-only"] = models["depth"](base, only_observed)
                    code=depth.encode_voxels(target,parent) if count==0 else depth.encode(images,cameras)
                    anchor=cameras[0]
                    candidates=parent.candidate_cameras(anchor)
                    three=tuple(candidates[i] for i in np.linspace(0,len(candidates)-1,3,dtype=int))
                    for label,camera_set in (("depth-three",three),("depth-twelve",offset_cameras(anchor,12,"rings"))):
                        selected=tuple(dict.fromkeys((*cameras,*camera_set)))
                        maps=depth.render(code,selected)
                        features=torch.cat((project_maps(maps,selected,"depth"),torch.zeros_like(evidence[:,8:])),1)
                        predictions[label]=models["depth"](base,features)
                if "depth-mask" in models:
                    predictions["depth-mask-shared-code"]=models["depth-mask"](base,shared_evidence,geometry_only=True)
                if "mask-only" in models:
                    sm=shared_evidence.clone();sm[:,:8]=0
                    predictions["mask-shared-code"]=models["mask-only"](base,sm,geometry_only=True)
                reference_depth = torch.stack([depth_target(target, c) for c in novel], 1)
                depth_mae = normalized_error((dm[..., 0] - reference_depth[..., 0]).abs(), reference_depth[..., 1])
                parent_depth_mae = normalized_error((baseline_maps[..., 0] - reference_depth[..., 0]).abs(), reference_depth[..., 1])
                scores = {}
                for mode,pred in predictions.items():
                    score=orbit_scores(pred,target,refs)
                    errors=[]
                    for camera,alpha,band in zip(contour_cameras,contour_refs,contour_bands,strict=True):
                        _,predicted_alpha=pipeline.render_field(pred,*camera,side=64,steps=48,return_alpha=True)
                        errors.append(float(normalized_error((predicted_alpha-alpha).abs(),band)))
                    score["contour_mae"]=mean(errors)
                    scores[mode]=score
                entry = dict(name=name, group=group, sources=count, depth_mae=float(depth_mae), parent_depth_mae=float(parent_depth_mae), modes=scores)
                if image_only is not None:
                    code=image_only.encode_voxels(target,parent) if count==0 else image_only.encode(images,cameras)
                    original_depth=image_only.render(code,novel)
                    entry["image_only_depth_mae"]=float(normalized_error((original_depth[...,0]-reference_depth[...,0]).abs(),reference_depth[...,1]))
                if mm is not None:
                    a, b = mm[..., 0] >= .5, reference_depth[..., 1] >= .5
                    entry["mask_iou"] = float((a & b).sum() / (a | b).sum().clamp_min(1))
                    a = dm[..., 1] >= .5
                    entry["depth_mask_iou"] = float((a & b).sum() / (a | b).sum().clamp_min(1))
                    a=baseline_maps[...,1]>=.5
                    entry["stage19_mask_iou"]=float((a&b).sum()/(a|b).sum().clamp_min(1))
                    common=parent.encode(target) if count==0 else parent.encode_images(images,cameras)
                    direct_mask_maps=parent.novel_views(common,novel)[...,3:]
                    a=direct_mask_maps[...,0]>=.5
                    entry["stage19_direct_mask_iou"]=float((a&b).sum()/(a|b).sum().clamp_min(1))
                    shared_masks=mask.render(mask.from_parent_latent(common,parent),novel)
                    a=shared_masks[...,0]>=.5
                    entry["mask_shared_iou"]=float((a&b).sum()/(a|b).sum().clamp_min(1))
                    truth=reference_depth[...,1]
                    flat=truth.flatten(0,1)[:,None]
                    edge=(F.max_pool2d(flat,3,1,1)+F.max_pool2d(-flat,3,1,1))[:,0].unflatten(0,truth.shape[:2])
                    for label,predicted_mask in (("mask",mm[...,0]),("mask_shared",shared_masks[...,0]),
                            ("stage19_mask",baseline_maps[...,1]),("stage19_direct_mask",direct_mask_maps[...,0])):
                        entry[label+"_contour_mae"]=float(normalized_error((predicted_mask-truth).abs(),edge))
                        observed=len(cameras)
                        entry[label+"_observed_contour_mae"]=float(normalized_error((predicted_mask[:,:observed]-truth[:,:observed]).abs(),edge[:,:observed]))
                        pa=predicted_mask[:,:observed]>=.5;pb=truth[:,:observed]>=.5
                        entry[label+"_observed_iou"]=float((pa&pb).sum()/(pa|pb).sum().clamp_min(1))
                    if mask_lowres is not None:
                        code=mask_lowres.encode_voxels(target,parent) if count==0 else mask_lowres.encode(images,cameras)
                        lowres_mask_maps=mask_lowres.render(code,novel)
                        a=lowres_mask_maps[...,0]>=.5
                        entry["lowres_mask_iou"]=float((a&b).sum()/(a|b).sum().clamp_min(1))
                        entry["lowres_mask_contour_mae"]=float(normalized_error((lowres_mask_maps[...,0]-truth).abs(),edge))
                rows.append(entry)
                if index < 3 and count == 1:
                    render_cameras = (pipeline.ISO, (90, 0), (180, 0))
                    panels = [[pipeline.render_field(t, *c, side=96)[0].flip(0) for c in render_cameras]
                              for t in (target, *predictions.values())]
                    # Depth values use the very same world-coordinate scale for
                    # the target, frozen parent and auxiliary novel-view head.
                    def depth_rows(maps):
                        return [(map_[..., :1] * map_[..., 1:2]).expand(-1, -1, 3).flip(0)
                                for map_ in maps[0, :4]]
                    depth_panel = embed([depth_rows(reference_depth), depth_rows(baseline_maps), depth_rows(dm)])
                    mask_panel = None
                    if mm is not None:
                        truth = reference_depth[0, :4, ..., 1:2]
                        mask_rows=[truth,baseline_maps[0,:4,...,1:],direct_mask_maps[0,:4],dm[0,:4,...,1:]]
                        if mask_lowres is not None:
                            mask_rows.append(lowres_mask_maps[0,:4])
                        mask_rows.append(mm[0,:4])
                        mask_panel = embed([[x.expand(-1,-1,3).flip(0) for x in row] for row in mask_rows])
                    gallery.append((cohort, name, list(predictions), embed(panels), depth_panel, mask_panel))
            if index % 10 == 0:
                print("evaluating", cohort, index, flush=True)
        result[cohort] = rows
    summary = {cohort: {str(count): {mode: {metric: mean(row["modes"][mode][metric] for row in rows if row["sources"] == count)
              for metric in ("iou", "orbit_iou", "orbit_rgb_mae","contour_mae")} for mode in rows[0]["modes"]}
              for count in (1, 3, 0)} for cohort, rows in result.items()}
    auxiliary_summary = {cohort: {str(count): {metric: mean(row[metric] for row in rows if row["sources"] == count)
                      for metric in ("depth_mae", "parent_depth_mae", *(("image_only_depth_mae",) if image_only is not None else ()), *(("mask_iou", "depth_mask_iou","stage19_mask_iou","stage19_direct_mask_iou","mask_shared_iou",
                        "mask_contour_mae","mask_shared_contour_mae","stage19_mask_contour_mae","stage19_direct_mask_contour_mae",
                        "mask_observed_contour_mae","mask_shared_observed_contour_mae","stage19_mask_observed_contour_mae",
                        "stage19_direct_mask_observed_contour_mae","mask_observed_iou","mask_shared_observed_iou",
                        "stage19_mask_observed_iou","stage19_direct_mask_observed_iou") if mask is not None else ()), *(("lowres_mask_iou","lowres_mask_contour_mae") if mask_lowres is not None else ()))}
                      for count in (1,3,0)} for cohort,rows in result.items()}
    record = dict(kind=kind, summary=summary, auxiliary_summary=auxiliary_summary, rows=result, paired=paired_reconstruction(result), parent_sha256=pipeline.training.digest(PARENT),
                  auxiliary={name: dict(bytes=(ROOT / f"{name}.pt").stat().st_size, sha256=pipeline.training.digest(ROOT / f"{name}.pt"))
                             for name in ("depth", "mask") if (ROOT / f"{name}.pt").exists()},
                  fusion={mode:dict(bytes=(ROOT/f"fusion-{mode}.pt").stat().st_size,sha256=pipeline.training.digest(ROOT/f"fusion-{mode}.pt")) for mode in models},
                  parent_bytes=PARENT.stat().st_size,
                  shared_decoder_checkpoints={name:dict(bytes=(ROOT/f"{name}-shared-decoder.pt").stat().st_size,
                    sha256=pipeline.training.digest(ROOT/f"{name}-shared-decoder.pt")) for name in ("depth","mask")
                    if shared_decoder_path(name) is not None},
                  comparison_checkpoints={name:dict(bytes=(ROOT/f"{name}.pt").stat().st_size,sha256=pipeline.training.digest(ROOT/f"{name}.pt"))
                     for name in ("depth-image-only","mask-lowres") if (ROOT/f"{name}.pt").is_file()},limit=limit)
    def route_storage(mode):
        fusion_mode=mode.removesuffix("-opacity-only").removesuffix("-shared-code").removesuffix("-observed-only").removesuffix("-three").removesuffix("-twelve")
        if fusion_mode=="mask":fusion_mode="mask-only"
        size=record["parent_bytes"]+record["fusion"].get(fusion_mode,{}).get("bytes",0)
        values=26624
        auxiliary=record["auxiliary"] if "-shared-code" not in mode else {**record["auxiliary"],**record["shared_decoder_checkpoints"]}
        if mode.startswith("depth"):
            size+=auxiliary["depth"]["bytes"]
            if "-shared-code" not in mode:
                values+=26624
        if mode.startswith("depth-mask") or mode.startswith("mask"):
            size+=auxiliary["mask"]["bytes"]
            if "-shared-code" not in mode:
                values+=26624
        return size,values
    record["route_storage"]={mode:dict(checkpoint_bytes=route_storage(mode)[0],latent_values=route_storage(mode)[1])
                             for mode in next(iter(summary.values()))["1"]}
    write_json(ROOT / f"{kind}-evaluation.json", record)
    table = "".join(f"<tr><td>{cohort}</td><td>{'Voxel' if count=='0' else count}</td><td>{mode}</td><td>{values['iou']:.2%}</td><td>{values['orbit_iou']:.2%}</td><td>{values['orbit_rgb_mae']:.3f}</td><td>{values['contour_mae']:.4f}</td></tr>"
        for cohort, groups in summary.items() for count, group in groups.items() for mode, values in group.items())
    mask_header="<th>Stage 19 voxel mask IoU</th><th>Stage 19 direct mask IoU</th><th>Depth confidence IoU</th><th>Dedicated mask IoU</th><th>Shared mask IoU</th>" if mask is not None else ""
    if mask_lowres is not None:mask_header+="<th>Earlier lowres mask IoU</th>"
    auxiliary_table=""
    for cohort,groups in auxiliary_summary.items():
        for count,values in groups.items():
            mask_row=f"<td>{values['stage19_mask_iou']:.2%}</td><td>{values['stage19_direct_mask_iou']:.2%}</td><td>{values['depth_mask_iou']:.2%}</td><td>{values['mask_iou']:.2%}</td><td>{values['mask_shared_iou']:.2%}</td>" if mask is not None else ""
            if mask_lowres is not None:mask_row+=f"<td>{values['lowres_mask_iou']:.2%}</td>"
            auxiliary_table+=f"<tr><td>{cohort}</td><td>{'Voxel' if count=='0' else count}</td><td>{values['parent_depth_mae']:.4f}</td><td>{values.get('image_only_depth_mae',float('nan')):.4f}</td><td>{values['depth_mae']:.4f}</td>{mask_row}</tr>"
    contour_html=""
    if mask is not None:
        contour_rows="".join(f"<tr><td>{cohort}</td><td>{'Voxel' if count=='0' else count}</td><td>{v['stage19_mask_contour_mae']:.4f}</td><td>{v['stage19_direct_mask_contour_mae']:.4f}</td><td>{v.get('lowres_mask_contour_mae',float('nan')):.4f}</td><td>{v['mask_contour_mae']:.4f}</td><td>{v['mask_shared_contour_mae']:.4f}</td></tr>"
            for cohort,group in auxiliary_summary.items() for count,v in group.items())
        observed_rows="".join(f"<tr><td>{cohort}</td><td>{count}</td><td>{v['stage19_mask_observed_iou']:.2%}</td><td>{v['mask_shared_observed_iou']:.2%}</td><td>{v['stage19_mask_observed_contour_mae']:.4f}</td><td>{v['mask_shared_observed_contour_mae']:.4f}</td></tr>"
            for cohort,group in auxiliary_summary.items() for count,v in group.items() if count!="0")
        contour_html=f"<h2>Local silhouette contour error</h2><table><tr><th>Cohort</th><th>Sources</th><th>Stage 19 field</th><th>Stage 19 direct</th><th>Low-resolution mask</th><th>Native mask</th><th>Shared native mask</th></tr>{contour_rows}</table><h3>Observed-camera masks for native pixel lifting</h3><table><tr><th>Cohort</th><th>Sources</th><th>Stage 19 IoU</th><th>Shared mask IoU</th><th>Stage 19 contour</th><th>Shared mask contour</th></tr>{observed_rows}</table>"
    storage_table="".join(f"<tr><td>{mode}</td><td>{value['checkpoint_bytes']/1e6:.2f} MB</td><td>{value['latent_values']:,}</td></tr>"
                          for mode,value in record["route_storage"].items())
    paired_table="".join(f"<tr><td>{row['cohort']}</td><td>{'Voxel' if row['sources']==0 else row['sources']}</td><td>{row['candidate']} / {row['baseline']}</td><td>{row['metrics']['iou']['delta']*100:+.2f} pp [{row['metrics']['iou']['low']*100:+.2f}, {row['metrics']['iou']['high']*100:+.2f}]</td><td>{row['metrics']['orbit_iou']['delta']*100:+.2f} pp</td><td>{row['metrics']['orbit_rgb_mae']['delta']:+.4f}</td></tr>" for row in record["paired"])
    prior_path=ROOT/"depth-prior-calibration.json"
    prior_html=""
    if prior_path.is_file():
        prior=json.loads(prior_path.read_text())
        prior_rows="".join(f"<tr><td>{cohort}</td><td>{'Voxel' if count=='0' else count}</td><td>{source}</td><td>{prior['settings'][count][source]}</td><td>{value['baseline']:.2%}</td><td>{value['calibrated']:.2%}</td></tr>"
            for cohort,counts in prior["summary"].items() for count,group in counts.items() for source,value in group.items())
        prior_html=f"<h2>Direct depth-space calibration</h2><p>Surface and free-space logit weights selected on {prior['limit']} seen scenes, then applied to held-out and fresh samples. This route changes opacity alone.</p><table><tr><th>Cohort</th><th>Sources</th><th>Depth source</th><th>Strength / free weight</th><th>Stage 19 IoU</th><th>Calibrated IoU</th></tr>{prior_rows}</table>"
    latent_mix_path=ROOT/"depth-latent-mix.json"
    latent_mix_html=""
    if latent_mix_path.is_file():
        mix=json.loads(latent_mix_path.read_text())
        mix_rows="".join(f"<tr><td>{cohort}</td><td>{'Voxel' if count=='0' else count}</td><td>{mix['selected'][count]}</td><td>{v['baseline']:.2%}</td><td>{v['auxiliary']:.2%}</td><td>{v['calibrated']:.2%}</td></tr>"
                         for cohort,group in mix["summary"].items() for count,v in group.items())
        latent_mix_html=f"<h2>Direct latent-level combination</h2><p>Depth spatial codes are expanded and repacked into stage 19’s voxel decoder basis. Blend weights are selected on {mix['limit']} seen scenes, then reused on held-out and fresh scenes.</p><table><tr><th>Cohort</th><th>Sources</th><th>Selected depth weight</th><th>Stage 19 IoU</th><th>Depth latent only IoU</th><th>Blended IoU</th></tr>{mix_rows}</table>"
    nodes=[("Inputs","1 or 3 posed 64² RGB inputs, or accepted voxel encoder"),
           ("Depth latent","2,048 global + 48×8³ spatial values"),
           ("Geometry decoder","Pose-conditioned 64² first-hit depth / opacity")]
    if mask is not None:
        nodes.append(("Silhouette latent","Separate contour-supervised 26,624-value code, 32² spatial ray projection, 64² mask residual"))
    nodes.extend((("Voxel evidence","32³ depth surface, free space, projected silhouettes and confidence"),
                  ("Reconstruction","Frozen 118 MB stage 19 + residual 64³ RGBA")))
    mask_prior_html=""
    mask_prior_path=ROOT/"silhouette-prior-calibration.json"
    if mask is not None and mask_prior_path.is_file():
        prior=json.loads(mask_prior_path.read_text())
        prior_rows="".join(f"<tr><td>{cohort}</td><td>{'Voxel' if count=='0' else count}</td><td>{label}</td><td>{prior['settings'][count][label]}</td><td>{value['baseline']:.2%}</td><td>{value['calibrated']:.2%}</td></tr>"
            for cohort,counts in prior["summary"].items() for count,group in counts.items() for label,value in group.items())
        mask_prior_html=f"<h2>Direct silhouette carving</h2><p>Conservative minimum-mask carving weights calibrated on {prior['limit']} seen objects. Held-out and fresh objects use the same weights.</p><table><tr><th>Cohort</th><th>Sources</th><th>Mask source</th><th>Strength / threshold</th><th>Baseline IoU</th><th>Carved IoU</th></tr>{prior_rows}</table>"
    models_diagram = "<div style='display:flex;gap:12px;flex-wrap:wrap'>" + "".join(
        f"<div style='padding:12px;border:1px solid #abc;flex:1'><b>{title}</b><br>{detail}</div>"
        for title,detail in nodes) + "</div>"
    page = f"""<!doctype html><meta charset=utf-8><title>{kind} geometry conditioning</title>
    <style>body{{font:16px system-ui;max-width:1050px;margin:2rem auto;color:#223329}}table{{border-collapse:collapse}}td,th{{padding:.6rem;border-bottom:1px solid #ccc}}img{{width:100%;max-width:640px;image-rendering:auto}}</style>
    <h1>{kind} geometry conditioning</h1><p>Posed RGB → independent 26,624-value geometry latent → camera-conditioned depth/opacity maps → world-aligned evidence → stage 19 residual voxel refinement. Auxiliary FP16 weights: {", ".join(f"{model} {value['bytes']/1e6:.2f} MB" for model,value in record["auxiliary"].items())}.</p>
    {models_diagram}
    <h2>Model and latent sizes</h2><table><tr><th>Route</th><th>Total FP16 checkpoint files</th><th>Stored latent values</th></tr>{storage_table}</table>
    <p>The shared-code routes repack the original 26,624-value stage 19 latent instead of storing independent depth and mask codes. Verified decoder-only exports omit the unused independent RGB encoders and preserve the shared-route outputs exactly. The independent routes retain separate geometry latents. Opacity-only routes and the second-phase silhouette adapters preserve the stage 19 voxel RGB values. Observed-only, three-candidate, default six-candidate and twelve-ring depth routes reuse the same fusion weights.</p>
    <p>Training uses only the existing corpus. Evaluation uses held-out and fresh scenes with one or three real RGB inputs, and zero denotes voxel input; comparison includes the frozen stage 19 and matched residual control.</p>
    <h2>Depth prediction quality</h2><table><tr><th>Cohort</th><th>Sources</th><th>Stage 19 depth MAE</th><th>Image-only auxiliary MAE</th><th>Mixed-input auxiliary MAE</th>{mask_header}</tr>{auxiliary_table}</table>
    {contour_html}
    <h2>Voxel reconstruction quality</h2><table><tr><th>Cohort</th><th>Sources</th><th>Model</th><th>Voxel IoU</th><th>Orbit IoU</th><th>Orbit RGB MAE</th><th>Reconstructed contour MAE</th></tr>{table}</table>
    <h2>Matched auxiliary contributions</h2><p>IoU change in percentage points with a paired 95% scene-bootstrap interval (2,000 resamples). Orbit RGB error changes are lower when improved.</p>
    <table><tr><th>Cohort</th><th>Sources</th><th>Candidate / control</th><th>Voxel IoU change</th><th>Orbit IoU change</th><th>RGB error change</th></tr>{paired_table}</table>
    {prior_html}
    {latent_mix_html}
    {mask_prior_html}
    <h2>Reconstruction comparisons</h2>"""
    for cohort, name, labels, image, depth_image, mask_image in gallery:
        page += f'<h3>{escape(cohort)} · {escape(name)}</h3><p>Rows: target, {escape(", ".join(labels))}. Columns: three camera angles.</p><img src="{image}"><p>Depth rows: reference, stage 19, auxiliary. Columns: four posed cameras.</p><img src="{depth_image}">'
        if mask_image:
            page += f'<p>Silhouette rows: reference, stage 19 voxel mask, stage 19 direct mask, depth confidence, {"low-resolution mask, " if mask_lowres is not None else ""}native dedicated mask.</p><img src="{mask_image}">'
    write_html(ROOT / f"{kind}.html", page)
    print(summary, flush=True)
    publish_update(kind, page, record)
    append(dict(event="diagnostic", description=f"Compact {kind} auxiliary geometry reconstruction",
                evidence=summary))




def compact_update_page():
    """Keep the board status page small; the standard report carries full evidence."""
    window_path=ROOT/"window.json"
    window=json.loads(window_path.read_text()) if window_path.is_file() else {}
    phases=window.get("phases",{})
    detail=ROOT/"detail"
    evaluation=None
    for tag in ("final","cells-image","cells-refine","cells-stable","cells-patterns","cells","pixels","local-loss"):
        path=detail/f"{tag}-evaluation.json"
        if path.is_file():
            evaluation=json.loads(path.read_text())
            break
    stamp=time.strftime("%H:%M local")
    body=f"<h1>3D latents</h1><p class='muted'>Updated {stamp}</p><h2>Current best verified results</h2>"
    if evaluation is not None:
        summary=evaluation["summary"]
        available=next(iter(summary.values()))["1"]
        modes=list(dict.fromkeys(("stage19","direct-texture",*evaluation["variants"],*(mode+suffix for mode in evaluation["variants"] for suffix in ("-color-only","-calibrated","-prior-mask")))))
        modes=[mode for mode in modes if mode in available]
        rows=[]
        for route in next(iter(summary.values())):
            scores={}
            groups=[cohort[route] for cohort in summary.values()]
            for mode in modes:
                changes=[]
                for group in groups:
                    base,current=group["stage19"],group[mode]
                    changes.append((current["iou"]-base["iou"],current["orbit_iou"]-base["orbit_iou"],
                        (base["view_color_detail"]-current["view_color_detail"])/max(base["view_color_detail"],.001),
                        (base["view_boundary_mae"]-current["view_boundary_mae"])/max(base["view_boundary_mae"],.001),
                        (base["novel_highpass_mae"]-current["novel_highpass_mae"])/max(base["novel_highpass_mae"],.001)))
                if min(x[0] for x in changes)>=-.012 and min(x[1] for x in changes)>=-.02:
                    scores[mode]=mean(2*x[0]+x[1]+.45*x[2]+.3*x[3]+.25*x[4] for x in changes)
            selected=max(scores,key=scores.get)
            base_iou=mean(group["stage19"]["iou"] for group in groups)
            new_iou=mean(group[selected]["iou"] for group in groups)
            base_rgb=mean(group["stage19"]["view_rgb_mae"] for group in groups)
            new_rgb=mean(group[selected]["view_rgb_mae"] for group in groups)
            rows.append(f"<tr><td>{'Voxel input' if route=='0' else route+' image'+('s' if route!='1' else '')}</td><td>{escape(selected)}</td><td>{base_iou:.1%} → {new_iou:.1%}</td><td>{base_rgb:.3f} → {new_rgb:.3f}</td></tr>")
        total=evaluation.get("geometry_storage",{}).get("checkpoint_bytes",PARENT.stat().st_size)
        sizes=evaluation.get("checkpoints",{})
        if sizes:
            total+=max(v["bytes"] for k,v in sizes.items() if k!="refine-novel")+sizes.get("refine-novel",{}).get("bytes",0)
        body+=f"<p><b>~{total/1e6:.1f} MB</b> model files · 26,624-value global code + sparse 63³ local cells when available.</p><table><tr><th>Input</th><th>Best route</th><th>Voxel IoU</th><th>View RGB MAE ↓</th></tr>{''.join(rows)}</table><p class='muted'>Stage 19 → selected route, mean of the completed benchmark cohorts.</p>"
        if evaluation.get("direct_refined"):
            routes=evaluation["direct_stage19"]
            direct=evaluation.get("direct_calibrated") or evaluation["direct_refined"]
            base=mean(v["3"]["view_rgb_mae"] for v in routes.values()); new=mean(v["3"]["view_rgb_mae"] for v in direct.values())
            body+=f"<p>Refined direct head, three-image RGB error: <b>{base:.3f} → {new:.3f}</b>.</p>"
        if (detail/"cells-image-views-evaluation.json").is_file():
            body+="<p>Six parent orbit views; zero additional local generated views is the leanest tested choice.</p>"
    else:
        selected=phases.get("geometry-selection",{}).get("selected","stage19")
        body+=f"<p>Current geometry: {escape(selected)}. Full validated comparisons are in the standard report.</p>"
    body+="<h2>Ongoing experiment</h2>"
    running=[(name,value) for name,value in phases.items() if value.get("status")=="running"]
    if not running and (detail/"rgb-fit.json").is_file():
        scores=json.loads((detail/"rgb-fit.json").read_text())["summary"]
        errors=[" → ".join(f"{item['texture']:.4f}" for item in scores if item["view"]==view) for view in (0,1)]
        body+=("<p>RGB texture test complete · Stage 19 → local cells → fitted cells. "
               f"Detail error ↓ at input pose {errors[0]}, novel pose {errors[1]}.</p>")
    elif phases.get("window",{}).get("status")=="complete":
        body+="<p>Research window complete. Final comparisons available in the attached standard report.</p>"
    elif running:
        phase,info=max(running,key=lambda item:item[1]["time"])
        mode=phase.removeprefix("detail-")
        body+=f"<p><b>{escape(phase)}</b> · running</p>"
        recipe_path=ROOT/f"detail-{mode}-recipe.json"
        training_path=detail/f"{mode}-training.json"
        if recipe_path.is_file():
            recipe=json.loads(recipe_path.read_text())
            if recipe.get("frozen_voxel_codec"):
                body+=f"<p>Train {recipe['trainable_parameters']:,} image-encoder parameters; freeze voxel codec and reuse the novel-view head.</p>"
            elif recipe.get("cell_count"):
                body+=f"<p>{recipe['cell_count']:,} local cells × {recipe['channels']} values.</p>"
            if recipe.get("deadline"):
                body+=f"<p>Training target {time.strftime('%H:%M',time.localtime(recipe['deadline']))} local.</p>"
        if training_path.is_file():
            training=json.loads(training_path.read_text())
            body+=f"<p>Saved checkpoint: <b>{training['steps']:,} steps</b>.</p>"
        live_path=ROOT/"live-progress.json"
        if live_path.is_file():
            live_data=json.loads(live_path.read_text())
            if live_data.get("phase")==phase:
                sample=next((row for row in live_data["rows"] if row['cohort']=='fresh' and row['model']==mode),None)
                if sample:
                    body+=f"<p class='muted'>Live fresh-image sample at {live_data['steps']:,} steps: IoU {sample['iou']:.1%}, RGB MAE {sample['rgb']:.3f}.</p>"
    elif phases.get("detail-final",{}).get("status")=="complete":
        body+="<p>Full benchmark and real-photo gallery complete. Final replay and reproducibility verification in progress.</p>"
    else:
        body+="<p>Between experiments. The next benchmark or training run will appear here.</p>"
    body+="<p class='muted'>Full architecture, images, baseline comparisons and experimental history: attached latest.html. Real-photo novel views: attached internet objects report.</p>"
    return "<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>3D latents · Progress</title><style>body{font:15px system-ui,sans-serif;color:#17221e;background:#f8faf9;margin:0}main{max-width:740px;margin:2rem auto;padding:0 1rem}h1{font-size:1.6rem;margin:0}h2{font-size:1.15rem;margin:1.4rem 0 .5rem}p{margin:.5rem 0;line-height:1.4}.muted{color:#52635a;font-size:.88rem}table{border-collapse:collapse;width:100%;background:white}th,td{text-align:left;padding:.45rem;border-bottom:1px solid #dce4df}th{font-size:.83rem}td{font-size:.9rem}</style><main>"+body+"</main></html>"


def publish_report_section(kind, body, *, live=False):
    """Write full standard evidence and a compact board summary atomically."""
    start,end=f"<!-- geometry-{kind}-start -->",f"<!-- geometry-{kind}-end -->"
    section=start+"<section>"+body+"</section>"+end
    with (ROOT/"report.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        latest=EXPERIMENT.parent.parent/"latest.html"
        # Keep the selected model and its matched gallery together. Archive
        # legacy diagnostics instead of accumulating them in the board report.
        if ((ROOT/"detail"/"current-model.json").exists() or (ROOT/"detail"/"precision"/"selected.json").exists()) and latest.exists() and "3D latents · Selected model" in latest.read_text():
            from precision.report import publish
            archive=ROOT/"detail"/"experiment-history.html"
            old=archive.read_text() if archive.exists() else "<!doctype html><meta charset=utf-8><main></main>"
            if start in old:
                old=old[:old.index(start)]+section+old[old.index(end)+len(end):]
            else:
                old=old.replace("</main>",section+"</main>")
            write_html(archive,old)
            publish(f"{time.strftime('%H:%M')} · {kind.replace('-', ' ')} · " +
                    ("Progress refreshed." if live else "Evaluation complete. Selected model unchanged."))
            return
        for path in (latest,):
            original=path.read_text()
            if start in original:
                original=original[:original.index(start)]+section+original[original.index(end)+len(end):]
            elif live and "<main>" in original:
                original=original.replace("<main>","<main>"+section,1)
            elif "</main>" in original:
                original=original.replace("</main>",section+"</main>",1)
            else:
                original+=section
            write_html(path,original)
        write_html(TASK/"update.html",compact_update_page())
        fcntl.flock(lock,fcntl.LOCK_UN)


def publish_update(kind,page,record):
    """Keep the three board attachments stable and append the completed experiment."""
    publish_report_section(kind,page[page.index("<h1>"):])


@torch.inference_mode()
def calibrate_prior(device="cpu",limit=8):
    """Compare a direct depth surface/free-space prior against learned fusion."""
    parent=load_compact(PARENT,device)
    depth=load_aux(parent,"depth",device)
    strengths=(0.,.25,.5,1.,2.,4.)
    free_weights=(.5,1.,2.)
    settings=list(dict.fromkeys((strength,weight if strength else 0.) for strength in strengths for weight in free_weights))
    results={}
    cohorts=(("seen",seen_examples),("held_out",held_out_examples),("fresh",fresh_examples))
    for cohort,factory in cohorts:
        rows=[]
        for i,(group,name,field,rgb) in enumerate(evaluation_examples(cohort,factory)):
            if i>=limit:
                break
            target=field[None].to(device)
            source=source_image(target,rgb,device)
            for count in (1,3,0):
                if count:
                    cameras=(pipeline.ISO,) if count==1 else (pipeline.ISO,(0,0),(90,0))
                    images=torch.stack([source,*[pipeline.render_field(target,*c,side=64) for c in cameras[1:]]],1)
                    baseline,evidence,novel,_,_=evidence_for(parent,depth,None,images,cameras)
                else:
                    baseline,evidence,novel,_,_=evidence_for_voxels(parent,depth,None,target)
                parent_maps=torch.stack([depth_target(baseline,camera) for camera in novel],1)
                sources={"auxiliary":evidence[:,:8],"parent":project_maps(parent_maps,novel,"depth")}
                reference=target[...,3]>=.5
                logits=torch.logit(baseline[...,3].clamp(1e-5,1-1e-5))
                scores={}
                for kind,features in sources.items():
                    surface=F.interpolate(features[:,0:1],size=(64,64,64),mode="trilinear",align_corners=True)[:,0]
                    free=F.interpolate(features[:,2:3],size=(64,64,64),mode="trilinear",align_corners=True)[:,0]
                    values={}
                    for strength,weight in settings:
                        predicted=(logits+strength*(surface-weight*free))>=0
                        values[f"{strength:g}/{weight:g}"]=float((predicted&reference).sum()/(predicted|reference).sum().clamp_min(1))
                    scores[kind]=values
                rows.append(dict(name=name,sources=count,scores=scores))
            print("direct prior",cohort,i,flush=True)
        results[cohort]=rows
    selected={}
    for count in (1,3,0):
        selected[str(count)]={}
        for kind in ("auxiliary","parent"):
            rows=[row for row in results["seen"] if row["sources"]==count]
            selected[str(count)][kind]=max(rows[0]["scores"][kind],key=lambda key:mean(row["scores"][kind][key] for row in rows))
    summary={cohort:{str(count):{kind:dict(baseline=mean(row["scores"][kind]["0/0"] for row in rows if row["sources"]==count),
                       calibrated=mean(row["scores"][kind][selected[str(count)][kind]] for row in rows if row["sources"]==count))
                       for kind in ("auxiliary","parent")} for count in (1,3,0)} for cohort,rows in results.items()}
    record=dict(settings=selected,summary=summary,rows=results,limit=limit)
    write_json(ROOT/"depth-prior-calibration.json",record)
    print(summary,flush=True)


@torch.inference_mode()
def calibrate_latent_mix(device="cpu",limit=4):
    """Test direct geometry-latent reuse and latent-level combination."""
    from latent_noise_probe import geometry
    parent=load_compact(PARENT,device)
    depth=load_aux(parent,"depth",device)
    weights=(0.,.1,.25,.5,1.)
    results={}
    for cohort,factory in (("seen",seen_examples),("held_out",held_out_examples),("fresh",fresh_examples)):
        rows=[]
        for i,(group,name,field,rgb) in enumerate(evaluation_examples(cohort,factory)):
            if i>=limit:break
            target=field[None].to(device)
            source=source_image(target,rgb,device)
            for count in (1,3,0):
                if count:
                    cameras=(pipeline.ISO,) if count==1 else (pipeline.ISO,(0,0),(90,0))
                    images=torch.stack([source,*[pipeline.render_field(target,*c,side=64) for c in cameras[1:]]],1)
                    common=parent.encode_images(images,cameras)
                    auxiliary=depth.encode(images,cameras)
                else:
                    common=parent.encode(target)
                    auxiliary=depth.encode_voxels(target,parent)
                # Map the auxiliary spatial basis back to the accepted voxel
                # decoder's basis before combining them in the shared latent.
                global_code=auxiliary[:,:GLOBAL_SIZE]
                world=depth.expand(auxiliary[:,GLOBAL_SIZE:].reshape(len(target),*depth.spatial_shape))
                repacked=parent.pack(global_code,world)
                scores={str(w):geometry(parent.reconstruct(common.lerp(repacked,w),True),target)["iou"] for w in weights}
                rows.append(dict(name=name,sources=count,scores=scores))
            print("latent mix",cohort,i,flush=True)
        results[cohort]=rows
    selected={str(count):max(map(str,weights),key=lambda w:mean(row["scores"][w] for row in results["seen"] if row["sources"]==count)) for count in (1,3,0)}
    summary={cohort:{str(count):dict(baseline=mean(row["scores"]["0.0"] for row in rows if row["sources"]==count),
             auxiliary=mean(row["scores"]["1.0"] for row in rows if row["sources"]==count),
             calibrated=mean(row["scores"][selected[str(count)]] for row in rows if row["sources"]==count)) for count in (1,3,0)} for cohort,rows in results.items()}
    write_json(ROOT/"depth-latent-mix.json",dict(selected=selected,summary=summary,rows=results,limit=limit))
    print(summary,flush=True)


@torch.inference_mode()
def calibrate_mask_prior(device="cpu",limit=8):
    """Test conservative silhouette carving before adding another learned adapter."""
    parent=load_compact(PARENT,device)
    mask=load_aux(parent,"mask",device)
    settings=[(0.,0.)]+[(strength,threshold) for strength in (.5,1.,2.,4.)
                        for threshold in (.1,.25,.5)]
    results={}
    for cohort,factory in (("seen",seen_examples),("held_out",held_out_examples),("fresh",fresh_examples)):
        examples=list(evaluation_examples(cohort,factory))
        indices=np.linspace(0,len(examples)-1,min(limit,len(examples)),dtype=int)
        rows=[]
        for i,index in enumerate(indices):
            group,name,field,rgb=examples[index]
            target=field[None].to(device)
            source=source_image(target,rgb,device)
            for count in (1,3,0):
                if count:
                    cameras=(pipeline.ISO,) if count==1 else (pipeline.ISO,(0,0),(90,0))
                    images=torch.stack([source,*[pipeline.render_field(target,*c,side=64) for c in cameras[1:]]],1)
                    code=parent.encode_images(images,cameras)
                    novel=tuple(dict.fromkeys((*cameras,*parent.candidate_cameras(cameras[0]))))
                    independent=mask.encode(images,cameras)
                else:
                    code=parent.encode(target)
                    novel=parent.candidate_cameras()
                    independent=mask.from_parent_latent(code,parent)
                baseline=parent.reconstruct(code,True,cameras[0] if count else pipeline.ISO)
                direct=parent.novel_views(code,novel)[...,3:]
                auxiliary=mask.render(independent,novel)
                shared=mask.render(mask.from_parent_latent(code,parent),novel)
                reference=target[...,3]>=.5
                logits=torch.logit(baseline[...,3].clamp(1e-5,1-1e-5))
                scores={}
                for label,maps in (("stage19-direct",direct),("independent-mask",auxiliary),("shared-mask",shared)):
                    projected=project_maps(maps,novel,"mask")
                    minimum=F.interpolate(projected[:,1:2],size=64,mode="trilinear",align_corners=True)[:,0]
                    values={}
                    for strength,threshold in settings:
                        predicted=(logits-strength*torch.relu(threshold-minimum))>=0
                        values[f"{strength:g}/{threshold:g}"]=float((predicted&reference).sum()/(predicted|reference).sum().clamp_min(1))
                    scores[label]=values
                rows.append(dict(name=name,sources=count,scores=scores))
            print("silhouette prior",cohort,i,flush=True)
        results[cohort]=rows
    selected={}
    for count in (1,3,0):
        selected[str(count)]={}
        for label in ("stage19-direct","independent-mask","shared-mask"):
            rows=[row for row in results["seen"] if row["sources"]==count]
            selected[str(count)][label]=max(rows[0]["scores"][label],key=lambda key:mean(row["scores"][label][key] for row in rows))
    summary={cohort:{str(count):{label:dict(baseline=mean(row["scores"][label]["0/0"] for row in rows if row["sources"]==count),
                        calibrated=mean(row["scores"][label][selected[str(count)][label]] for row in rows if row["sources"]==count))
                        for label in ("stage19-direct","independent-mask","shared-mask")} for count in (1,3,0)} for cohort,rows in results.items()}
    write_json(ROOT/"silhouette-prior-calibration.json",dict(settings=selected,summary=summary,rows=results,limit=limit))
    print(summary,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("aux", "fusion", "evaluate", "calibrate", "latent-mix", "export-shared", "mask-prior"))
    parser.add_argument("kind", choices=("depth", "mask", "depth-mask"))
    parser.add_argument("--deadline", type=float, default=time.time() + 3600)
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--lowres-mask",action="store_true",help="Reproduce the initial mask decoder without the native spatial projection")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if args.action == "aux":
        train_aux(args.kind,args.deadline,args.batch or 6,args.steps,resume=args.resume,native_mask=not args.lowres_mask)
    elif args.action == "fusion":
        train_fusion(args.kind, args.deadline, args.steps, args.batch or 3)
    elif args.action=="evaluate":
        evaluate(args.kind, args.limit)
    elif args.action=="calibrate":
        calibrate_prior(args.device,args.limit or 8)
    elif args.action=="latent-mix":
        calibrate_latent_mix(args.device,args.limit or 4)
    elif args.action=="export-shared":
        export_shared_geometry(args.kind,args.device)
    else:
        calibrate_mask_prior(args.device,args.limit or 8)


if __name__ == "__main__":
    main()
