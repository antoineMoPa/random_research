"""Encode geometry latents once and replay depth, masks, and voxel reconstruction."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from compact_geometry import ROOT, PARENT, GeometryFusion, load_aux, project_maps, shared_decoder_path
from compact_latent import load_compact
from compact_latent_infer import source_tensor, image_file
from novel_view import pipeline, write_json


def load_field(path, device):
    with np.load(path, allow_pickle=False) as archive:
        field = archive["rgba"]
    if field.shape != (64,64,64,4) or not np.isfinite(field).all():
        raise ValueError("Provide a finite 64³ RGBA voxel field")
    return torch.from_numpy(field).to(device).float()[None]


@torch.inference_mode()
def infer(args):
    parent=load_compact(PARENT,args.device)
    requested_shared=args.shared_code
    if args.latent:
        with np.load(args.latent,allow_pickle=False) as archive:
            requested_shared=requested_shared or json.loads(str(archive["metadata"].item())).get("shared_code",False)
    hashes={"parent":pipeline.training.digest(PARENT)}
    depth=None
    if args.kind!="mask-only":
        depth_checkpoint=args.depth_checkpoint or (shared_decoder_path("depth") if requested_shared else None) or ROOT/"depth.pt"
        if args.depth_checkpoint and not args.no_fusion:
            raise ValueError("An alternate depth checkpoint requires --no-fusion")
        depth_hash=pipeline.training.digest(depth_checkpoint)
        depth=load_aux(parent,"depth",args.device,depth_checkpoint)
        if pipeline.training.digest(depth_checkpoint)!=depth_hash:
            raise RuntimeError("Depth weights changed during inference initialization; retry")
        hashes["depth"]=depth_hash
    mask_checkpoint=(shared_decoder_path("mask") if requested_shared else None) or ROOT/"mask.pt"
    mask=load_aux(parent,"mask",args.device,mask_checkpoint) if args.kind in ("depth-mask","mask-only") else None
    if mask is not None:
        hashes["mask"]=pipeline.training.digest(mask_checkpoint)
    args.output.mkdir(parents=True,exist_ok=True)
    stored=None
    if args.latent:
        with np.load(args.latent,allow_pickle=False) as archive:
            stored=json.loads(str(archive["metadata"].item()))
            shared_code=stored.get("shared_code",False) or args.shared_code
            expected={"parent":hashes["parent"]} if shared_code else hashes
            if any(stored["checkpoints"].get(key)!=value for key,value in expected.items()):
                raise ValueError("The saved latent belongs to an incompatible checkpoint")
            cameras=tuple(tuple(camera) for camera in stored["source_cameras"])
            latents={}
            for kind in (("parent",) if shared_code else hashes):
                array=archive[kind]
                if array.shape!=(parent.latent_size,) or array.dtype!=np.float16 or not np.isfinite(array).all():
                    raise ValueError(f"Invalid {kind} latent layout")
                latents[kind]=torch.from_numpy(array).to(args.device).float()[None]
    else:
        shared_code=args.shared_code
        if args.image:
            cameras=tuple(args.camera or (pipeline.ISO,))
            if len(cameras)!=len(args.image) or any(abs(pitch)>90 for _,pitch in cameras):
                raise ValueError("Specify one valid --camera YAW PITCH for each image")
            images=torch.stack([source_tensor(path,args.device) for path in args.image])[None]
            latents={"parent":parent.encode_images(images,cameras)}
            if not shared_code:
                if depth is not None:
                    latents["depth"]=depth.encode(images,cameras)
                if mask is not None:
                    latents["mask"]=mask.encode(images,cameras)
        else:
            cameras=(pipeline.ISO,)
            field=load_field(args.voxel,args.device)
            latents={"parent":parent.encode(field)}
            if not shared_code:
                if depth is not None:
                    latents["depth"]=depth.from_parent_latent(latents["parent"],parent)
                if mask is not None:
                    latents["mask"]=mask.from_parent_latent(latents["parent"],parent)
        # Render the saved FP16 representation itself, so a replay uses exactly
        # the same values as the original inference.
        latents={kind:code.half().float() for kind,code in latents.items()}
    if shared_code:
        common=latents["parent"]
        latents={"parent":common}
        if depth is not None:
            latents["depth"]=depth.from_parent_latent(common,parent).half().float()
        if mask is not None:
            latents["mask"]=mask.from_parent_latent(common,parent).half().float()
    anchor=cameras[0]
    fusion_cameras=tuple(dict.fromkeys((*cameras,*parent.candidate_cameras(anchor))))
    requested=tuple(tuple(camera) for camera in args.target_camera) if args.target_camera else fusion_cameras
    if any(not np.isfinite(camera).all() or abs(camera[1])>90 for camera in requested):
        raise ValueError("Target pitch must be between -90 and 90 degrees")
    if depth is not None:
        dmaps=depth.render(latents["depth"],fusion_cameras)
        dfeatures=project_maps(dmaps,fusion_cameras,"depth")
    else:
        dfeatures=latents["parent"].new_zeros((1,8,32,32,32))
    if mask is None:
        mfeatures=dfeatures.new_zeros((1,3,32,32,32))
    else:
        mfeatures=project_maps(mask.render(latents["mask"],fusion_cameras),fusion_cameras,"mask")
    base=parent.reconstruct(latents["parent"],True,anchor)
    result=base
    fusion_hash=None
    geometry_only=args.opacity_only or args.kind in ("depth-mask","mask-only") or bool(stored and stored.get("opacity_only"))
    if not args.no_fusion:
        checkpoint=ROOT/f"fusion-{args.kind}.pt"
        model=GeometryFusion().to(args.device).eval()
        model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True)["state"])
        result=model(base,torch.cat((dfeatures,mfeatures),1),geometry_only=geometry_only)
        fusion_hash=pipeline.training.digest(checkpoint)
    metadata=dict(kind=args.kind,source_cameras=cameras,checkpoints=hashes,latent_values=parent.latent_size,shared_code=shared_code,
                  fusion_checkpoint=fusion_hash,opacity_only=geometry_only,fusion_cameras=fusion_cameras,target_cameras=requested)
    np.savez_compressed(args.output/"geometry-latents.npz",metadata=json.dumps(metadata),
                        **{kind:code[0].half().cpu().numpy() for kind,code in latents.items() if not shared_code or kind=="parent"})
    np.savez_compressed(args.output/"field.npz",rgba=result[0].half().cpu().numpy())
    if depth is not None:
        maps=depth.render(latents["depth"],requested)[0]
        np.savez_compressed(args.output/"depth-views.npz",depth=maps[...,0].half().cpu().numpy(),
                            confidence=maps[...,1].half().cpu().numpy(),cameras=requested)
    if mask is not None:
        masks=mask.render(latents["mask"],requested)[0]
        np.savez_compressed(args.output/"mask-views.npz",mask=masks[...,0].half().cpu().numpy(),cameras=requested)
    for index,camera in enumerate(requested):
        if depth is not None:
            image_file((maps[index,...,:1]*maps[index,...,1:]).expand(-1,-1,3),args.output/f"depth-{index:02}.webp")
        image_file(pipeline.render_field(result,*camera,side=64)[0],args.output/f"view-{index:02}.webp")
        if mask is not None:
            image_file(masks[index].expand(-1,-1,3),args.output/f"mask-{index:02}.webp")
    write_json(args.output/"result.json",metadata)
    print(f"Saved {1 if shared_code else len(latents)} reusable geometry latents and {len(requested)} posed outputs",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image",type=Path,action="append")
    source.add_argument("--voxel",type=Path)
    source.add_argument("--latent",type=Path)
    parser.add_argument("--camera",type=float,nargs=2,action="append")
    parser.add_argument("--target-camera",type=float,nargs=2,action="append")
    parser.add_argument("--kind",choices=("depth","depth-mask","mask-only"),default="depth")
    parser.add_argument("--no-fusion",action="store_true")
    parser.add_argument("--opacity-only",action="store_true",help="Preserve stage 19 voxel RGB values")
    parser.add_argument("--shared-code",action="store_true",help="Store only the stage 19 latent, repacking it into depth/mask codes")
    parser.add_argument("--depth-checkpoint",type=Path)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(2)
    with torch.backends.cudnn.flags(enabled=torch.backends.cudnn.enabled,benchmark=False,deterministic=True,allow_tf32=torch.backends.cudnn.allow_tf32):
        infer(args)


if __name__=="__main__":
    main()
