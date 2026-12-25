"""Encode posed images or voxels once and reuse the shared latent for views and voxels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

from compact_latent import EXPERIMENT, load_compact
from novel_view import BASELINE, pipeline, write_json
from novel_view_quantize import encode_latent, decode_latent


def source_tensor(path, device, side=64):
    with Image.open(path) as original:
        photo = ImageOps.exif_transpose(original).convert('RGBA')
    fitted = ImageOps.contain(photo, (side,side), Image.Resampling.LANCZOS)
    canvas = Image.new('RGB',(side,side),(17,19,26))
    canvas.paste(fitted,((side-fitted.width)//2,(side-fitted.height)//2),fitted)
    return torch.from_numpy(np.asarray(canvas)[::-1].copy()).to(device).float()/255


def image_file(image, path):
    Image.fromarray(pipeline.quantize(image.flip(0)).cpu().numpy()).save(path,lossless=True)


def read_shared(archive, size, device):
    bits=int(archive['bits'].item()) if 'bits' in archive else 16
    values=archive['latent']
    if bits==16:
        if values.shape!=(size,) or not np.isfinite(values).all():
            raise ValueError('Unexpected stored FP16 latent layout')
        return torch.from_numpy(values).to(device).float()[None],bits,dict(latent=values)
    if bits!=8 or values.shape!=(size//64,8,8) or values.dtype!=np.int8:
        raise ValueError('Unexpected stored INT8 latent layout')
    scales=archive['scale']
    if scales.shape!=(size//64,1,1) or not np.isfinite(scales).all() or (scales<=0).any():
        raise ValueError('Invalid shared-latent quantization scales')
    decoded=decode_latent(torch.from_numpy(values).to(device),torch.from_numpy(scales).to(device),8)
    return decoded.reshape(1,size),bits,dict(latent=values,bits=bits,scale=scales)


def encode_shared(latent,bits):
    if bits==16:
        values=latent.half()
        return values.float(),dict(latent=values[0].cpu().numpy())
    values,scale=encode_latent(latent.reshape(len(latent),-1,8,8),8)
    decoded=decode_latent(values,scale,8).reshape_as(latent)
    return decoded,dict(latent=values[0].cpu().numpy(),bits=8,scale=scale[0].cpu().numpy())


@torch.inference_mode()
def main(args):
    # A nondeterministic CUDA transposed convolution can round to a
    # different FP16 voxel on replay even with an identical saved code.
    with torch.backends.cudnn.flags(enabled=torch.backends.cudnn.enabled, benchmark=False,
                                    deterministic=True, allow_tf32=torch.backends.cudnn.allow_tf32):
        infer(args)


def infer(args):
    checkpoint=args.checkpoint
    with checkpoint.open('rb') as stream:
        digest=hashlib.file_digest(stream,'sha256').hexdigest()
    model=load_compact(checkpoint,args.device)
    payload=None
    stored_bits=16
    if args.image:
        cameras=args.camera or [pipeline.ISO]
        if len(cameras)!=len(args.image):
            raise ValueError('Specify one --camera YAW PITCH per input image')
        if any(abs(camera[1])>90 for camera in cameras):
            raise ValueError('Pitch must be between -90 and 90 degrees')
        sources=torch.stack([source_tensor(path,args.device) for path in args.image])[None]
        latent=model.encode_images(sources,cameras)
        anchor=cameras[0]
    elif args.voxel:
        rgba=np.load(args.voxel,allow_pickle=False)['rgba']
        if rgba.shape!=(64,64,64,4) or not np.isfinite(rgba).all():
            raise ValueError('Voxel input must contain one finite 64×64×64 RGBA field')
        latent=model.encode(torch.from_numpy(rgba).to(args.device).float()[None])
        anchor=pipeline.ISO
    else:
        with np.load(args.latent,allow_pickle=False) as archive:
            if archive['checkpoint_sha256'].item()!=digest:
                raise ValueError('Stored latent belongs to another checkpoint')
            anchor=tuple(archive['source_camera'].tolist())
            latent,stored_bits,payload=read_shared(archive,model.latent_size,args.device)

    args.output.mkdir(parents=True,exist_ok=True)
    # Infer from the exact representation that can be recovered from disk.
    latent_bits=getattr(args,'latent_bits',None) or stored_bits
    if payload is None or latent_bits!=stored_bits or latent_bits==16:
        latent,payload=encode_shared(latent,latent_bits)
    np.savez_compressed(args.output/'latent.npz',**payload,
                        source_camera=anchor,checkpoint_sha256=digest)
    decoder_cameras=model.candidate_cameras(anchor)
    count=len(decoder_cameras)
    cameras=args.target_camera or decoder_cameras
    use_views=model.with_views and not args.latent_only_decoder
    cached=None
    cache_bits=None
    if args.view_cache or args.save_view_cache:
        if not use_views:
            raise ValueError('View cache requires a decoder that uses generated views')
        persisted=latent[0].half() if latent_bits==16 else latent[0]
        latent_digest=hashlib.sha256(persisted.cpu().numpy().tobytes()).hexdigest()
        scale=None
        if args.view_cache:
            with np.load(args.view_cache,allow_pickle=False) as archive:
                codes=archive['view_codes']
                cache_bits=int(archive['bits'].item()) if 'bits' in archive else 16
                if archive['checkpoint_sha256'].item()!=digest or archive['latent_sha256'].item()!=latent_digest or not np.array_equal(archive['cameras'],decoder_cameras):
                    raise ValueError('View cache belongs to another checkpoint, shared latent or camera set')
                if cache_bits in (4,8): scale=archive['scale']
            expected_shape=(count,16,32) if cache_bits==4 else (count,16,8,8)
            if cache_bits not in (4,8,16) or codes.shape!=expected_shape or not np.isfinite(codes).all():
                raise ValueError('Invalid novel-view cache layout')
            stored=torch.from_numpy(codes).to(args.device)[None]
            if cache_bits in (4,8):
                if scale.shape!=(count,16,1,1) or not np.isfinite(scale).all() or (scale<=0).any():
                    raise ValueError('Invalid view-cache quantization scales')
                scale=torch.from_numpy(scale).to(args.device)[None]
                cached=decode_latent(stored,scale,cache_bits)
            else:
                cached=stored.float()
        else:
            cache_bits=args.view_cache_bits
            view_codes=model.novel_view_codes(latent,decoder_cameras)
            if cache_bits==16:
                stored=view_codes.half()
                cached=stored.float()
            else:
                stored,scale=encode_latent(view_codes,cache_bits)
                cached=decode_latent(stored,scale,cache_bits)
        if args.save_view_cache:
            payload=dict(view_codes=stored[0].cpu().numpy(),bits=cache_bits,cameras=decoder_cameras,
                         checkpoint_sha256=digest,latent_sha256=latent_digest)
            if scale is not None: payload['scale']=scale[0].cpu().numpy()
            np.savez_compressed(args.output/'view-latents.npz',**payload)
    if not args.omit_view_images:
        views=(model.render_view_codes(cached) if cached is not None and np.array_equal(cameras,decoder_cameras) else model.novel_views(latent,cameras))[0]
        for index,image in enumerate(views):
            image_file(image,args.output/f'view-{index:02}.webp')
    field=(model.decode_cached_views(latent,cached,decoder_cameras,args.view_mode) if cached is not None else model.reconstruct(latent,use_views,anchor,view_mode=args.view_mode))[0]
    np.savez_compressed(args.output/'field.npz',rgba=field.half().cpu().numpy())
    write_json(args.output/'result.json',dict(checkpoint_sha256=digest,source_camera=anchor,
               target_cameras=cameras,shared_latent_values=model.latent_size,decoder_generated_views=count if use_views else 0,
               latent_bits=latent_bits,decoder_view_mode=args.view_mode,view_cache_used=cached is not None,view_cache_bits=cache_bits,view_images_saved=not args.omit_view_images))
    print(f'Saved shared latent, {0 if args.omit_view_images else len(cameras)} output views and voxel field to {args.output}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--image',type=Path,action='append')
    source.add_argument('--voxel',type=Path)
    source.add_argument('--latent',type=Path)
    parser.add_argument('--camera',nargs=2,type=float,action='append',metavar=('YAW','PITCH'))
    parser.add_argument('--target-camera',nargs=2,type=float,action='append',metavar=('YAW','PITCH'))
    accepted=json.loads((BASELINE/'provenance.json').read_text()).get('compact_model',{})
    default=BASELINE/accepted['checkpoint'] if accepted.get('quality_accepted') else EXPERIMENT/'compact-inference.pt'
    parser.add_argument('--checkpoint',type=Path,default=default)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--latent-only-decoder',action='store_true',help='Ablate generated decoder inputs')
    parser.add_argument('--latent-bits',type=int,choices=(8,16),help='Shared-latent archive precision (default FP16 or existing format)')
    parser.add_argument('--view-mode',choices=('both','images','latents'),default='both')
    parser.add_argument('--view-cache',type=Path,help='Reuse a saved view cache for this shared latent')
    parser.add_argument('--save-view-cache',action='store_true',help='Store the 16×8×8 view latents')
    parser.add_argument('--view-cache-bits',type=int,choices=(4,8,16),default=16,help='Precision of newly generated view caches')
    parser.add_argument('--omit-view-images',action='store_true',help='Save only the latent/cache and voxel output')
    args=parser.parse_args();torch.set_num_threads(2);main(args)
