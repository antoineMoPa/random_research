"""Jointly optimize the tiny generator and spatial fusion for views and voxels."""
import argparse
import json
import shutil
import time

import numpy as np
import torch

from novel_view import CACHE, OUT, SEED, arrays, load_parent, pipeline, TargetRows, view_loss, VIEWS, write_json
from novel_view_fusion import generate, load_generator, CAMERA_GROUPS
from novel_view_spatial import SpatialFusion, loss
from rolling_orbit import CAMERAS as ORBIT_CAMERAS


def fit(mode,steps,rate,view_rate,view_weight,batch_size=4,camera_count=6,orbit_weight=.15):
    source,views,_,ready=arrays(include_codes=False)
    ids=np.flatnonzero(ready)
    rows=TargetRows()
    parent,record=load_parent()
    assert rows.digest==record['dataset_sha256']
    generator=load_generator().train().requires_grad_(True)
    if camera_count != 6 and mode != 'latent-attention':
        raise ValueError('Only shared spatial attention supports changing camera counts')
    fusion_cameras = CAMERA_GROUPS[camera_count]
    adapter=SpatialFusion(mode, fusion_cameras).cuda()
    adapter_file=OUT/f'spatial-{mode}.pt'
    saved=torch.load(adapter_file,weights_only=True,map_location='cpu')
    original_digest=pipeline.training.digest(OUT/'generator.pt')
    assert saved['generator']==original_digest
    adapter.load_state_dict(saved['state'])
    optimizer=torch.optim.AdamW([dict(params=adapter.parameters(),lr=rate),dict(params=generator.parameters(),lr=view_rate)],fused=True)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=0.)
    rng=np.random.default_rng(SEED+91)
    noise_rng=torch.Generator(device='cuda').manual_seed(SEED+92)
    started=time.time(); history=[]
    # The parent checkpoint and accepted viewer remain available throughout.
    for step in range(1,steps+1):
        batch=rng.choice(ids,batch_size)
        pixels=torch.from_numpy(source[batch]).cuda()
        target=torch.stack([rows.row(int(i)) for i in batch])
        bg=target.new_tensor(pipeline.BACKGROUND)
        matte=(pixels==pipeline.quantize(bg)).all(-1,keepdim=True)
        clean=torch.where(matte,bg,pixels.float()/255)
        altered=pipeline.noisy_background(clean,bg,pipeline.quantize(bg),.5,.1,noise_rng,diverse=True)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            baseline=parent.image_field(altered)
        if step % 4 == 0:
            camera = tuple(pipeline.ISO)
            reference = torch.cat((clean, (~matte).float()), -1)
        else:
            index = int(rng.integers(len(VIEWS)))
            camera = VIEWS[index]
            reference = torch.from_numpy(views[batch,index]).cuda().float()/255
        cameras = fusion_cameras if camera in fusion_cameras else fusion_cameras + (camera,)
        selected_index = cameras.index(camera)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            all_latents=generate(generator,altered,cameras)
            latents=all_latents[:,:len(fusion_cameras)]
            selected=generator.render(all_latents[:,selected_index])
            if mode=='rgb':
                images=generator.render(latents.flatten(0,1)).unflatten(0,(len(batch),len(fusion_cameras)))
                # Straight-through quantization matches cached RGB inference while preserving gradients.
                candidates=images+(pipeline.quantize(images).float()/255-images).detach()
            else:
                candidates=latents
            prediction=adapter(baseline,candidates)
        voxel=loss(prediction,target,orbit=True,orbit_weight=orbit_weight,orbit_cameras=ORBIT_CAMERAS)
        image=view_loss(selected,reference,detail=.2,overlap=.3)
        objective=voxel+view_weight*image
        objective.backward(); optimizer.step(); schedule.step()
        if step%100==0 or step==steps:
            history.append(dict(step=step,loss=float(objective),voxel=float(voxel),view=float(image),seconds=time.time()-started))
            print(mode,history[-1],flush=True)
        if step%1000==0 or step==steps:
            # Intermediate pairs are kept outside the active experiment paths.
            # Only a complete generator/adapter pair becomes the active trial.
            torch.save(dict(generator=generator.state_dict(),adapter=adapter.state_dict(),step=step,history=history),CACHE/'joint-intermediate.pt')
    backups=CACHE/'generators';backups.mkdir(exist_ok=True)
    shutil.copy2(OUT/'generator.pt',backups/f'joint-{mode}-parent.pt')
    shutil.copy2(adapter_file,backups/f'joint-{mode}-adapter-parent.pt')
    previous=torch.load(OUT/'generator.pt',weights_only=True,map_location='cpu')
    previous.update(state=generator.state_dict(),joint=True,joint_steps=steps,joint_mode=mode,joint_history=history,parent_generator=original_digest,joint_identity_every=4,joint_view_cameras=VIEWS,joint_batch_size=batch_size,joint_orbit_weight=orbit_weight)
    generator_pending=OUT/'generator.pending';adapter_pending=OUT/f'spatial-{mode}.pending'
    torch.save(previous,generator_pending)
    digest=pipeline.training.digest(generator_pending)
    torch.save(dict(state=adapter.state_dict(),mode=mode,steps=steps,generator=digest,parent=record['checkpoint_sha256'],history=history,joint=True,cameras=fusion_cameras),adapter_pending)
    generator_pending.replace(OUT/'generator.pt');adapter_pending.replace(adapter_file)
    info=json.loads((OUT/'generator-training.json').read_text());info.update(joint_steps=steps,joint_mode=mode,joint_history=history,joint_identity_every=4,joint_view_cameras=VIEWS,joint_batch_size=batch_size,fusion_cameras=fusion_cameras,joint_orbit_weight=orbit_weight,checkpoint_bytes=(OUT/'generator.pt').stat().st_size)
    write_json(OUT/'generator-training.json',info)
    (CACHE/'joint-intermediate.pt').unlink(missing_ok=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('rgb','latent','latent-attention'));p.add_argument('--steps',type=int,default=4000);p.add_argument('--rate',type=float,default=.0002);p.add_argument('--view-rate',type=float,default=.00003);p.add_argument('--view-weight',type=float,default=.5)
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--camera-count',type=int,choices=tuple(CAMERA_GROUPS),default=6)
    p.add_argument('--orbit-weight',type=float,default=.15)
    a=p.parse_args();torch.set_num_threads(2);torch.manual_seed(SEED);torch.set_float32_matmul_precision('high');fit(a.mode,a.steps,a.rate,a.view_rate,a.view_weight,a.batch_size,a.camera_count,a.orbit_weight)
