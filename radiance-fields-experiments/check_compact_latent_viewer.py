"""Export and verify the compact checkpoint using the existing browser worker."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import os
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from compact_latent import EXPERIMENT, GLOBAL_SIZE, load_compact
from novel_view import BASELINE, pipeline, write_json

VIEWER = Path(__file__).resolve().parent / 'model-viewer'


def export_binary(checkpoint, folder, stage):
    folder.mkdir(parents=True, exist_ok=True)
    with checkpoint.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    saved = torch.load(checkpoint, weights_only=True, mmap=True, map_location='cpu')
    manifest = dict(experiment='baseline', compact_stage=stage, checkpoint_sha256=digest, quality_accepted=False,
                    config=dict(image_field='compact-latent', image_side=64, field_side=64, image_only=True, latent_dim=GLOBAL_SIZE + saved.get("latent_channels", 16)*16**3,
                                with_views=saved['with_views'], view_count=saved.get('view_count',12), view_layout=saved.get('view_layout','rings'),
                                composite=saved['generator_config']['composite'],
                                spatial_detail=saved.get('spatial_detail',False), source_detail=saved.get('source_detail',False), view_latent_detail=saved.get('view_latent_detail',False)), tensors={})
    offset = 0
    with (folder / f'{digest}.bin').open('wb') as stream:
        for name, value in saved['state'].items():
            raw = value.detach().contiguous().numpy().astype('<f2').tobytes()
            stream.write(raw)
            manifest['tensors'][name] = dict(shape=list(value.shape), offset=offset, dtype='float16')
            offset += len(raw)
    manifest['weight_bytes'] = offset
    write_json(folder / 'manifest.json', manifest)
    return manifest


def source(path):
    with Image.open(path) as image:
        pixels = np.asarray(image.convert('RGB').resize((64,64), Image.Resampling.LANCZOS))[::-1].copy()
    return torch.from_numpy(pixels)[None].float()/255


WORKER = """
import fs from 'node:fs';
const dir = process.argv[1]+'/';
const manifest=JSON.parse(fs.readFileSync(dir+'manifest.json'));
globalThis.fetch=async()=>new Response(fs.readFileSync(dir+manifest.checkpoint_sha256+'.bin'));
globalThis.self={postMessage(data) {
  if(data.error) throw Error(data.error);
  if(!data.status) for (const key of ['code','field','views']) fs.writeFileSync(dir+route+'-'+key,data[key]);
}};
await import('./worker.js');
function raster(name) {
  const data=fs.readFileSync(dir+name);
  return new Float32Array(data.buffer,data.byteOffset,data.byteLength/4);
}
const poses=JSON.parse(fs.readFileSync(dir+'cameras.json'));
const elapsed={};
for(var route of ['image','roundtrip','multi']) {
  const image=raster('source-a');
  const sources=[image,raster('source-b'), ...poses.slice(2).map((_,index)=>raster('source-'+(index+2)))];
  const input=route==='multi'?{image,images:sources,cameras:poses}:{image,reencode:route==='roundtrip'};
  const started=performance.now();
  await self.onmessage({data:{manifest,...input}});
  elapsed[route]=performance.now()-started;
  console.log(route,'complete');
}
fs.writeFileSync(dir+'timings.json', JSON.stringify(elapsed));
"""


@torch.inference_mode()
def verify(stage,checkpoint=None):
    checkpoint = checkpoint or EXPERIMENT / f'stage-{stage}-inference.pt'
    tag=checkpoint.stem.removesuffix('-inference')
    model = load_compact(checkpoint, 'cpu')
    root = BASELINE / 'novel-view' / 'standard'
    image = source(root / 'input-0.webp')
    second = source(root / 'Target-0-1.webp')
    poses = [pipeline.ISO, pipeline.NOVEL[0]]
    with TemporaryDirectory(prefix='compact-worker-') as directory:
        folder = Path(directory)
        manifest = export_binary(checkpoint, folder, stage)
        image.numpy().tofile(folder/'source-a')
        second.numpy().tofile(folder/'source-b')
        single = model.image_code(image)
        single_field = model.reconstruct(single, True)
        roundtrip = model.encode(single_field)
        sources=[image,second]
        if model.source_detail:
            for camera in ((0,0),(90,0),(180,0),(270,0)):
                rgb=pipeline.render_field(single_field,*camera,side=64)
                rgb.numpy().tofile(folder/f'source-{len(sources)}')
                sources.append(rgb);poses.append(camera)
        write_json(folder/'cameras.json', poses)
        multiple = model.encode_images(torch.stack(sources,1), poses)
        def atlas(code):
            views=model.novel_views(code,model.candidate_cameras())[0,...,:3]
            padding = (-len(views)) % 6
            if padding:
                views = torch.cat((views, views.new_zeros((padding, 64, 64, 3))))
            return torch.cat([torch.cat(list(row),1) for row in views.split(6)],0)
        expected = {'image': (single, single_field, atlas(single)), 'roundtrip': (roundtrip,model.reconstruct(roundtrip,True), atlas(roundtrip)),
                    'multi': (multiple,model.reconstruct(multiple,True,poses[0]), atlas(multiple))}
        subprocess.run(['node','--input-type=module','-e',WORKER,directory],cwd=VIEWER,check=True,timeout=600)
        results = {}
        for route, values in expected.items():
            for label, value in zip(('code','field','views'),values):
                actual = np.fromfile(folder/f'{route}-{label}', dtype=np.float32)
                difference = np.abs(actual-value.numpy().ravel())
                results[f'{route}_{label}'] = dict(mae=float(difference.mean()),max=float(difference.max()))
        passed = all(value['mae']<.0001 and value['max']<.005 for value in results.values())
        timings=json.loads((folder/'timings.json').read_text())
        evidence = dict(stage=stage,checkpoint_sha256=manifest['checkpoint_sha256'],weight_bytes=manifest['weight_bytes'],source_count=len(poses),view_count=model.view_count,
                        results=results,node_worker_milliseconds=timings,passed=passed)
        write_json(EXPERIMENT/f'{tag}-viewer-verification.json',evidence)
        print(json.dumps(evidence,indent=2),flush=True)
        assert passed, results


def promote(stage):
    checkpoint = EXPERIMENT / f'stage-{stage}-inference.pt'
    gate = json.loads((EXPERIMENT / f'stage-{stage}-gate.json').read_text())
    verification = json.loads((EXPERIMENT / f'stage-{stage}-viewer-verification.json').read_text())
    prompt_scores = json.loads((EXPERIMENT / f'stage-{stage}-prompt-rmse.json').read_text())
    digest = pipeline.training.digest(checkpoint)
    if not (gate['passed'] and verification['passed'] and gate['checkpoint_sha256'] == verification['checkpoint_sha256'] == prompt_scores['checkpoint_sha256'] == digest):
        raise ValueError('Promotion requires matching passed quality and worker parity evidence')
    if set(prompt_scores['prompts']) != {'canonical','held_out_1','held_out_2','held_out_3'}:
        raise ValueError('Incomplete prompt evaluation')
    published = VIEWER / 'published'
    live_manifest=published/'local-weights.json'
    previous=json.loads(live_manifest.read_text()) if live_manifest.is_file() else {}
    baseline = BASELINE / 'compact'
    baseline.mkdir(exist_ok=True)
    provenance = json.loads((EXPERIMENT / f'stage-{stage}-standard' / 'provenance.json').read_text())
    provenance.update(quality_accepted=True, checkpoint='compact-inference.pt', checkpoint_sha256=digest,
                      quality_gate=gate, viewer_verification=verification,
                      report=f'../../experiment/compact-latent/stage-{stage}-standard/index.html')
    with TemporaryDirectory(prefix='.compact-export-',dir=published) as temporary:
        folder=Path(temporary)
        manifest=export_binary(checkpoint,folder,stage)
        manifest.update(quality_accepted=True, accepted_description=f'Compact shared latent with {manifest["config"]["view_count"]} generated views',
                        report_url=f'../data/experiment/compact-latent/stage-{stage}-standard/index.html')
        os.replace(folder / f'{digest}.bin', published / f'{digest}.bin')
        pending=baseline/'compact-inference.pending'
        copyfile(checkpoint,pending)
        pending.replace(baseline/'compact-inference.pt')
        write_json(baseline/'provenance.json',provenance)
        write_json(baseline/'viewer-manifest.json',manifest)
        record_path=BASELINE/'provenance.json'
        record=json.loads(record_path.read_text())
        record['compact_model']=dict(stage=stage, checkpoint_sha256=digest, quality_accepted=True,
                                     checkpoint='compact/compact-inference.pt', weight_bytes=manifest['weight_bytes'], latent_values=manifest['config']['latent_dim'])
        write_json(record_path,record)
        write_json(live_manifest,manifest)
        stage_path=EXPERIMENT/f'stage-{stage}-standard/provenance.json'
        stage_record=json.loads(stage_path.read_text())
        stage_record.update(quality_accepted=True,viewer_verification=verification,local_viewer_promoted=True)
        write_json(stage_path,stage_record)
        root_record=EXPERIMENT/'provenance.json'
        original_record=EXPERIMENT/'stage-3-provenance.json'
        if not original_record.exists(): copyfile(root_record,original_record)
        current=dict(stage_record,checkpoint=checkpoint.name,initial_checkpoint='compact-inference.pt',
                     report=f'stage-{stage}-standard/index.html',quality_gate=f'stage-{stage}-gate.json',
                     prompt_scores=f'stage-{stage}-prompt-rmse.json',shared_latent_values=manifest["config"]["latent_dim"],
                     compact_weight_bytes=checkpoint.stat().st_size,viewer_weight_bytes=manifest['weight_bytes'])
        write_json(root_record,current)
    previous_stage=previous.get('compact_stage')
    previous_digest=previous.get('checkpoint_sha256')
    if previous_stage and previous_digest and previous_digest!=digest:
        retained=EXPERIMENT/f'stage-{previous_stage}-inference.pt'
        old_binary=published/f'{previous_digest}.bin'
        referenced=any(previous_digest in path.read_text() for path in published.glob('*.json'))
        if old_binary.is_file() and retained.is_file() and not referenced and pipeline.training.digest(retained)==previous_digest:
            old_binary.unlink()
    print(f'Promoted stage {stage} locally ({manifest["weight_bytes"]/1e6:.2f} MB)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',type=int)
    parser.add_argument('--promote',action='store_true')
    parser.add_argument('--checkpoint',type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.promote: promote(args.stage)
    else: verify(args.stage,args.checkpoint)
