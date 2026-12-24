"""Compare the actual published grouped latent worker against its mixed-precision PyTorch weights."""
import argparse
from importlib import import_module
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch

from check_latent_viewer import WORKER

HERE = Path(__file__).resolve().parent
VIEWER = HERE/'model-viewer'


@torch.inference_mode()
def main(number):
    torch.set_num_threads(2)
    manifest_path = VIEWER/'published'/f'latent-{number}.json'
    manifest = json.loads(manifest_path.read_text())
    folder = HERE/'data'/str(number)
    record = json.loads((folder/'provenance.json').read_text())
    local = VIEWER/'published'/'local-weights.json'
    if number == 'baseline' and local.is_file():
        local_manifest = json.loads(local.read_text())
        if local_manifest.get('checkpoint_sha256') == record['checkpoint_sha256']:
            manifest_path, manifest = local, local_manifest
    assert manifest['checkpoint_sha256']==record['checkpoint_sha256']
    if manifest.get('novel_view'):
        from check_novel_view_viewer import verify
        return verify(manifest['novel_view']['mode'], folder/'novel-view')
    binary = VIEWER/'published'/(manifest['checkpoint_sha256']+'.bin')
    assert binary.stat().st_size == manifest['weight_bytes']
    if isinstance(number, str):
        from daytime_image_teacher import build_model
        model = build_model(record['latent_dim'], variant=record['architecture']['variant'])
    else:
        model = import_module(f'{number:06}').build_model(record['latent_dim'])
    state = {}
    for name, item in manifest['tensors'].items():
        dtype = '<f2' if item['dtype']=='float16' else '<f4'
        values = np.memmap(binary,mode='r',dtype=dtype,offset=item['offset'],shape=tuple(item['shape']))
        state[name] = torch.from_numpy(np.array(values,dtype=np.float32))
    model.load_state_dict(state, assign=True)
    model.eval()
    image = torch.rand(1,64,64,3,generator=torch.Generator().manual_seed(154))
    # Include both a textured foreground and the exact standard matte.
    image[:, :12] = image.new_tensor([.068,.073,.101])
    code = model.image_code(image)
    field = model.decode_image(code, image)
    reencoded = model.encode(field)
    roundtrip = model.decode(reencoded)
    with TemporaryDirectory() as directory:
        scratch = Path(directory)
        image.numpy().tofile(scratch/'source')
        subprocess.run(['node','--input-type=module','-e',WORKER,directory,str(manifest_path)], cwd=VIEWER, check=True)
        results = {}
        for route, label, expected in (('image','code',code), ('image','field',field),
                                       ('roundtrip','code',reencoded), ('roundtrip','field',roundtrip)):
            actual = np.fromfile(scratch/f'{route}-{label}',dtype=np.float32)
            diff = np.abs(expected.numpy().ravel()-actual)
            results[f'{route}_{label}'] = dict(mae=float(diff.mean()), max=float(diff.max()))
            assert diff.mean()<.0001 and diff.max()<.005, (route,label,results)
    result = dict(experiment=number,checkpoint_sha256=manifest['checkpoint_sha256'],results=results,
                  source='Actual published mixed-precision weights, real JavaScript worker versus PyTorch')
    (folder/'viewer-verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('number',type=int)
    main(parser.parse_args().number)
