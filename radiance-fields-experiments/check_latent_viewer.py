"""Exercise the real browser worker under Node with local files, then compare to PyTorch."""
import argparse
import importlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch

experiment = importlib.import_module('000101')
VIEWER = experiment.HERE / 'model-viewer'
WORKER = """
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
const dir = process.argv[1] + '/';
const manifest = JSON.parse(fs.readFileSync(process.argv[2]));
globalThis.fetch = async url => new Response(fs.readFileSync(fileURLToPath(url)));
globalThis.self = { postMessage(data) {
  if (data.error) throw Error(data.error);
  if (!data.status) {
    for (const key of ['code', 'field', 'image']) fs.writeFileSync(dir + name + '-' + key, data[key]);
  }
}};
await import('./worker.js');
const routes = manifest.config.image_only ? ['image', 'roundtrip'] : ['image', 'text', 'roundtrip'];
for (var name of routes) {
  const bytes = fs.readFileSync(dir + (name === 'text' ? 'embedding' : 'source'));
  const x = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
  const input = name === 'text' ? {embedding:x} : {image:x, reencode:name === 'roundtrip'};
  await self.onmessage({data: {manifest, ...input}});
}
"""


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', type=int, choices=(*range(101, 118), 122, 125), default=101)
    number = parser.parse_args().experiment
    manifest_file = VIEWER / f'published/latent-{number}.json'
    parent = experiment.read(experiment.PARENT / 'provenance.json')
    manifest = json.loads(manifest_file.read_text())
    options = manifest['config']
    if options.get('image_only'):
        recipe = '000125' if options['image_field'] == 'latent125' else '000122'
        model = importlib.import_module(recipe).build_model(options['latent_dim'])
        routes = ('image', 'roundtrip')
    else:
        widths = options.get('latent_widths', experiment.DEFAULT_WIDTHS)
        config = experiment.Config.from_dict(dict(parent['config'], width=options['width']))
        model = experiment.LatentFields(config, widths, options.get('rgba_width', 24))
        routes = ('image', 'text', 'roundtrip')
    path = experiment.DATA / str(number) / 'runs/latent/training.pt'
    assert experiment.digest(path) == manifest['checkpoint_sha256']
    state = torch.load(path, mmap=True, weights_only=True, map_location='cpu')['state']
    model.load_state_dict(state)
    del state
    model.eval()
    corpus, text = experiment.corpus99()
    image = corpus.target('image', 0)[None]
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        image.numpy().tofile(folder / 'source')
        text[0].numpy().tofile(folder / 'embedding')
        subprocess.run(['node', '--input-type=module', '-e', WORKER, directory, manifest_file], check=True, cwd=VIEWER)
        for route in routes:
            source = model.stages['text_to_image'](text[:1]) if route == 'text' else image
            code = model.encode(field) if route == 'roundtrip' else model.image_code(source)
            field = model.decode(code)
            for label, expected in [('code', code), ('field', field), ('image', source)]:
                actual = np.fromfile(folder / f'{route}-{label}', dtype=np.float32)
                diff = np.abs(expected.numpy().ravel() - actual)
                print(route, label, 'MAE', diff.mean(), 'max', diff.max())
                assert diff.mean() < .005 and diff.max() < .05


if __name__ == '__main__':
    main()
