"""Export the first three stages of experiment 30's checkpoint as browser FP32 weights."""
import json
from pathlib import Path
import torch

here = Path(__file__).resolve().parent
checkpoint = here.parent / 'data/30/runs/width164/post-joined-stages/post_joint-03500/training.pt'
data = torch.load(checkpoint, map_location='cpu', weights_only=True)
stages = ('text_to_image', 'image_to_multiview', 'multiview_to_field')
manifest = {'config': data['config'], 'tensors': {}}
offset = 0
with (here / 'weights.bin').open('wb') as out:
    for name, tensor in data['state'].items():
        if not any(name.startswith('stages.' + stage + '.') for stage in stages):
            continue
        raw = tensor.detach().contiguous().numpy().astype('<f4').tobytes()
        manifest['tensors'][name] = {'offset': offset, 'shape': list(tensor.shape)}
        out.write(raw)
        offset += len(raw)
(here / 'weights.json').write_text(json.dumps(manifest, separators=(',', ':')) + '\n')
print(f'Exported {offset:,} bytes from {checkpoint}')
