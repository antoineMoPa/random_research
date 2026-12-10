"""Small direct image-to-radiance-field baseline with fixed held-out objects."""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'radiance-fields-experiments/data'))
from radiance_cycle.core import BACKGROUND, ISO, field_loss, render_field
from radiance_cycle.mesh import load_object, render_mesh
from radiance_cycle.pose_evaluation import UNSEEN, NOVEL, tomato

class ImageToField(nn.Module):
    def __init__(self, adapter=0):
        super().__init__()
        self.patch = nn.Conv2d(3, 32, 4, stride=4)
        self.position = nn.Parameter(torch.randn(1, 256, 32) * .02)
        layer = nn.TransformerEncoderLayer(32, 4, 64, batch_first=True, dropout=0, norm_first=True)
        self.attention = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.adapter = nn.Sequential(nn.Linear(32, adapter), nn.GELU(), nn.Linear(adapter, 32)) if adapter else None
        self.expand = nn.Linear(32, 16 * 4 * 4 * 4)
        self.decode = nn.Sequential(nn.ConvTranspose3d(16, 16, 4, 2, 1), nn.GELU(),
                                    nn.ConvTranspose3d(16, 8, 4, 2, 1), nn.GELU(),
                                    nn.Conv3d(8, 4, 3, padding=1))
    def forward(self, image):
        tokens = self.patch(image.permute(0, 3, 1, 2)).flatten(2).transpose(1, 2) + self.position
        tokens = self.attention(tokens)
        if self.adapter is not None:
            tokens = tokens + self.adapter(tokens)
        value = self.expand(tokens.mean(1)).reshape(-1, 16, 4, 4, 4)
        return self.decode(value).sigmoid().permute(0, 2, 3, 4, 1)

def load_training(count):
    source = ROOT / 'radiance-fields-experiments/data/94/runs/width164/dataset.pt'
    if not source.exists():
        raise FileNotFoundError(f'Local source dataset missing: {source}')
    data = torch.load(source, map_location='cpu', mmap=True, weights_only=False)
    ids, names, seen = [], [], set()
    for i, spec in enumerate(data['specs']):
        name = spec.get('source_object', spec['name']).lower().replace(' ', '-')
        if name in seen or name in UNSEEN or 'tomato' in name:
            continue
        ids.append(i); names.append(name); seen.add(name)
        if len(ids) == count: break
    if len(ids) != count: raise ValueError('Not enough unique training objects')
    images = torch.stack([data['image'][i].clone() for i in ids])
    fields = torch.stack([F.interpolate(data['field'][i].permute(3,0,1,2)[None], size=16, mode='trilinear', align_corners=True)[0].permute(1,2,3,0) for i in ids])
    return images, fields, names

def validation():
    folder = ROOT / 'pages/3d_games_and_rendering_research/neural-lod/jobines'
    for name in (*UNSEEN, 'synthetic-tomato'):
        obj = tomato() if name == 'synthetic-tomato' else load_object(dict(name=name, path=folder / f'{name}.glb', upright=None))
        source = render_mesh(obj, *ISO, 64)
        targets = np.stack([render_mesh(obj, *camera, 32) for camera in NOVEL])
        yield name, source, targets

def composite(rgba):
    return rgba[..., :3] * rgba[..., 3:] + np.asarray(BACKGROUND) * (1-rgba[..., 3:])

def augment(image, field):
    gain = .75 + torch.rand(image.shape[0], 1, 1, 3, device=image.device) * .5
    mask = (image - image.new_tensor(BACKGROUND)).abs().amax(-1, keepdim=True) > .02
    bg = torch.rand(image.shape[0], 1, 1, 3, device=image.device)
    image = torch.where(mask, (image * gain).clamp(0, 1), bg)
    field = torch.cat(((field[..., :3] * gain[:, None]).clamp(0, 1), field[..., 3:]), -1)
    return image, field

def evaluate(model, device, directory):
    from PIL import Image, ImageDraw
    rows, panels = [], []
    model.eval()
    with torch.no_grad():
        for name, source, targets in validation():
            x = torch.tensor(composite(source), dtype=torch.float32, device=device)[None]
            pred = model(x)
            tiles = [np.uint8(np.clip(composite(source),0,1)*255)]
            intersections, unions, squared, pixels = 0, 0, 0., 0
            for camera, target in zip(NOVEL, targets):
                rgb, alpha = render_field(pred, *camera, side=32, steps=32, return_alpha=True)
                rgb, alpha = rgb[0].cpu().numpy(), alpha[0].cpu().numpy()
                truth = target[...,3] >= .5; predicted = alpha >= .5
                intersections += np.logical_and(truth,predicted).sum(); unions += np.logical_or(truth,predicted).sum()
                squared += (((rgb-target[...,:3])**2)*truth[...,None]).sum(); pixels += truth.sum()*3
                tiles.extend([np.uint8(np.clip(composite(target),0,1)*255), np.uint8(np.clip(rgb,0,1)*255)])
            rows.append(dict(name=name, silhouette_iou=float(intersections/max(unions,1)), foreground_rgb_rmse=float(math.sqrt(squared/max(pixels,1)))))
            panels.append((name, tiles))
    canvas = Image.new('RGB',(7*128, len(panels)*150),'white'); draw=ImageDraw.Draw(canvas)
    for row,(name,tiles) in enumerate(panels):
        draw.text((2,row*150), name, fill='black')
        for col,tile in enumerate(tiles): canvas.paste(Image.fromarray(tile).resize((128,128)),(col*128,row*150+20))
    canvas.save(directory/'unseen-comparison.png')
    return dict(silhouette_iou=float(np.mean([x['silhouette_iou'] for x in rows])), foreground_rgb_rmse=float(np.mean([x['foreground_rgb_rmse'] for x in rows])), objects=rows)

def write_report(directory, metrics):
    rows = ''.join(f"<tr><td>{row['name']}</td><td>{row['silhouette_iou']:.3f}</td><td>{row['foreground_rgb_rmse']:.3f}</td></tr>" for row in metrics['objects'])
    html = ("<h1>Unseen object reconstruction</h1><p>Source, then reference and prediction at three unseen camera views. "
            "Silhouette IoU is higher-is-better; foreground RGB RMSE is lower-is-better.</p>"
            f"<p>Mean IoU: {metrics['silhouette_iou']:.3f}; mean RGB RMSE: {metrics['foreground_rgb_rmse']:.3f}</p>"
            "<img src=\"unseen-comparison.png\" style=\"max-width:100%\">"
            "<table><thead><tr><th>Unseen object</th><th>Silhouette IoU</th><th>Foreground RGB RMSE</th></tr></thead><tbody>"
            + rows + "</tbody></table>")
    (directory / 'standard_report_format.html').write_text(html)

def write_notebook(directory, recipe, metrics):
    number = int(directory.name)
    report_path = directory.relative_to(HERE).as_posix()
    gate = 'Baseline' if recipe['parent'] is None else ('Passed' if recipe['quality_accepted'] else 'Failed')
    table = [
        '| Object | Silhouette IoU ↑ | Foreground RGB RMSE ↓ |',
        '| --- | ---: | ---: |',
        f"| **Mean** | **{metrics['silhouette_iou']:.3f}** | **{metrics['foreground_rgb_rmse']:.3f}** |",
    ]
    for row in metrics['objects']:
        table.append(f"| {row['name']} | {row['silhouette_iou']:.3f} | {row['foreground_rgb_rmse']:.3f} |")

    sections = {
        'experiment': (
            f'# Experiment {number} · Image to radiance field\n\n'
            f"Trained on {len(recipe['training_objects'])} objects for {recipe['steps']:,} steps "
            f"with {recipe['parameter_count']:,} parameters. "
            f"Evaluated on {len(metrics['objects'])} held-out objects from three novel camera angles."
        ),
        'quality-gate': '## Unseen object quality\n\n' + f'**{gate}**\n\n' + '\n'.join(table),
        'reconstruction': (
            '## Unseen object reconstruction\n\n'
            'Each row shows the source image, then the mesh reference and predicted field render '
            'side by side for each novel view.\n\n'
            f'[Open the full report]({report_path}/standard_report_format.html) · '
            f'[Open the comparison image]({report_path}/unseen-comparison.png)\n\n'
            f'![Source, reference, and reconstruction comparison]({report_path}/unseen-comparison.png)'
        ),
    }
    notebook = {
        'cells': [
            {'cell_type': 'markdown', 'id': name, 'metadata': {}, 'source': content.splitlines(keepends=True)}
            for name, content in sections.items()
        ],
        'metadata': {},
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    (HERE / f'{number:06d}.ipynb').write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--count',type=int,default=12); p.add_argument('--steps',type=int,default=500); p.add_argument('--number',type=int,default=1); p.add_argument('--parent',type=Path); p.add_argument('--adapter',type=int,default=0); p.add_argument('--device',default='cuda'); args=p.parse_args()
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.set_num_threads(2)
    directory=HERE/'data'/f'{args.number:06d}'; directory.mkdir(parents=True,exist_ok=False)
    images,fields,names=load_training(args.count)
    device=torch.device(args.device); model=ImageToField(args.adapter).to(device)
    if args.parent:
        old=torch.load(args.parent,map_location='cpu',weights_only=False)
        missing,unexpected=model.load_state_dict(old['model'],strict=False)
        if unexpected or any(not k.startswith('adapter.') for k in missing): raise ValueError((missing,unexpected))
        if model.adapter is not None and missing:
            nn.init.zeros_(model.adapter[-1].weight); nn.init.zeros_(model.adapter[-1].bias)
    optim=torch.optim.AdamW(model.parameters(),lr=0.0005)
    images,fields=images.to(device),fields.to(device); model.train()
    for step in range(args.steps):
        ids=torch.randint(len(images),(2,),device=device); x,y=augment(images[ids],fields[ids]); pred=model(x)
        loss=field_loss(pred,y); optim.zero_grad(); loss.backward(); optim.step()
        if step%50==0: print(f'step {step} loss {loss.item():.5f}',flush=True)
    torch.save(dict(model=model.state_dict(),adapter=args.adapter,training_objects=names),directory/'checkpoint.pt')
    metrics=evaluate(model,device,directory)
    recipe=dict(training_objects=names, validation_objects=[*UNSEEN,'synthetic-tomato'],steps=args.steps,parameter_count=sum(p.numel() for p in model.parameters()),adapter=args.adapter,source_dataset='radiance-fields-experiments/data/94/runs/width164/dataset.pt', cameras=NOVEL, quality_accepted=args.parent is None, parent=str(args.parent) if args.parent else None)
    if args.parent:
        previous=json.loads((args.parent.parent/'scores.json').read_text())
        recipe['quality_accepted']=metrics['silhouette_iou']>previous['silhouette_iou'] and metrics['foreground_rgb_rmse']<=previous['foreground_rgb_rmse']*1.05
    (directory/'recipe.json').write_text(json.dumps(recipe,indent=2)); (directory/'scores.json').write_text(json.dumps(metrics,indent=2))
    write_report(directory, metrics)
    write_notebook(directory, recipe, metrics)
    print(json.dumps(dict(recipe=recipe,metrics=metrics),indent=2),flush=True)
if __name__=='__main__': main()
