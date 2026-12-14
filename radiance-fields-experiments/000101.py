"""Classic radiance fields → 1024-value code → field, then RGB → frozen code."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / 'data'
PARENT = DATA / '100'
sys.path.insert(0, str(DATA))
from radiance_cycle.core import BACKGROUND, Config, DenseAttention, ISO, render_field

DEFAULT_WIDTHS = (128, 192, 256)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


class LatentFields(nn.Module):
    def __init__(self, config, widths=DEFAULT_WIDTHS):
        super().__init__()
        self.stages = nn.ModuleDict({'text_to_image': DenseAttention((384,), (64, 64, 3), config)})
        self.stages.requires_grad_(False)
        field, plane, image = widths
        self.field_encoder = nn.Sequential(nn.Linear(3 * 64 * 64 * 5, field), nn.ReLU(),
                                           nn.Linear(field, 1024), nn.LayerNorm(1024))
        self.planes = nn.Sequential(nn.Linear(1024, plane), nn.ReLU(), nn.Linear(plane, 3 * 64 * 64 * 8))
        self.rgba = nn.Sequential(nn.Linear(8, 24), nn.ReLU(), nn.Linear(24, 4))
        self.image_encoder = nn.Sequential(nn.Flatten(), nn.Linear(64 * 64 * 3, image), nn.ReLU(),
                                           nn.Linear(image, 1024), nn.LayerNorm(1024))
        with torch.no_grad():
            self.rgba[-1].bias[3] = -4

    @staticmethod
    def projections(field):
        # Directional color, density and signed first depth moment of the input field.
        xyz = torch.linspace(-1, 1, 64, device=field.device)
        rgb, alpha = field[..., :3], field[..., 3:]
        premultiplied = rgb * alpha
        maps = []
        for axis in (3, 2, 1):
            shape = [1] * 5
            shape[axis] = 64
            mass = alpha.sum(axis)
            color = premultiplied.sum(axis) / mass.clamp_min(1)
            depth = (alpha * xyz.view(shape)).sum(axis) / mass.clamp_min(1)
            maps.append(torch.cat((color, mass / 8, depth), -1))
        return torch.stack(maps, 1).flatten(1)

    def encode(self, field):
        return self.field_encoder(self.projections(field))

    def decode(self, code):
        xy, xz, yz = self.planes(code).view(-1, 3, 64, 64, 8).unbind(1)
        features = xy[:, :, :, None] + xz[:, :, None, :] + yz[:, None, :, :]
        return self.rgba(features).float().sigmoid()

    def image_code(self, image):
        return self.image_encoder(image - image.new_tensor(BACKGROUND))


def corpus99():
    from radiance_cycle.streamed_data import CycleRows, unique_objects
    base = torch.load(DATA / '95/runs/width164/dataset.pt', weights_only=True, mmap=True)
    index = torch.load(DATA / '99/runs/width164/dataset.pt', weights_only=True)
    assert base['specs'] == index['specs'][:len(base['specs'])]
    additions = index['specs'][len(base['specs']):]
    paths = [ROOT / 'data/radiance-field-streamed/rows' / (s['source_sha256'] + '.npz') for s in additions]
    corpus = CycleRows(base, additions, paths)
    assert len(corpus) == 4138 and len(unique_objects(corpus.specs)) == 4096
    return corpus, index['text']


def fit(model, corpus, text, device, run, steps, text_steps, image_steps):
    # Keep nonempty samples on the GPU, reconstructing the exact dense minibatch on demand.
    sparse = []
    projections, pictures = [], []
    for start in range(0, len(corpus), 16):
        batch = corpus.batch(range(start, min(start + 16, len(corpus))), ('field', 'image'))
        grid = batch['field'].to(device)
        projections.append(model.projections(grid).half())
        pictures.append(batch['image'].to(device))
        for row in grid.flatten(1, 3):
            index = torch.where(row.ne(0).any(-1))[0]
            sparse.append((index.int(), row[index]))
        if start % 512 == 0:
            print('Loaded', start, 'of', len(corpus))
    inputs, images = torch.cat(projections), torch.cat(pictures)
    del projections, pictures, grid
    print('GPU target cache GB', torch.cuda.memory_allocated()/1e9)
    torch.cuda.synchronize()
    started = perf_counter()
    history = []
    text = text.to(device)
    teacher = model.stages['text_to_image'].requires_grad_(True)
    opt = torch.optim.AdamW(teacher.parameters(), lr=.0003, fused=True)
    for step in range(1, text_steps+1):
        idx = torch.randint(len(images), (24,), device=device)
        target = images[idx]
        opt.zero_grad(set_to_none=True)
        output = teacher(text[idx])
        mask = (target-target.new_tensor(BACKGROUND)).abs().amax(-1, keepdim=True) > .02
        loss = ((output-target).square() * (1+4*mask)).mean()
        loss.backward()
        opt.step()
        if step % 500 == 0:
            print('Text to RGB', step, loss.item())
            history.append(dict(text_step=step, weighted_mse=loss.item()))
    teacher.requires_grad_(False)
    generated = torch.cat([teacher(t) for t in text.split(64)])
    torch.save(teacher.state_dict(), run / 'text.pt')
    opt = torch.optim.AdamW([*model.field_encoder.parameters(), *model.planes.parameters(),
                            *model.rgba.parameters()], lr=.001, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0001)
    # Keep the shuffled prefix when a step budget ends partway through a pass.
    passes = (steps * 6 + len(corpus) - 1) // len(corpus)
    order = torch.cat([torch.randperm(len(corpus)) for _ in range(passes)])[:steps * 6].view(-1, 6)
    assert len(order) == steps
    for step, ids in enumerate(order.tolist(), 1):
        idx = torch.tensor(ids, device=device)
        target = torch.zeros(6, 64**3, 4, device=device)
        for dest, source in zip(target, ids):
            indices, rgba = sparse[source]
            dest[indices] = rgba
        target = target.view(6, 64, 64, 64, 4)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            code = model.field_encoder(inputs[idx].float())
            field = model.decode(code)
        alpha = target[..., 3]
        color = ((field[..., :3] - target[..., :3]).abs().mean(-1) * alpha).sum() / alpha.sum()
        opacity = F.binary_cross_entropy(field[..., 3], alpha, weight=1 + 3 * alpha)
        dice = 1 - 2 * (field[..., 3] * alpha).sum() / (field[..., 3] + alpha).sum()
        loss = color + opacity + .2 * dice
        if step % 4 == 0:
            preview = render_field(field, *ISO, side=64)
            loss = loss + 2 * F.l1_loss(preview, images[idx])
        loss.backward()
        opt.step()
        schedule.step()
        if step % 100 == 0:
            row = dict(step=step, rgb_l1=color.item(), bce=opacity.item(), dice_error=dice.item())
            print('Autoencoder', row, flush=True)
            history.append(row)
    for module in (model.field_encoder, model.planes, model.rgba):
        module.requires_grad_(False)
    del sparse
    codes = torch.cat([model.field_encoder(batch.float()) for batch in inputs.split(64)]).detach()
    torch.save(model.state_dict(), run / 'autoencoder.pt')
    opt = torch.optim.AdamW(model.image_encoder.parameters(), lr=.0007, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, image_steps, eta_min=.00005)
    for step in range(1, image_steps + 1):
        idx = torch.randint(len(corpus), (32,), device=device)
        image = torch.where(torch.rand(32, 1, 1, 1, device=device) < .5, images[idx], generated[idx])
        opt.zero_grad(set_to_none=True)
        predicted = model.image_code(image)
        loss = F.mse_loss(predicted, codes[idx])
        loss.backward()
        opt.step()
        schedule.step()
        if step % 100 == 0:
            print('RGB encoder', step, loss.item(), flush=True)
            history.append(dict(image_step=step, latent_mse=loss.item()))
    torch.cuda.synchronize()
    return history, perf_counter() - started


def main(number=101, widths=DEFAULT_WIDTHS, steps=8276, text_steps=6200, image_steps=6200, dataset=None):
    run = DATA / str(number) / "runs/latent"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    torch.manual_seed(101)
    torch.set_float32_matmul_precision('high')
    run.mkdir(parents=True, exist_ok=True)
    parent = read(PARENT / 'provenance.json')
    if dataset is None:
        dataset_file = DATA / '99/runs/width164/dataset.pt'
        corpus, text = corpus99()
        prompt_set = read(DATA / '99/provenance.json')['prompt_set']
        dataset_number = 99
    else:
        corpus, text, dataset_file, prompt_set = dataset()
        dataset_number = number
    # Caption embedding can initialize additional modules. Reset before model creation.
    torch.manual_seed(101)
    passes = steps * 6 / len(corpus)
    print(number, passes, "passes,", steps, "field steps on", len(corpus), "entries")
    config = Config.from_dict(parent['config'])
    model = LatentFields(config, widths)
    params = sum(p.numel() for p in model.parameters())
    size = sum(p.numel() * (2 if p.numel() > 100000 else 4) for p in model.parameters())
    print(widths, params, 'parameters,', size, 'viewer bytes')
    path = run / 'training.pt'
    if args.report_only:
        model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu')['state'])
        model.cuda()
    else:
        checkpoint = PARENT / parent['checkpoint']
        assert digest(checkpoint) == parent['checkpoint_sha256']
        base = torch.load(checkpoint, weights_only=True, map_location='cpu', mmap=True)
        model.stages.load_state_dict({k.removeprefix('stages.'): v for k, v in base['state'].items()
                                      if k.startswith('stages.text_to_image.')})
        model.cuda()
        history, elapsed = fit(model, corpus, text, 'cuda', run, steps, text_steps, image_steps)
        print('Training seconds', elapsed)
        torch.save(dict(state=model.state_dict(), history=history, seed=101, steps=steps,
                        passes=passes, widths=widths, training_seconds=elapsed,
                        image_steps=image_steps, text_steps=text_steps, parent=100, dataset=dataset_number), path)
    from latent_report import finish
    finish(model.eval(), corpus, text, parent, path, dataset_file, number, prompt_set)


if __name__ == '__main__':
    main()
