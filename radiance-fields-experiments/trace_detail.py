"""Trace spatial color and opacity detail through the convolutional latent models.

Paired, mass-balanced stripe patterns isolate local changes on unseen fields.
The report measures activation sensitivity, paired-bit recovery and output gain.
"""

import argparse
from collections import defaultdict
from importlib import import_module
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

recipe = import_module('000125')
pipeline = recipe.pipeline
DATA = pipeline.training.DATA
OUT = DATA / '128'
EXPERIMENTS = (125, 127, 128)
PERIODS = (2, 4, 8, 16, 32, 64)
ROUTES = ('Field', 'Image')
SIGNALS = ('Color', 'Opacity')
SIDE = 64
POINTS = SIDE ** 3
SAMPLE_VALUES = 32768
BIT_COUNTS = np.array([i.bit_count() for i in range(256)], dtype=np.float32)


class ActivationTrace:
    """Sample the same activation indices in both members of every probe pair."""

    def __init__(self):
        self.indices = {}
        self.values = {}

    def record(self, name, value):
        flat = value.reshape(2, -1)
        count = flat.shape[-1]
        if count > SAMPLE_VALUES:
            if count not in self.indices:
                generator = torch.Generator().manual_seed(104 + count)
                self.indices[count] = torch.randint(count, (SAMPLE_VALUES,), generator=generator).cuda()
            flat = flat.index_select(1, self.indices[count])
        self.values[name] = (list(value.shape[1:]), flat.float().cpu().numpy())

    def forward(self, model, route, value):
        self.values = {}
        self.record('Input RGB' if route == 'Image' else 'Input RGBA', value)
        handles = []

        def tap(name, module):
            handles.append(module.register_forward_hook(lambda _, args, result: self.record(name, result)))

        if route == 'Field':
            names = ('Coordinates', 'Conv 64³', 'ReLU 64³', 'Conv 32³', 'ReLU 32³',
                     'Conv 16³', 'ReLU 16³', 'Conv 8³', 'ReLU 8³', 'Flatten spatial grid')
            if len(model.field_stem) == 8:
                names = names[:7] + names[-1:]
            for name, module in zip(names, model.field_stem, strict=True):
                tap(name, module)
            tap('Latent linear', model.field_encoder[0])
            tap('Latent normalization', model.field_encoder[1])
        else:
            names = ('Coordinates', 'Conv 64²', 'ReLU 64²', 'Conv 32²', 'ReLU 32²',
                     'Conv 16²', 'ReLU 16²', 'Flatten spatial grid')
            if len(model.image_encoder[0]) in (10, 11):
                names = names[:-1] + ('Extra Conv 16²', 'Extra ReLU 16²', names[-1])
            if hasattr(model.image_encoder[0][-2], 'view_head'):
                names = names[:-1] + ('Multiview feedback', names[-1])
            for name, module in zip(names, model.image_encoder[0], strict=True):
                tap(name, module)
            tap('Latent linear', model.image_encoder[1])
            tap('Latent normalization', model.image_encoder[2])
            for module in model.image_encoder[3:]:
                if hasattr(module, 'denoise_down'):
                    tap('Denoising features', module.denoise_down)
                    tap('Denoising correction', module.denoise_up)
                    tap('Denoised image code', module)
                else:
                    tap('Global correction features', module.down)
                    tap('Global latent correction', module.up)
                    tap('Corrected image code', module)
        names = ('Decoder linear', 'Decoder ReLU', 'Reshape 16²', 'Interpolate 32²',
                 'Conv 32² planes', 'ReLU 32² planes', 'Interpolate 64²', 'Conv 64² planes',
                 'Split feature planes')
        volume = isinstance(model.planes[3], torch.nn.ConvTranspose3d) if len(model.planes)>3 else False
        if volume:
            names = (('Decoder linear', 'Decoder ReLU', 'Reshape 8³', 'Transpose Conv 16³',
                      'ReLU decoder 16³', 'Transpose Conv 32³', 'ReLU decoder 32³',
                      'Transpose Conv 64³') if len(model.planes)==8 else
                     ('Decoder linear', 'Decoder ReLU', 'Reshape 16³', 'Transpose Conv 32³',
                      'ReLU decoder 32³', 'Transpose Conv 64³'))
        for name, module in zip(names, model.planes, strict=True):
            tap(name, module)
        def head(label, modules, summed):
            handles.append(modules[0].register_forward_pre_hook(
                lambda _, args: self.record(summed, args[0])))
            for suffix, module in zip(('hidden linear', 'hidden ReLU', 'logits'), modules, strict=True):
                tap(f'{label} {suffix}', module)

        if hasattr(model, 'color_planes'):
            head('Opacity', model.rgba, 'Sum opacity planes')
            names = ('RGB transpose conv 32²', 'RGB ReLU 32²', 'RGB transpose conv 64²', 'Split RGB planes')
            for name, module in zip(names, model.color_planes, strict=True):
                tap(name, module)
            head('RGB', model.rgb, 'Sum RGB planes')
        else:
            head('RGBA', model.rgba, 'Native voxel features' if volume else 'Sum planes at each voxel')
        try:
            code = model.encode(value) if route == 'Field' else model.image_code(value)
            output = model.decode(code) if route == 'Field' else model.decode_image(code, value)
            self.record('RGBA sigmoid output', output)
        finally:
            for handle in handles:
                handle.remove()
        return output


def paired_fields(original, signal, period, axis):
    """Preserve weighted color mean or total opacity while changing spatial detail."""
    alpha = original[..., 3]
    stripe = (2 * ((torch.arange(SIDE, device=alpha.device) // (period // 2)) % 2) - 1).float()
    shape = [1, 1, 1]
    shape[axis] = SIDE
    pattern = stripe.reshape(shape).expand(SIDE, SIDE, SIDE)
    pattern = pattern - (pattern * alpha).sum() / alpha.sum().clamp_min(1)
    peak = pattern.abs().max()
    if peak < 1e-6 or (pattern.square() * alpha).sum() / alpha.sum().clamp_min(1) < 1e-5:
        return None
    pattern = pattern / peak
    pair = original[None].repeat(2, 1, 1, 1, 1)
    if signal == 'Color':
        direction = original.new_tensor(((1, -1, 0), (0, 1, -1), (-1, 0, 1))[axis])
        occupied = alpha > 0
        base = (.25 + .5 * original[..., :3]) * occupied[..., None]
        delta = .20 * pattern[..., None] * direction * occupied[..., None]
        pair[0, ..., :3] = base + delta
        pair[1, ..., :3] = base - delta
    else:
        # Keep color fixed and alter density around the 0.5 occupancy threshold.
        pair[0, ..., 3] = alpha * (.65 + .30 * pattern)
        pair[1, ..., 3] = alpha * (.65 - .30 * pattern)
    return pair


def activation_metrics(shape, values):
    """Quantized bit changes and a normalized linear response to a paired detail bit."""
    a, b = values
    delta = a - b
    scale = max(float(np.sqrt(np.mean(values**2))), 1e-12)
    quantized = np.rint((np.clip(values / (4 * scale), -1, 1) + 1) * 127.5).astype(np.uint8)
    changed = float(BIT_COUNTS[np.bitwise_xor(quantized[0], quantized[1])].mean())
    histogram = np.bincount(quantized.ravel(), minlength=256)
    probability = histogram[histogram > 0] / histogram.sum()
    entropy = float(-(probability * np.log2(probability)).sum())
    size = math.prod(shape)
    direction = delta / max(float(np.linalg.norm(delta)), 1e-12)
    return dict(shape=shape, values=size, bit_density=changed * size / POINTS,
                bits_per_value=changed, entropy=entropy,
                response=float(np.sqrt(np.mean(delta**2)) / scale)), direction


def output_gain(output, target, signal):
    # Signed projection onto the actual input detail. Zero means no correct
    # response at that spatial frequency, one means a full-amplitude response.
    if signal == 'Color':
        difference = target[0, ..., :3] - target[1, ..., :3]
        predicted = output[0, ..., :3] - output[1, ..., :3]
        weight = target[0, ..., 3:4]
    else:
        difference = target[0, ..., 3] - target[1, ..., 3]
        predicted = output[0, ..., 3] - output[1, ..., 3]
        weight = 1
    energy = (difference.square() * weight).sum()
    return float((predicted * difference * weight).sum() / energy.clamp_min(1e-12))


def leave_one_out(directions):
    """Identify paired polarity with a template made from other unseen shapes."""
    vectors = np.stack(directions)
    gram = vectors @ vectors.T
    scores = gram.sum(axis=1) - np.diag(gram)
    wins = np.count_nonzero(scores > 1e-7) + .5 * np.count_nonzero(np.abs(scores) <= 1e-7)
    return float(wins), len(scores)


def bit_recovery(accuracy):
    if accuracy <= .5:
        return 0.
    error = 1 - accuracy
    return 1. if error == 0 else 1 + error * math.log2(error) + (1-error) * math.log2(1-error)


def evaluate(model, examples, number, periods=PERIODS, axes=range(3)):
    trace = ActivationTrace()
    results = {route: {signal: {} for signal in SIGNALS} for route in ROUTES}
    for signal in SIGNALS:
        for period in periods:
            layers = {route: defaultdict(list) for route in ROUTES}
            gains = {route: [] for route in ROUTES}
            successes = {route: defaultdict(lambda: [0., 0]) for route in ROUTES}
            for axis in axes:
                vectors = {route: defaultdict(list) for route in ROUTES}
                for name, field in examples:
                    pair = paired_fields(field, signal, period, axis)
                    if pair is None:
                        continue
                    image = pipeline.render_field(pair, *pipeline.ISO, side=64)
                    for route, source in (('Field', pair), ('Image', image)):
                        output = trace.forward(model, route, source)
                        gains[route].append(output_gain(output, pair, signal))
                        for layer, (shape, activations) in trace.values.items():
                            metrics, direction = activation_metrics(shape, activations)
                            layers[route][layer].append(metrics)
                            vectors[route][layer].append(direction)
                        if name == 'Synthetic tomato' and axis == 0 and period in (4, 32) and signal == 'Color':
                            save_probe(number, route, period, pair, output)
                for route in ROUTES:
                    for layer, directions in vectors[route].items():
                        if len(directions) < 2:
                            continue
                        wins, count = leave_one_out(directions)
                        successes[route][layer][0] += wins
                        successes[route][layer][1] += count
            for route in ROUTES:
                rows = []
                for name, measurements in layers[route].items():
                    wins, count = successes[route][name]
                    accuracy = wins / count if count else .5
                    row = dict(name=name, shape=measurements[0]['shape'], values=measurements[0]['values'],
                               accuracy=accuracy, probe_bits=bit_recovery(accuracy), trials=count)
                    for key in ('bit_density', 'bits_per_value', 'entropy', 'response'):
                        row[key] = float(np.mean([m[key] for m in measurements]))
                    rows.append(row)
                results[route][signal][str(period)] = dict(layers=rows, gain=float(np.mean(gains[route])),
                                                           trials=len(gains[route]))
            print(number, signal, 'period', period,
                  *(f'{route}: output gain {results[route][signal][str(period)]["gain"]:.3f}' for route in ROUTES),
                  flush=True)
    return results


def save_probe(number, route, period, pair, output):
    folder = OUT / 'detail-trace'
    folder.mkdir(exist_ok=True)
    for label, field in (('target', pair), ('decoded', output)):
        rgb = pipeline.render_field(field[:1], *pipeline.ISO, side=128)[0]
        pixels = pipeline.quantize(rgb).flip(0).cpu().numpy()
        Image.fromarray(pixels).save(folder / f'{number}-{route.lower()}-{period}-{label}.webp', lossless=True, exact=True)


def load_model(number):
    folder = DATA / str(number)
    record = json.loads((folder / 'provenance.json').read_text())
    checkpoint = folder / record['checkpoint']
    if isinstance(number, str):
        from daytime_image_teacher import build_model
        model = build_model(record['latent_dim'], variant=record['architecture']['variant'])
    else:
        factory = import_module(f'{number:06}') if number >= 129 else recipe
        model = factory.build_model(record['latent_dim'])
    if checkpoint.exists():
        assert pipeline.training.digest(checkpoint) == record['checkpoint_sha256']
        state = torch.load(checkpoint, weights_only=True, mmap=True, map_location='cpu')['state']
    else:
        # Reconstruct a retained experimental browser checkpoint after pruning
        # its original FP32 training file. Large browser matrices are FP16.
        published = DATA.parent / 'model-viewer/published'
        manifest = json.loads((published / f'latent-{number}.json').read_text())
        assert manifest['checkpoint_sha256'] == record['checkpoint_sha256']
        binary = published / (manifest['checkpoint_sha256'] + '.bin')
        assert binary.stat().st_size == manifest['weight_bytes']
        state = {}
        for name, item in manifest['tensors'].items():
            if name in model.state_dict():
                dtype = '<f2' if item['dtype']=='float16' else '<f4'
                array = np.memmap(binary, mode='r', dtype=dtype, offset=item['offset'], shape=tuple(item['shape']))
                state[name] = torch.from_numpy(np.array(array, dtype=np.float32))
    model.load_state_dict(state,strict=True)
    return model.cuda().eval()


def unseen_fields():
    corpus, _, _, _ = pipeline.scenes.data.expanded_corpus()
    return [(name, pipeline.surface_field(obj, SIDE, samples=640000, seed=731565).cuda())
            for group, name, obj in pipeline.cohorts(pipeline.training.ROOT, corpus.base) if group == 'unseen']


@torch.inference_mode()
def main(number=None):
    examples = unseen_fields()
    assert len(examples) == 8
    data = dict(periods=PERIODS, objects=[name for name, _ in examples], experiments={})
    if number is not None:
        # Reuse saved comparisons so checkpoint retention never forces a retrain.
        for prior in range(128, number):
            path = DATA / str(prior) / 'detail-trace.json'
            if path.exists():
                saved = json.loads(path.read_text())
                assert saved['objects'] == data['objects'] and saved['periods'] == list(PERIODS)
                data['experiments'][str(prior)] = saved['experiments'][str(prior)]
    for number in EXPERIMENTS if number is None else (number,):
        model = load_model(number)
        data['experiments'][str(number)] = evaluate(model, examples, number)
        del model
        torch.cuda.empty_cache()
        (OUT / 'detail-trace.json').write_text(json.dumps(data, separators=(',', ':')))
    write_report(data)


def decoder_capacity(numbers=(127, 128), color_weight=1., append=False):
    """Optimize only the latent on known probe targets to isolate decoder capability."""
    color_recipe = import_module('000128')
    with torch.no_grad():
        examples = [(name, field) for name, field in unseen_fields() if name in ('tram', 'Synthetic tomato')]
    results = []

    def metrics(output, target):
        alpha = target[..., 3]
        color = ((output[..., :3] - target[..., :3]).abs().mean(-1) * alpha).sum() / alpha.sum()
        predicted, occupied = output[..., 3] >= .5, alpha >= .5
        iou = (predicted & occupied).sum() / (predicted | occupied).sum().clamp_min(1)
        return dict(gain=output_gain(output, target, 'Color'), color_mae=float(color), iou=float(iou))

    for number in numbers:
        model = load_model(number).requires_grad_(False)
        for name, original in examples:
            for period in (4, 32):
                with torch.no_grad():
                    target = paired_fields(original, 'Color', period, 0)
                    if target is None:
                        continue
                    initial = model.encode(target)
                    before = metrics(model.decode(initial), target)
                code = torch.nn.Parameter(initial.clone())
                optimizer = torch.optim.Adam([code], lr=.03)
                alpha = target[..., 3]
                for _ in range(120):
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        output = model.decode(code)
                    color = ((output[..., :3] - target[..., :3]).abs().mean(-1) * alpha).sum() / alpha.sum()
                    predicted = output[..., 3]
                    opacity = F.binary_cross_entropy(predicted, alpha, weight=1 + 3*alpha)
                    dice = 1 - 2*(predicted * alpha).sum() / (predicted + alpha).sum()
                    loss = (color_weight * (color + color_recipe.voxel_color_loss(output, target)) + opacity + .2*dice
                            + .01*F.mse_loss(code, initial))
                    loss.backward()
                    optimizer.step()
                with torch.no_grad():
                    after = metrics(model.decode(code), target)
                    relative_change = float((code - initial).norm() / initial.norm().clamp_min(1e-12))
                result = dict(experiment=number, object=name, period=period, color_weight=color_weight, before=before, after=after,
                              relative_latent_change=relative_change)
                results.append(result)
                print('Decoder capacity:', result, flush=True)
        del model
        torch.cuda.empty_cache()
    data = json.loads((OUT / 'detail-trace.json').read_text())
    data['decoder_capacity'] = data.get('decoder_capacity', []) + results if append else results
    (OUT / 'detail-trace.json').write_text(json.dumps(data, separators=(',', ':')))
    write_report(data)


def write_report(data):
    # The standalone report viewer is copied alongside the diagnostic data.
    template = Path(__file__).with_name('detail_trace_template.html').read_text()
    (OUT / 'detail-trace.html').write_text(template.replace('/*TRACE_DATA*/null', json.dumps(data)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('number', nargs='?', type=int, choices=(129, 130, 131, 133, 134))
    number = parser.parse_args().number
    if number is not None:
        OUT = DATA / str(number)
    main(number)
    decoder_capacity(numbers=(number,) if number else (127, 128))
    decoder_capacity(numbers=(number or 128,), color_weight=8., append=True)
