"""Sample mesh fields (requires libigl==2.6.3), then train both stages."""
import argparse
import json

import numpy as np
from udf_views import comparison, LEVEL
import torch
from torch import nn
from torch.nn import functional as F

from blocks import CATALOG, catalog_entries, load_mesh
from image_to_latent import ImageEncoder, SourceImages
from mesh_udf import CACHE, N_INPUT, N_QUERY, N_TEST, prepare, query

OUT = CACHE.parent.parent / '000016'
BATCH = 16
LATENT = 1024


def position(xyz):
    phase = (xyz.unsqueeze(-1) * xyz.new_tensor([1, 2, 4, 8]) * torch.pi).flatten(-2)
    return torch.cat([xyz, phase.sin(), phase.cos()], -1)


class Field(nn.Module):
    def __init__(self):
        super().__init__()
        # Keep 000015's initialization sequence for all independent weights.
        first = nn.Linear(27 + 5, 128)
        second = nn.Linear(128, 128)
        self.material_weight = nn.Parameter(first.weight[:, 27:].detach().clone())
        self.first_bias = first.bias
        self.second_bias = second.bias
        self.queries = nn.Parameter(torch.randn(1, 32, 128) * .1)
        self.pool = nn.MultiheadAttention(128, 4, batch_first=True)
        self.mix = nn.TransformerEncoderLayer(128, 4, 256, dropout=0, batch_first=True,
                                              norm_first=True, activation='gelu')
        self.code = nn.Sequential(nn.Flatten(), nn.Linear(32 * 128, LATENT), nn.LayerNorm(LATENT))
        self.condition = nn.Linear(LATENT, 4 * 2 * 192)
        self.coords = nn.Linear(27, 192)
        self.hidden = nn.ModuleList(nn.Linear(192, 192) for _ in range(4))
        self.out = nn.Linear(192, 5)

    def encode(self, samples):
        # Both paths differentiate through these same decoder parameters.
        features = torch.cat([position(samples[..., :3]), samples[..., 3:]], -1)
        weight = torch.cat([self.coords.weight[:128], self.material_weight], dim=1)
        h = F.gelu(F.linear(features, weight, self.first_bias))
        tokens = F.linear(h, self.hidden[0].weight[:128, :128], self.second_bias)
        pooled, _ = self.pool(self.queries.expand(len(tokens), -1, -1), tokens, tokens,
                              need_weights=False)
        return self.code(self.mix(pooled + self.queries))

    def decode(self, code, xyz):
        # The same continuous function is evaluated at every coordinate.
        params = self.condition(code).view(len(code), 4, 2, 1, 192)
        h = self.coords(position(xyz))
        for index, layer in enumerate(self.hidden):
            scale, bias = params[:, index].unbind(1)
            h = F.silu(layer(h) * (1 + scale) + bias)
        logits = self.out(h).float()
        return torch.cat([F.softplus(logits[..., :1]) * .1, logits[..., 1:].sigmoid()], -1)


class RGBEncoder(ImageEncoder):
    """Declare the dense and convolutional layers for predicting the latent code."""

    def __init__(self, latent_dim, *, image_side=128, channels=(32, 64, 96, 160, 256), hidden_dim=512):
        nn.Module.__init__(self)
        self.image_side = image_side
        layers = []
        for channels_in, channels_out in zip((3, *channels[:-1]), channels):
            layers.extend((nn.Conv2d(channels_in, channels_out, 3, stride=2, padding=1),
                           nn.GroupNorm(8, channels_out), nn.GELU()))
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((4, 4)))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(4 * 4 * channels[-1], hidden_dim), nn.GELU(),
                                  nn.Linear(hidden_dim, latent_dim))
        self.register_buffer('latent_mean', torch.zeros(latent_dim))
        self.register_buffer('latent_scale', torch.ones(latent_dim))


def train_field(field, samples):
    opt = torch.optim.AdamW(field.parameters(), lr=.0003)
    for epoch in range(6):
        total = 0.
        for ids in torch.randperm(len(samples), device=samples.device).split(BATCH):
            batch = samples[ids]
            target = batch[:, N_INPUT:N_INPUT + N_QUERY]
            opt.zero_grad(set_to_none=True)
            code = field.encode(batch[:, :N_INPUT])
            pred = field.decode(code, target[..., :3])
            loss = 10 * F.l1_loss(pred[..., 0], target[..., 3]) + F.l1_loss(pred[..., 1:], target[..., 4:])
            loss.backward()
            opt.step()
            total += loss.item() * len(ids)
        print('Field epoch', epoch + 1, 'loss', total / len(samples))


def train_image(encoder, images, codes):
    encoder.latent_mean.copy_(codes.mean(0))
    encoder.latent_scale.copy_(codes.std(0).clamp_min(1e-5))
    target = (codes - encoder.latent_mean) / encoder.latent_scale
    opt = torch.optim.AdamW(encoder.parameters(), lr=.0003)
    for epoch in range(20):
        total = 0.
        for ids in torch.randperm(len(images), device=images.device).split(BATCH):
            opt.zero_grad(set_to_none=True)
            prediction = encoder.standardized_latent(images[ids].float() / 255)
            loss = F.mse_loss(prediction, target[ids])
            loss.backward()
            opt.step()
            total += loss.item() * len(ids)
        print('Image epoch', epoch + 1, 'standardized MSE', total / len(images))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(173)
    torch.set_float32_matmul_precision('high')
    specs = catalog_entries(CATALOG)
    held = len(specs) // 20
    if args.report_only:
        specs = specs[:held]
    if any(not (CACHE / (s['source_sha256'] + '.npy')).exists() for s in specs):
        prepare(specs)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Device', device)
    samples = torch.empty(len(specs), N_INPUT + N_QUERY + N_TEST, 8, device=device)
    for i, spec in enumerate(specs):
        samples[i].copy_(torch.from_numpy(np.load(CACHE / (spec['source_sha256'] + '.npy'))))
    field = Field().to(device)
    encoder = RGBEncoder(LATENT).to(device)
    if args.report_only:
        field.load_state_dict(torch.load(OUT / 'field.pt', weights_only=True, map_location=device))
    else:
        train_field(field, samples[held:])
        torch.save(field.state_dict(), OUT / 'field.pt')
    field.eval().requires_grad_(False)
    codes = torch.cat([field.encode(x) for x in samples[:, :N_INPUT].split(BATCH)])
    source = SourceImages(CATALOG, specs)
    images = torch.empty(len(specs), 3, 128, 128, dtype=torch.uint8, device=device)
    for i in range(len(source)):
        image = source[i]
        images[i] = F.interpolate(image[None].float(), 128, mode='bilinear', antialias=True)[0].round()
    if args.report_only:
        encoder.load_state_dict(torch.load(OUT / 'image.pt', weights_only=True, map_location=device))
    else:
        train_image(encoder, images[held:], codes[held:])
        torch.save(encoder.state_dict(), OUT / 'image.pt')
    encoder.eval().requires_grad_(False)
    predicted = torch.cat([encoder(x.float() / 255) for x in images[:held].split(BATCH)])
    report(field, specs[:held], samples[:held, -N_TEST:], images[:held], codes[:held], predicted)


@torch.no_grad()
def report(field, specs, tests, images, codes, predicted):
    baseline = CACHE.parent / 'scores.json'
    reference = json.loads(baseline.read_text()) if baseline.exists() else {}
    scores = {}
    rows = []
    for label, latent in [('Autoencoder', codes), ('Image', predicted),
                          ('Wrong image', predicted.roll(1, 0))]:
        values = torch.cat([field.decode(z, xyz) for z, xyz in
                            zip(latent.split(BATCH), tests[..., :3].split(BATCH), strict=True)])
        error = (values[..., 0] - tests[..., 3]).abs()
        near = tests[..., 3] < .05
        rgb = (values[..., 1:4] - tests[..., 4:7]).abs()
        scores[label] = dict(udf_mae=error.mean().item(), near_mae=error[near].mean().item(),
                             rgb_mae=rgb.mean().item(), near_count=near.sum().item())
        if label in reference:
            ref = reference[label]
            rows.append(f'<tr><td>{label} · 000015</td><td>{ref["udf_mae"]:.5f}</td>'
                        f'<td>{ref["near_mae"]:.5f}</td><td>{ref["rgb_mae"]:.5f}</td></tr>')
        rows.append(f'<tr><td>{label} · 000016</td><td>{error.mean():.5f}</td>'
                    f'<td>{error[near].mean():.5f}</td><td>{rgb.mean():.5f}</td></tr>')
    print(scores)
    (OUT / 'scores.json').write_text(json.dumps(scores, indent=2))
    parts = [f'''<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>000016 · Shared encoder and decoder weights</title>
    <style>body{{background:#f1f1f1}}main{{max-width:1024px;margin:auto}}
    table{{text-align:left}}.views{{width:100%;table-layout:fixed}}
    .views th:first-child{{width:10%}}.views th{{overflow-wrap:anywhere}}
    .views img{{width:100%;display:block}}th,td{{padding:4px}}
    summary{{cursor:pointer;margin:8px 0}}section{{break-inside:avoid}}
    @media(max-width:640px){{.views{{font-size:12px}}.views th:first-child{{width:16%}}th,td{{padding:1px}}}}
    </style><main><h1>000016 · Shared encoder and decoder weights</h1>
    <p>Compared with <a href="../000015/report.html">000015</a>, the field encoder now shares
    19,840 weights with the decoder. Both use the same 128 × 27 coordinate projection
    and 128 × 128 block of the next layer. Biases and UDF + RGBA input weights remain independent.</p>
    <p>Compare the original mesh with reconstructions from 3D samples (middle) and one RGB image (right).
    Both use the same decoder. Only the first angle was shown to the image encoder.</p>
    <p>All columns share the same camera, scale and lighting. For display, we extract each decoded
    surface at unsigned distance {LEVEL} on a 128³ grid. This can thicken features or hide them.
    <a href="#scores">Scores and training details</a></p>''']
    footer = ['''<h2 id="scores">Held-out scores</h2>''',
    f'''<p>{len(specs)} meshes excluded from both training stages and latent normalization.
    Each has {N_TEST} independent uniform test points. Distances use world units
    (longest object dimension 1.65). Near means true distance below 0.05.
    The control shifts each image prediction to the next object. RGB uses a 0–1 scale. Lower is better.</p>
    <table><tr><th>Code source</th><th>Distance MAE</th><th>Near MAE</th><th>RGB MAE</th></tr>''',
    *rows, '''</table><h2>Training</h2>
    <p>Each object has 2,048 input samples and 4,096 separate training queries.
    Half are uniform in the cube and half are random surface points with Gaussian noise
    (σ = 0.04 per axis). The samples stay fixed across epochs. Each target is the distance
    to the closest triangle and the interpolated RGBA at that location. Alpha represents material opacity.</p>
    <p>XYZ plus four Fourier frequencies per axis and UDF + RGBA → two dense layers →
    32 attention queries → self-attention → one 1,024-value code. This code scales and shifts
    four 192-unit layers at each XYZ. Loss is 10 × distance MAE + RGBA MAE for six epochs.
    The RGB encoder trains for 20 epochs on frozen standardized codes.</p>
    ''']
    y, x = np.mgrid[1:-1:240j, -1:1:240j]
    xyz = np.stack((x, y, np.zeros_like(x)), -1).reshape(-1, 3)
    points = torch.tensor(xyz, device=images.device, dtype=torch.float32)[None]
    for i in np.linspace(0, len(specs) - 1, 13, dtype=int):
        original = load_mesh(specs[i])
        actual = query(original, xyz)[:, 3:]
        decoded = field.decode(torch.stack([codes[i], predicted[i]]), points.expand(2, -1, -1))
        parts.append(comparison(OUT, i, specs[i], original, field, codes[i], predicted[i],
                                images[i], actual, decoded))
    parts.extend(footer)
    (OUT / 'report.html').write_text('\n'.join(parts) + '</main></html>')


if __name__ == '__main__':
    main()
