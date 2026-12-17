"""Build the model explorer and weight maps for an image/voxel report."""

from html import escape
from pathlib import Path

import numpy as np
from PIL import Image
import torch


ARCHITECTURE_CSS = Path(__file__).with_suffix('.css').read_text(encoding='utf-8')
ARCHITECTURE_JS = Path(__file__).with_suffix('.js').read_text(encoding='utf-8')


def colorize(values, limit):
    """Map negative weights to blue, zero to ivory, and positive weights to red."""
    negative = np.array([27, 75, 131])
    zero = np.array([247, 246, 242])
    positive = np.array([160, 45, 33])
    scaled = np.clip(values / limit, -1, 1)[..., None]
    endpoint = np.where(scaled < 0, negative, positive)
    return np.round(zero + np.abs(scaled) * (endpoint - zero)).astype(np.uint8)


def panel_image(values):
    values = values.detach().float().cpu().numpy()
    limit = max(float(np.quantile(np.abs(values), .99)), 1e-12)
    return colorize(values, limit), limit


def write_map(path, panels):
    images, limits = zip(*(panel_image(panel) for panel in panels), strict=True)
    columns = sum(image.shape[1] for image in images) + 3 * (len(images) - 1)
    mosaic = np.full((images[0].shape[0], columns, 3), 255, dtype=np.uint8)
    start = 0
    for image in images:
        mosaic[:, start:start + image.shape[1]] = image
        start += image.shape[1] + 3
    bitmap = Image.fromarray(mosaic)
    bitmap.resize((max(264, bitmap.width), max(70, bitmap.height)), Image.Resampling.NEAREST).save(path)
    return ' / '.join(f'±{limit:.3g}' for limit in limits)


def sample_matrix(weight):
    rows, cols = weight.shape
    row_ids = torch.linspace(0, rows - 1, min(rows, 96), device=weight.device).round().long()
    col_ids = torch.linspace(0, cols - 1, min(cols, 320), device=weight.device).round().long()
    return weight[row_ids[:, None], col_ids[None, :]]


def architecture_html(out, state, samples):
    """Read trained tensors. Dimensions are per example, with the batch axis omitted."""
    folder = out / 'architecture'
    folder.mkdir(exist_ok=True)
    gradient = np.linspace(-1, 1, 128)[None, :]
    Image.fromarray(colorize(gradient, 1)).save(folder / 'scale.png')
    latent, image_hidden = state['image_encoder.3.weight'].shape
    _, field_hidden = state['field_encoder.2.weight'].shape
    plane_hidden, _ = state['planes.0.weight'].shape
    plane_values = state['planes.2.weight'].shape[0]
    voxel_hidden, features = state['rgba.0.weight'].shape
    convolutional = 'field_stem.1.weight' in state
    fourier = 'field_position.0.weight' in state
    if (state['image_encoder.1.weight'].shape[1] != 64**2 * 3
            or state['field_encoder.0.weight'].shape[1] != 3 * 64**2 * 5
            or plane_values != 3 * 64**2 * features):
        raise ValueError('Unexpected input or plane layout')

    icon_views = {
        'planes.2': (state['planes.2.weight'][:,0].view(3,64,64,features)[...,0].unbind(0),
                     'Hidden unit 0 to feature channel 0, XY / XZ / YZ'),
    }
    if not convolutional:
        icon_views.update({
            'image_encoder.1': (state['image_encoder.1.weight'][0].view(64,64,3).unbind(-1),
                                'Unit 0 spatial weights, R / G / B'),
            'field_encoder.0': (state['field_encoder.0.weight'][0].view(3,64,64,5)[...,3].unbind(0),
                                'Unit 0 opacity-mass weights, XY / XZ / YZ'),
        })

    def learned(key, normalization=False):
        weight = state[key + '.weight']
        if normalization:
            # Vectors use the checkpoint's native order, grouped in rows of 64 for display.
            columns = 64 if weight.numel() % 64 == 0 else weight.numel()
            panels = [state[key + '.weight'].view(-1, columns), state[key + '.bias'].view(-1, columns)]
            label = 'Scale γ / shift β, in code index order'
        elif key in icon_views:
            panels, label = icon_views[key]
        elif weight.ndim > 2:
            kernels = weight[0]
            if weight.ndim == 5:
                kernels = kernels[..., kernels.shape[-1] // 2]
            panels = kernels.unbind(0)
            label = 'Output channel 0, one tile per input channel'
            if weight.ndim == 5:
                label += ', middle kernel depth'
        else:
            panel = sample_matrix(weight)
            panels = (panel,)
            label = ('Rows are outputs, columns are inputs' if panel.shape == weight.shape
                     else 'Evenly sampled output rows and input columns')
        filename = key.replace('.', '-') + '.png'
        limits = write_map(folder / filename, panels)
        shape = ' × '.join(f'{x:,}' for x in weight.shape)
        tensors = 'weight / bias' if normalization else 'weight'
        return (f'<figure class="arch-weights"><a href="architecture/{filename}">'
                f'<img src="architecture/{filename}" alt="Open weight map for {key}" loading="lazy"></a>'
                f'<figcaption><code>{key}</code> · {tensors} · {shape}<br>{label}<br>'
                f'<span class="arch-scale">− <img src="architecture/scale.png" alt="" loading="lazy"> +</span> '
                f'Color limits {limits} (99th percentile of |weights| shown)</figcaption></figure>')

    def layer(title, source, target, key=None, *, normalization=False, note=''):
        dimensions = (f'<dl><div><dt>Input</dt><dd>{source}</dd></div>'
                      f'<div><dt>Output</dt><dd>{target}</dd></div></dl>') if source else f'<p>{target}</p>'
        details = f'<p>{note}</p>' if note else ''
        weight_map = ''
        if key:
            count = state[key + '.weight'].numel() + state[key + '.bias'].numel()
            details += f'<p>{count:,} parameters</p>'
            weight_map = learned(key, normalization)
        return (f'<article class="arch-layer"><div class="arch-layer-meta"><h4>{title}</h4>'
                f'{dimensions}{details}</div>{weight_map}</article>')

    rgb = 'RGB image (64 × 64 × 3)'
    grid = 'RGBA voxel grid (64 × 64 × 64 × 4)'
    code = f'Normalized code ({latent:,})'
    planes = f'XY, XZ, YZ planes (3 × 64 × 64 × {features})'
    voxel_features = f'Per-voxel features (64³ × {features})'

    rgb_vector = 'RGB vector (12,288)'
    voxel_vector = 'Projection vector (61,440)'
    image_input = layer('Center and flatten', rgb, rgb_vector,
              note='Subtract the training RGB background, then flatten in channel-last order. '
                   'A pixel keeps the same input indices in every image.')
    voxel_input = layer('Project and flatten', grid, 'XY, XZ, YZ projections (3 × 64 × 64 × 5 = 61,440)',
              note='Each projection collapses one spatial axis into opacity-weighted RGB, opacity mass, '
                   'and a signed depth moment. Multiple surfaces along that axis contribute to the same summary.')

    if convolutional:
        def convolution_layers(prefix, source, rank, position, target):
            def shape(channels, side):
                return ' × '.join(map(str, [channels] + [side] * rank))

            first = state[prefix + '.1.weight']
            second = state[prefix + '.3.weight']
            return ''.join((
                layer('Add coordinates', source, shape(first.shape[1], 64),
                      note=f'Append normalized {position} coordinates, then move channels first.'),
                layer('Conv + ReLU at 32', shape(first.shape[1], 64), shape(first.shape[0], 32),
                      prefix + '.1', note='Overlapping kernel, stride 2, padding 1.'),
                layer('Conv + ReLU at 16', shape(second.shape[1], 32), shape(second.shape[0], 16),
                      prefix + '.3', note='Overlapping kernel, stride 2, padding 1.'),
                layer('Flatten feature grid', shape(second.shape[0], 16), target),
            ))

        rgb_vector, voxel_vector = 'Image feature vector (12,288)', 'Voxel feature vector (61,440)'
        image_input = convolution_layers('image_encoder.0', rgb, 2, 'XY', rgb_vector)
        voxel_input = convolution_layers('field_stem', grid, 3, 'XYZ', voxel_vector)
    elif fourier:
        image_input = ''.join((
            layer('RGB and XY Fourier features', rgb, 'Position-conditioned pixels (64 × 64 × 16)',
                  'image_encoder.0.mixer.0', note='Center the RGB input and append sine/cosine pairs for both axes.'),
            layer('Residual pixel features', 'Position-conditioned pixels (64 × 64 × 16)', rgb_vector,
                  'image_encoder.0.mixer.2', note='Add learned per-pixel details to centered RGB and flatten.'),
        ))
        voxel_input = ''.join((
            layer('Project with depth Fourier features', grid, 'Position-conditioned plane features (3 × 64 × 64 × 16)',
                  'field_position.0', note='Combine the usual projection summaries with plane coordinates and '
                  'opacity-weighted sine/cosine depth moments.'),
            layer('Residual plane features', 'Position-conditioned plane features (3 × 64 × 64 × 16)', voxel_vector,
                  'field_position.2', note='Add learned details to the five projection channels and flatten.'),
        ))

    image_encoder = ''.join((
        image_input,
        layer('Linear + ReLU', rgb_vector, f'Image features ({image_hidden:,})', 'image_encoder.1'),
        layer('Linear', f'Image features ({image_hidden:,})', f'Raw image code ({latent:,})', 'image_encoder.3'),
        layer('LayerNorm', f'Raw image code ({latent:,})', code,
              'image_encoder.4', normalization=True),
    ))
    voxel_encoder = ''.join((
        voxel_input,
        layer('Linear + ReLU', voxel_vector, f'Field features ({field_hidden:,})', 'field_encoder.0'),
        layer('Linear', f'Field features ({field_hidden:,})', f'Raw field code ({latent:,})', 'field_encoder.2'),
        layer('LayerNorm', f'Raw field code ({latent:,})', code,
              'field_encoder.3', normalization=True),
    ))
    plane_decoder = ''.join((
        layer('Linear + ReLU', code, f'Decoder features ({plane_hidden:,})', 'planes.0'),
        layer('Linear', f'Decoder features ({plane_hidden:,})',
              f'Flat plane coefficients ({plane_values:,})', 'planes.2'),
        layer('Reshape', f'Flat plane coefficients ({plane_values:,})', planes),
    ))
    rgba_head = ''.join((
        layer('Sum plane features', planes, voxel_features,
              note='At each (x, y, z), add the XY, XZ, and YZ feature vectors at its three corresponding coordinates.'),
        layer('Linear + ReLU', voxel_features,
              f'Per-voxel hidden activations (64³ × {voxel_hidden})', 'rgba.0'),
        layer('Linear + sigmoid', f'Per-voxel hidden activations (64³ × {voxel_hidden})', grid, 'rgba.2',
              note='The same weights map every voxel’s features to RGB and opacity.'),
    ))

    def group(stage, title, layers):
        return f'<section data-stage="{stage}"><h3>{title}</h3>{layers}</section>'

    reference = ''.join((
        group('rgb', 'RGB input', layer('RGB input', None, rgb)),
        group('voxels', 'Voxel input', layer('Voxel input', None, grid,
              note='The preview is an isometric render of the full target voxel grid.')),
        group('image', 'Image encoder', image_encoder),
        group('field', 'Voxel encoder', voxel_encoder),
        group('latent', 'Latent code', layer('Shared code format', None, code,
              note='Either encoder supplies its own code to the same decoder. During image training, '
                   'the image encoder learns to predict the voxel encoder’s code.')),
        group('planes', 'Plane decoder', plane_decoder),
        group('rgba', 'RGBA head', rgba_head),
        group('output', 'Decoded field', layer('Decoded field', None, grid,
              note='The preview shows the saved isometric reconstruction for the selected route.')),
    ))

    def node(stage, title, dimensions, visual='', caption=''):
        return (f'<button class="arch-node" type="button" data-node="{stage}" aria-pressed="false">'
                f'{visual}<strong>{title}</strong><span class="arch-shape">{dimensions}</span>{caption}</button>')

    def preview(stage):
        return f'<img data-preview="{stage}" alt="">'

    graph = ''.join((
        node('rgb', 'RGB input', '64 × 64 × 3', preview('rgb')),
        node('voxels', 'Voxel input', '64³ × 4', preview('voxels')),
        node('image', 'Image encoder', f'12,288 → {image_hidden:,} → {latent:,}'),
        node('field', 'Voxel encoder', f'61,440 → {field_hidden:,} → {latent:,}'),
        node('latent', 'Latent code', f'{latent:,} values', '<span class="arch-vector" aria-hidden="true"></span>'),
        node('planes', 'Plane decoder', f'3 × 64² × {features}',
             '<span class="arch-planes" aria-hidden="true"><i>XY</i><i>XZ</i><i>YZ</i></span>'),
        node('rgba', 'RGBA head', f'{features} → {voxel_hidden} → 4 per voxel'),
        node('output', 'Decoded field', '64³ × 4', preview('output'), '<small data-output-route>From RGB</small>'),
    ))
    options = ''.join(f'<option value="{i}" data-file="{escape(sample["file"])}">{escape(sample["name"])}</option>'
                      for i, sample in enumerate(samples))
    parameters = sum(tensor.numel() for tensor in state.values())
    return f"""<section id="architecture" class="architecture" aria-labelledby="architecture-heading">
<h2 id="architecture-heading">Model architecture</h2>
<p>{parameters:,} parameters. Tensor dimensions omit the batch axis.</p>
<div class="arch-explorer" hidden>
  <div class="arch-toolbar">
    <div class="arch-routes" role="group" aria-label="Model route">
      <button type="button" data-route="both" aria-pressed="true">Both routes</button>
      <button type="button" data-route="image" aria-pressed="false">Image → voxel</button>
      <button type="button" data-route="field" aria-pressed="false">Voxel → voxel</button>
    </div>
    <label>Held-out example <select class="arch-example">{options}</select></label>
  </div>
  <div class="arch-scroll" role="region" aria-label="Scrollable model graph" tabindex="0">
    <div class="arch-graph"><canvas aria-hidden="true"></canvas>{graph}</div>
  </div>
  <p class="arch-scroll-hint">Scroll horizontally to see the full model →</p>
  <div class="arch-inspector" aria-labelledby="arch-selected-stage">
    <div class="arch-stage">
      <h3 id="arch-selected-stage"></h3>
      <div class="arch-steps" role="group" aria-label="Layers in selected stage"></div>
    </div>
    <div class="arch-selected" aria-live="polite"></div>
  </div>
</div>
<details class="arch-reference" open><summary>All layer dimensions and weight maps</summary>{reference}</details>
</section>
<script>{ARCHITECTURE_JS}</script>"""
