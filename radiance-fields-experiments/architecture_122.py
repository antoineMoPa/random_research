"""Build the model explorer and weight maps for an image/voxel report."""

from html import escape
import json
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
    bitmap.resize((max(264, bitmap.width), max(70, bitmap.height)), Image.Resampling.NEAREST).save(path, lossless=True, exact=True)
    return ' / '.join(f'±{limit:.3g}' for limit in limits)


def sample_matrix(weight):
    rows, cols = weight.shape
    row_ids = torch.linspace(0, rows - 1, min(rows, 96), device=weight.device).round().long()
    col_ids = torch.linspace(0, cols - 1, min(cols, 320), device=weight.device).round().long()
    return weight[row_ids[:, None], col_ids[None, :]]


def architecture_html(out, state, samples):
    """Read trained tensors. Dimensions are per example, with the batch axis omitted."""
    if 'field_encoder.0.queries' in state:
        return attention_architecture_html(out, state, samples)
    folder = out / 'architecture'
    folder.mkdir(exist_ok=True)
    suffix = Path(samples[0]['file']).suffix
    gradient = np.linspace(-1, 1, 128)[None, :]
    Image.fromarray(colorize(gradient, 1)).save(folder / f'scale{suffix}', lossless=True, exact=True)
    volume = 'planes.5.weight' in state and state['planes.5.weight'].ndim == 5
    funnel = 'planes.7.weight' in state or volume
    grouped = funnel and 'field_stem.7.weight' not in state
    split = 'rgb.0.weight' in state
    image_code_key = 'image_encoder.1' if funnel else 'image_encoder.3'
    field_code_key = 'field_encoder.0' if funnel else 'field_encoder.2'
    latent, image_hidden = state[image_code_key + '.weight'].shape
    _, field_hidden = state[field_code_key + '.weight'].shape
    field_groups = 1
    image_groups = 1
    decoder_groups = 1
    if grouped:
        spatial_features = state['field_stem.5.weight'].shape[0]*16**3
        field_groups = spatial_features//field_hidden
        field_hidden = spatial_features
    if funnel:
        image_features = state['image_encoder.0.5.weight'].shape[0]*16**2
        image_groups = image_features//image_hidden
        image_hidden = image_features
    plane_hidden, plane_input = state['planes.0.weight'].shape
    if funnel:
        decoder_groups = latent//plane_input
    voxel_hidden, features = state['rgba.0.weight'].shape
    plane_values = 3 * 64**2 * features if funnel else state['planes.2.weight'].shape[0]
    convolutional = 'field_stem.1.weight' in state
    fourier = 'field_position.0.weight' in state
    if not funnel and (state['image_encoder.1.weight'].shape[1] != 64**2 * 3
            or state['field_encoder.0.weight'].shape[1] != 3 * 64**2 * 5
            or plane_values != 3 * 64**2 * features):
        raise ValueError('Unexpected input or plane layout')

    icon_views = {}
    if not funnel:
        icon_views['planes.2'] = (state['planes.2.weight'][:,0].view(3,64,64,features)[...,0].unbind(0),
                                  'Hidden unit 0 to feature channel 0, XY / XZ / YZ')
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
            kernels = weight[:, 0] if key.startswith('color_planes.') or (volume and key in ('planes.3','planes.5','planes.7')) else weight[0]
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
        filename = key.replace('.', '-') + suffix
        limits = write_map(folder / filename, panels)
        shape = ' × '.join(f'{x:,}' for x in weight.shape)
        tensors = 'weight / bias' if normalization else 'weight'
        return (f'<figure class="arch-weights"><a href="architecture/{filename}">'
                f'<img src="architecture/{filename}" alt="Open weight map for {key}" loading="lazy"></a>'
                f'<figcaption><code>{key}</code> · {tensors} · {shape}<br>{label}<br>'
                f'<span class="arch-scale">− <img src="architecture/scale{suffix}" alt="" loading="lazy"> +</span> '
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
        def convolution_layers(prefix, source, rank, position, target, sizes):
            def shape(channels, side):
                return ' × '.join(map(str, [channels] + [side] * rank))

            first = state[prefix + '.1.weight']
            previous_side = 64
            layers = [layer('Add coordinates', source, shape(first.shape[1], 64),
                            note=f'Append normalized {position} coordinates, then move channels first.')]
            for i, side in enumerate(sizes):
                key = f'{prefix}.{2 * i + 1}'
                weight = state[key + '.weight']
                target_shape = shape(weight.shape[0], side)
                layers.append(layer(f'Conv + ReLU at {side}', shape(weight.shape[1], previous_side), target_shape,
                                    key, note=f'Overlapping kernel, stride {previous_side // side}, padding 1.'))
                previous_side = side
            if rank == 2:
                for index in (7, 9):
                    key = f'{prefix}.{index}'
                    if key + '.view_head.weight' in state:
                        view_channels = state[key + '.view_head.weight'].shape[0]
                        view_shape = f'{view_channels} × 16 × 16'
                        layers.append(layer(f'Generate {view_channels//4} RGBA views', target_shape, view_shape,
                                            key + '.view_head', note='Predict orthogonal camera views with a sigmoid output.'))
                        if key + '.global_down.weight' in state:
                            layers.append(layer('Global source context', target_shape, '128 global features', key+'.global_down',
                                                note='Mix the complete source feature grid to predict orthogonal views.'))
                            layers.append(layer('Global view residual', '128 global features', view_shape, key+'.global_up',
                                                note='Add the global view logits to the local predictions.'))
                        layers.append(layer('Multiview feature feedback', view_shape, target_shape,
                                            key + '.feedback', note='Add a learned residual to the original image features before latent projection.'))
            layers.append(layer('Flatten feature grid', target_shape, target))
            return ''.join(layers)

        if funnel:
            rgb_vector = f'Image feature vector ({image_hidden:,})'
            voxel_vector = f'Voxel feature vector ({field_hidden:,})'
            image_sizes = (64, 32, 16, 16) if 'image_encoder.0.7.weight' in state else (64, 32, 16)
            image_input = convolution_layers('image_encoder.0', rgb, 2, 'XY', rgb_vector, image_sizes)
            voxel_input = convolution_layers('field_stem', grid, 3, 'XYZ', voxel_vector, (64, 32, 16) if grouped else (64, 32, 16, 8))
        else:
            rgb_vector, voxel_vector = 'Image feature vector (12,288)', 'Voxel feature vector (61,440)'
            image_input = convolution_layers('image_encoder.0', rgb, 2, 'XY', rgb_vector, (32, 16))
            voxel_input = convolution_layers('field_stem', grid, 3, 'XYZ', voxel_vector, (32, 16))
    elif fourier:
        position = json.loads(Path(__file__).with_name('position_features_124.json').read_text())
        periods = ', '.join(map(str, position['periods']))
        sampling = f'Periods in grid cells are {periods}. Sample each axis at index + {position["offset"]}.'
        image_input = ''.join((
            layer('RGB and XY Fourier features', rgb, 'Position-conditioned pixels (64 × 64 × 16)',
                  'image_encoder.0.mixer.0', note='Center the RGB input and append sine/cosine pairs for both axes. '
                  + sampling),
            layer('Residual pixel features', 'Position-conditioned pixels (64 × 64 × 16)', rgb_vector,
                  'image_encoder.0.mixer.2', note='Add learned per-pixel details to centered RGB and flatten.'),
        ))
        voxel_input = ''.join((
            layer('Project with depth Fourier features', grid, 'Position-conditioned plane features (3 × 64 × 64 × 16)',
                  'field_position.0', note='Combine the usual projection summaries with plane coordinates and '
                  'opacity-weighted sine/cosine depth moments. ' + sampling),
            layer('Residual plane features', 'Position-conditioned plane features (3 × 64 × 64 × 16)', voxel_vector,
                  'field_position.2', note='Add learned details to the five projection channels and flatten.'),
        ))

    if funnel:
        image_label = (f'{image_groups} global channel groups, each {image_hidden//image_groups:,} → {latent//image_groups:,}'
                       if image_groups > 1 else 'Linear')
        image_encoder = image_input + layer(image_label, rgb_vector, f'Raw image code ({latent:,})', image_code_key)
        image_encoder += layer('LayerNorm', f'Raw image code ({latent:,})', code, 'image_encoder.2', normalization=True)
        if 'image_encoder.3.down.weight' in state:
            rank = state['image_encoder.3.down.weight'].shape[0]
            image_encoder += layer('Global latent correction · Linear + ReLU', code, f'{rank:,} correction features',
                                   'image_encoder.3.down')
            image_encoder += layer('Linear + residual', f'{rank:,} correction features', code, 'image_encoder.3.up',
                                   note='Add the global correction to the normalized image code.')
        for index in (3, 4):
            key = f'image_encoder.{index}'
            if key + '.denoise_down.weight' in state:
                width = state[key + '.denoise_down.weight'].shape[0]
                image_encoder += layer('Latent denoising · Linear + ReLU', code, f'{width:,} correction features', key+'.denoise_down')
                image_encoder += layer('Shared residual update × 2', f'{width:,} correction features', code, key+'.denoise_up',
                                       note='Apply two identical learned denoising steps to the image code.')
        voxel_encoder = voxel_input + layer(f'{field_groups} global channel groups, each {field_hidden//field_groups:,} → {latent//field_groups:,}' if grouped else 'Linear', voxel_vector, f'Raw field code ({latent:,})', field_code_key)
        voxel_encoder += layer('LayerNorm', f'Raw field code ({latent:,})', code, 'field_encoder.1', normalization=True)
        plane_decoder = '' if volume else ''.join((
            layer('Linear + ReLU', code, f'Decoder features ({plane_hidden:,})', 'planes.0'),
            layer('Reshape', f'Decoder features ({plane_hidden:,})', '64 × 16 × 16'),
            layer('Upsample + Conv + ReLU', '64 × 16 × 16', '32 × 32 × 32', 'planes.4',
                  note='Bilinear 2× interpolation followed by an overlapping 3 × 3 convolution.'),
            layer('Upsample + Conv', '32 × 32 × 32', '24 × 64 × 64', 'planes.7',
                  note='Bilinear 2× interpolation followed by an overlapping 3 × 3 convolution.'),
            layer('Rearrange channels into planes', '24 × 64 × 64', planes),
        ))
    else:
        image_encoder = ''.join((
            image_input,
            layer('Linear + ReLU', rgb_vector, f'Image features ({image_hidden:,})', 'image_encoder.1'),
            layer('Linear', f'Image features ({image_hidden:,})', f'Raw image code ({latent:,})', image_code_key),
            layer('LayerNorm', f'Raw image code ({latent:,})', code, 'image_encoder.4', normalization=True),
        ))
        voxel_encoder = ''.join((
            voxel_input,
            layer('Linear + ReLU', voxel_vector, f'Field features ({field_hidden:,})', 'field_encoder.0'),
            layer('Linear', f'Field features ({field_hidden:,})', f'Raw field code ({latent:,})', field_code_key),
            layer('LayerNorm', f'Raw field code ({latent:,})', code, 'field_encoder.3', normalization=True),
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

    if volume:
        seed_side = 8 if 'planes.7.weight' in state else 16
        seed_channels = plane_hidden//seed_side**3
        decoder_label = (f'{decoder_groups} global channel groups, each {latent//decoder_groups:,} → {plane_hidden//decoder_groups:,} + ReLU'
                         if decoder_groups > 1 else 'Linear + ReLU')
        transitions = [('planes.3',seed_side,seed_channels)]
        if seed_side == 8:
            transitions.extend([('planes.5',16,32),('planes.7',32,16)])
        else:
            transitions.append(('planes.5',32,16))
        layers = [
            layer(decoder_label, code, f'Decoder features ({plane_hidden:,})', 'planes.0'),
            layer('Reshape', f'Decoder features ({plane_hidden:,})', f'{seed_channels} × {seed_side}³'),
        ]
        for key, side, channels in transitions:
            output_channels=state[key+'.weight'].shape[1]
            layers.append(layer('Transposed Conv3d + ReLU' if side<32 else 'Transposed Conv3d',
                                f'{channels} × {side}³', f'{output_channels} × {side*2}³',key))
        plane_decoder = ''.join(layers)
        rgba_head = ''.join((
            layer('Move channels last', '8 × 64³', voxel_features),
            layer('Linear + ReLU', voxel_features, f'64³ × {voxel_hidden}', 'rgba.0'),
            layer('Linear + sigmoid', f'64³ × {voxel_hidden}', grid, 'rgba.2'),
        ))

    if split:
        plane_decoder += ''.join((
            layer('RGB transposed convolution + ReLU', 'Shared 64 × 16 × 16', '32 × 32 × 32', 'color_planes.0',
                  note='Parallel to the bilinear opacity path. Both RGB kernels are 4 × 4 with stride 2 and padding 1.'),
            layer('RGB transposed convolution', '32 × 32 × 32', '24 × 64 × 64', 'color_planes.2'),
            layer('Rearrange RGB channels into planes', '24 × 64 × 64', planes),
        ))
        rgba_head = ''.join((
            layer('Sum opacity planes', planes, voxel_features),
            layer('Opacity linear + ReLU', voxel_features, '64³ × 48', 'rgba.0'),
            layer('Opacity linear + sigmoid', '64³ × 48', '64³ × 1', 'rgba.2'),
            layer('Sum RGB planes', planes, voxel_features),
            layer('RGB linear + ReLU', voxel_features, '64³ × 48', 'rgb.0'),
            layer('RGB linear + sigmoid', '64³ × 48', '64³ × 3', 'rgb.2'),
            layer('Combine RGB and opacity', '64³ × (3 + 1)', grid),
        ))

    reference = ''.join((
        group('rgb', 'RGB input', layer('RGB input', None, rgb)),
        group('voxels', 'Voxel input', layer('Voxel input', None, grid,
              note='The preview is an isometric render of the full target voxel grid.')),
        group('image', 'Image encoder', image_encoder),
        group('field', 'Voxel encoder', voxel_encoder),
        group('latent', 'Latent code', layer('Shared code format', None, code,
              note='Either encoder supplies its own code to the same decoder. During image training, '
                   'the image encoder learns to predict the voxel encoder’s code.')),
        group('planes', 'Volumetric decoder' if volume else 'Plane decoder', plane_decoder),
        group('rgba', 'RGBA head', rgba_head),
        group('output', 'Decoded field',
              (layer('Lift pre-latent generated views into the voxel grid', 'Decoded RGBA and lifted views', grid,
                     'pre_view_voxel.field_up', note='Predict a bounded occupancy and RGB correction from the generated orthogonal views.')
               if 'pre_view_voxel.field_up.weight' in state else '')
              + (layer('Generate orthogonal views from latent', code, '12 × 16 × 16', 'latent_view_feedback.view_up',
                     note='Generate three RGBA views from the latent and project them into the decoded voxel grid.')
               + layer('Multiview voxel feedback', 'Decoded RGBA and lifted views', grid, 'latent_view_feedback.field_up',
                       note='Bounded residual correction in voxel RGBA logits.')
               if 'latent_view_feedback.view_up.weight' in state else '')
              + (layer('Projected source RGB feedback', 'Decoded RGBA, source RGB and depth', f'{state["image_feedback.down.weight"].shape[0]} correction features',
                       'image_feedback.down', note=('The image route samples original RGB and the rendered RGB/opacity residual at each voxel projection.'
                             if state['image_feedback.down.weight'].shape[1] == 13 else
                             'The image route samples original RGB at each voxel projection.'))
                 + layer('Bounded voxel correction', f'{state["image_feedback.down.weight"].shape[0]} correction features', grid, 'image_feedback.up',
                         note='Apply a bounded residual to the decoded RGB and opacity logits.')
                 if 'image_feedback.down.weight' in state else '')
              + (layer('Opacity-weighted local denoising', grid, grid,
                       note='Blend each voxel with its 3 × 3 × 3 neighborhood using opacity-weighted RGB.')
                 if 'image_denoise.strength' in state else '')
              + layer('Decoded field', None, grid,
                      note='The preview shows the saved isometric reconstruction for the selected route.')),

    ))

    graph = ''.join((
        node('rgb', 'RGB input', '64 × 64 × 3', preview('rgb')),
        node('voxels', 'Voxel input', '64³ × 4', preview('voxels')),
        node('image', 'Image encoder', f'{image_hidden:,} → {latent:,}' if funnel else f'12,288 → {image_hidden:,} → {latent:,}'),
        node('field', 'Voxel encoder', f'{field_hidden:,} → {latent:,}' if funnel else f'61,440 → {field_hidden:,} → {latent:,}'),
        node('latent', 'Latent code', f'{latent:,} values', '<span class="arch-vector" aria-hidden="true"></span>'),
        node('planes', 'Volumetric decoder' if volume else 'Plane decoder', '8 × 64³' if volume else '2 × 3 × 64² × 8' if split else f'3 × 64² × {features}',
             '' if volume else '<span class="arch-planes" aria-hidden="true"><i>XY</i><i>XZ</i><i>YZ</i></span>'),
        node('rgba', 'RGB and opacity heads' if split else 'RGBA head', '8 → 48 → 3 and 8 → 48 → 1' if split else f'{features} → {voxel_hidden} → 4 per voxel'),
        node('output', 'Decoded field', '64³ × 4', preview('output'), '<small data-output-route>From RGB</small>'),
    ))
    parameters = sum(tensor.numel() for tensor in state.values())
    return explorer_html(graph, reference, samples, parameters)


def group(stage, title, layers):
    return f'<section data-stage="{stage}"><h3>{title}</h3>{layers}</section>'


def node(stage, title, dimensions, visual='', caption=''):
    return (f'<button class="arch-node" type="button" data-node="{stage}" aria-pressed="false">'
            f'{visual}<strong>{title}</strong><span class="arch-shape">{dimensions}</span>{caption}</button>')


def preview(stage):
    return f'<img data-preview="{stage}" alt="">'


def explorer_html(graph, reference, samples, parameters):
    options = ''.join(f'<option value="{i}" data-file="{escape(sample["file"])}">{escape(sample["name"])}</option>'
                      for i, sample in enumerate(samples))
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


def attention_architecture_html(out, state, samples):
    """Visualize the full-resolution cross-attention encoder and decoder."""
    folder = out / 'architecture'
    folder.mkdir(exist_ok=True)
    suffix = Path(samples[0]['file']).suffix
    Image.fromarray(colorize(np.linspace(-1, 1, 128)[None, :], 1)).save(folder / f'scale{suffix}', lossless=True, exact=True)
    token_count, width = state['field_encoder.0.queries'].shape
    latent = token_count * width
    token_shape = f'{token_count} × {width}'
    vector = f'{latent:,} values'
    position = json.loads(Path(__file__).with_name('position_features_124.json').read_text())
    position_note = ('Sine/cosine pairs use periods of '
                     + ', '.join(map(str, position['periods'])) + f' cells and offset {position["offset"]}.')

    def layer(title, source, target, key=None, note=''):
        dimensions = (f'<dl><div><dt>Input</dt><dd>{source}</dd></div>'
                      f'<div><dt>Output</dt><dd>{target}</dd></div></dl>') if source else f'<p>{target}</p>'
        details = f'<p>{note}</p>' if note else ''
        weight_map = ''
        if key:
            weight = state[key]
            bias = state.get(key.removesuffix('.weight') + '.bias') if key.endswith('.weight') else None
            count = weight.numel() + (bias.numel() if bias is not None else 0)
            if weight.ndim == 1:
                panels = [weight.view(-1, 64)]
                if bias is not None:
                    panels.append(bias.view(-1, 64))
                label = 'Scale / shift in code index order'
            elif weight.ndim == 2:
                panels = [sample_matrix(weight)]
                label = 'Rows are outputs, columns are inputs (evenly sampled when large)'
            else:
                kernels = weight[0]
                if weight.ndim == 5:
                    kernels = kernels[..., kernels.shape[-1] // 2]
                panels = kernels.unbind(0)
                label = 'Output channel 0, one kernel tile per input channel'
            filename = key.replace('.', '-') + suffix
            limits = write_map(folder / filename, panels)
            shape = ' × '.join(f'{x:,}' for x in weight.shape)
            details += f'<p>{count:,} parameters</p>'
            weight_map = (f'<figure class="arch-weights"><a href="architecture/{filename}">'
                          f'<img src="architecture/{filename}" alt="Weights for {key}" loading="lazy"></a>'
                          f'<figcaption><code>{key}</code> · {shape}<br>{label}<br>'
                          f'<span class="arch-scale">− <img src="architecture/scale{suffix}" alt=""> +</span> '
                          f'Color limits {limits}</figcaption></figure>')
        return (f'<article class="arch-layer"><div class="arch-layer-meta"><h4>{title}</h4>'
                f'{dimensions}{details}</div>{weight_map}</article>')

    def encoder_layers(prefix, rank, channels):
        source_grid = f'64^{rank} × {channels}'
        grid = f'64^{rank}'
        positions_count = 10 * rank
        feature_grid = f'{grid} × {channels + 8}'
        projected = f'{grid} × {width}'
        readout = prefix + '.0'
        hidden = state[prefix + '.1.weight'].shape[0]
        return ''.join((
            layer('Convolution + GELU', source_grid, f'{grid} × 8', readout + '.local.0.weight',
                  'Stride 1 with padding preserves every spatial position.'),
            layer('Convolution + GELU', f'{grid} × 8', f'{grid} × 8', readout + '.local.2.weight'),
            layer('Keys', feature_grid, projected, readout + '.key.weight',
                  'Concatenate the original pixel or voxel with the convolution features.'),
            layer('Key positions', f'{grid} × {positions_count}', projected, readout + '.key_position.weight',
                  position_note),
            layer('Values', feature_grid, projected, readout + '.value.weight'),
            layer('Value positions', f'{grid} × {positions_count}', projected, readout + '.value_position.weight'),
            layer('Global cross-attention', projected, token_shape, readout + '.queries',
                  'The learned query bank attends to every spatial position with four heads.'),
            layer('Flatten latent tokens', token_shape, vector),
            layer('Linear + GELU', vector, f'{hidden:,} values', prefix + '.1.weight'),
            layer('Linear', f'{hidden:,} values', vector, prefix + '.3.weight'),
            layer('LayerNorm', vector, vector, prefix + '.4.weight'),
        ))

    mixed = state['decoder.mixer.0.weight'].shape[0]
    grid = '64³'
    rgb = '64² × 3'
    rgba = '64³ × 4'
    voxel_features = f'{grid} × {width}'
    decoder = ''.join((
        layer('Linear + GELU', vector, f'{mixed:,} values', 'decoder.mixer.0.weight'),
        layer('Linear + residual', f'{mixed:,} values', vector, 'decoder.mixer.2.weight'),
        layer('Reshape latent tokens', vector, token_shape),
        layer('Position queries + GELU', f'{grid} × 30', voxel_features, 'decoder.query.0.weight', position_note),
        layer('Position queries', voxel_features, voxel_features, 'decoder.query.2.weight'),
        layer('Latent keys', token_shape, token_shape, 'decoder.key.weight'),
        layer('Latent values', token_shape, token_shape, 'decoder.value.weight'),
        layer('Global cross-attention', f'{grid} queries into {token_count} latent tokens', voxel_features,
              note='Four attention heads independently query the same latent tokens at every voxel coordinate.'),
    ))
    head = ''.join((
        layer('Linear + GELU', voxel_features, voxel_features, 'decoder.rgba.0.weight'),
        layer('Linear + sigmoid', voxel_features, rgba, 'decoder.rgba.2.weight'),
    ))
    reference = ''.join((
        group('rgb', 'RGB input', layer('RGB input', None, rgb)),
        group('voxels', 'Voxel input', layer('Voxel input', None, rgba)),
        group('image', 'Image encoder', encoder_layers('image_encoder', 2, 3)),
        group('field', 'Voxel encoder', encoder_layers('field_encoder', 3, 4)),
        group('latent', 'Latent code', layer('Normalized global code', None, token_shape)),
        group('planes', 'Voxel attention', decoder),
        group('rgba', 'RGBA head', head),
        group('output', 'Decoded field', layer('Decoded field', None, rgba)),
    ))
    graph = ''.join((
        node('rgb', 'RGB input', rgb, preview('rgb')),
        node('voxels', 'Voxel input', rgba, preview('voxels')),
        node('image', 'Image encoder', f'64² → {token_count} tokens'),
        node('field', 'Voxel encoder', f'64³ → {token_count} tokens'),
        node('latent', 'Latent code', token_shape, '<span class="arch-vector" aria-hidden="true"></span>'),
        node('planes', 'Voxel attention', f'{token_count} → 64³'),
        node('rgba', 'RGB and opacity heads' if split else 'RGBA head', '8 → 48 → 3 and 8 → 48 → 1' if split else f'{width} → 4 per voxel'),
        node('output', 'Decoded field', rgba, preview('output'), '<small data-output-route>From RGB</small>'),
    ))
    return explorer_html(graph, reference, samples, sum(t.numel() for t in state.values()))
