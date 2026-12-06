"""Inspectable model structure and exact tensor-storage sizes for the learned models."""
from dataclasses import asdict
from pathlib import Path
import json
import torch
from .core import Cycle, DirectField, STAGES


STAGE_LABELS = {
    'text_to_image': 'Text embedding → image',
    'image_to_multiview': 'Image → six views',
    'multiview_to_field': 'Six views → radiance field',
    'field_to_image': 'Radiance field → image (learned decoder)',
    'image_to_text': 'Image → text embedding',
}


def model_size(model):
    parameters = list(model.parameters())
    buffers = list(model.buffers())
    return dict(parameters=sum(p.numel() for p in parameters),
                trainable_parameters=sum(p.numel() for p in parameters if p.requires_grad),
                parameter_bytes=sum(p.numel()*p.element_size() for p in parameters),
                buffer_bytes=sum(b.numel()*b.element_size() for b in buffers))


def _describe_model(config):
    with torch.random.fork_rng(devices=[]):
        cycle, direct = Cycle(config), DirectField(config)
    sizes = {name: model_size(cycle.stages[name]) for name in STAGES}
    report = dict(config=asdict(config), stages=sizes, cycle=model_size(cycle),
                  coordinate_text_to_field=model_size(direct))
    rows = []
    for name, input_shape, output_shape in zip(STAGES, config.shapes(), config.shapes()[1:]):
        size = sizes[name]
        rows.append(f"| {STAGE_LABELS[name]} | `{input_shape}` → `{output_shape}` | "
                    f"{config.for_stage(name).width} | "
                    f"{size['parameters']:,} | {size['parameter_bytes']/2**20:.3f} MiB |")
    lines = ['# Radiance cycle v2: model details and size', '',
             'Generated from `radiance_cycle.core.Cycle` and `DirectField` with the notebook configuration. '
             'Object count changes batch size, not model size; the counts apply to every dataset using this configuration.', '',
             '```json', json.dumps(asdict(config), indent=2), '```', '',
             '## Five trainable stages', '',
             'Text embedding → image → six views → radiance field → image → text embedding. '
             'Each stage has its own weights. Tensor shapes below omit batch dimension.', '',
             '| Stage | Input → output | Width | Parameters | FP32 weights |',
             '|---|---|---:|---:|---:|', *rows, '',
             f"**Full chain: {report['cycle']['parameters']:,} trainable parameters, "
             f"{report['cycle']['parameter_bytes']/2**20:.3f} MiB of FP32 weights.**", '',
             f'Each stage flattens and zero-pads its input into {config.tokens} contiguous chunks, projects each chunk to its stage width, '
             f'and adds a learned position embedding. {config.blocks} blocks each apply {config.heads}-head self-attention and a '
             f'GELU MLP with a hidden layer twice as wide as its inputs, with scaled residual additions. A learned {config.tokens} → {config.tokens} token mix and an output '
             'projection produce the next tensor. The first four stages use sigmoid outputs; image→embedding is unbounded. '
             'There are no normalization layers or text/object-identity bypasses in these trainable stages. '
             'Chunks are contiguous flattened tensor segments, not a spatial patch grid.', '',
             '```text', str(cycle), '```', '',
             '## Separate coordinate + text → radiance-field baseline', '',
             f"**{report['coordinate_text_to_field']['parameters']:,} trainable parameters, "
             f"{report['coordinate_text_to_field']['parameter_bytes']/2**20:.3f} MiB of FP32 weights**, plus "
             f"{report['coordinate_text_to_field']['buffer_bytes']} bytes of fixed frequency buffers.", '',
             'XYZ produces three coordinate tokens using the raw coordinate and sine/cosine features at four '
             f'frequencies (9 features per axis). A 9 → {config.width} projection and {config.heads}-head attention yield {3*config.width} flattened '
             f'features. The text embedding has a separate {config.text_dim} → {config.width} projection. Three GELU hidden layers use '
             f'128 units each, concatenating the {config.width}-value text condition at every layer. A final {128+config.width} → 4 sigmoid '
             'output predicts RGB and opacity. This model is a comparator; its weights do not initialize any of the five stages.', '',
             '```text', str(direct), '```', '',
             '## What the sizes include', '',
             'MiB means 1,048,576 bytes. Counts use actual parameter tensors and their dtypes; current weights are FP32. '
             f'The frozen text encoder is external to these counts and is used only to prepare {config.text_dim}-value teacher embeddings (MiniLM in this notebook). '
             'The physical volume renderer has no trainable parameters. Adam training additionally stores gradients and two '
             'moment tensors, approximately four times the parameter storage in total, before activations, targets, '
             'attention workspaces, and framework overhead. Serialized checkpoints include metadata and may include optimizer '
             'state; their file sizes are not the raw weight-storage figures above.', '']
    return report, lines


def write_model_report(config, destination, comparison_config=None):
    """Keep reference and optional wider-model details in one existing report."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    report, lines = _describe_model(config)
    if comparison_config is not None:
        comparison, extra = _describe_model(comparison_config)
        report['comparison'] = comparison
        lines[4:4] = [f'## Reference model (width {config.width})', '']
        lines.extend(['', f'## Comparison model (width {comparison_config.width})', '', *extra[4:]])
    destination.write_text('\n'.join(lines))
    destination.with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n')
    # Keep the linked page beside the source notebook; export rewrites its relative link.
    import nbformat
    from nbconvert import HTMLExporter
    cell = nbformat.v4.new_markdown_cell(destination.read_text(), id='model-details')
    page = nbformat.v4.new_notebook(cells=[cell])
    html, _ = HTMLExporter(exclude_input_prompt=True, exclude_output_prompt=True).from_notebook_node(page)
    destination.with_suffix('.html').write_text(html)
    return report
