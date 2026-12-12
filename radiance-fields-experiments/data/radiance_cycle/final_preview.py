"""Render a labeled comparison of every stage of the radiance cycle."""

from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import fill
from urllib.parse import quote

import matplotlib.pyplot as plt
from PIL import Image
import torch
from torch.nn.functional import normalize

from .core import render_field, six_views
from .reporting import unseen_field_rows


REPORT_SUBJECT_LIMIT = 20


def report_subject_rows(specs):
    first_row = {}
    for index, spec in enumerate(specs):
        subject = spec.get('source_object') or spec['name']
        first_row.setdefault(subject.casefold(), index)
    rows = list(first_row.values())
    if len(rows) <= REPORT_SUBJECT_LIMIT:
        return rows
    return [rows[round(position * (len(rows) - 1) / (REPORT_SUBJECT_LIMIT - 1))]
            for position in range(REPORT_SUBJECT_LIMIT)]


def _shape(tensor):
    return " × ".join(map(str, tensor.shape[1:]))


@torch.no_grad()
def final_preview(model, data, path, *, dpi=120, rows=None):
    model.eval()
    rows = report_subject_rows(data['specs']) if rows is None else rows
    batch_text = data['text'][rows]
    batches = [model(text) for text in batch_text.split(8)]
    outputs = {name: torch.cat([batch[name] for batch in batches]) for name in batches[0]}
    del batches
    predicted_field = outputs[model.field_key]
    physical = torch.cat([
        render_field(batch, side=model.config.image_side)
        for batch in predicted_field.split(8)
    ])
    similarities = normalize(outputs["image_to_text"]) @ normalize(data["text"]).T
    scores, matches = similarities.max(dim=1)

    views = outputs.get('image_to_multiview')
    view_title = 'Image → six views'
    if views is None:
        views = torch.cat([six_views(batch, model.config.image_side) for batch in predicted_field.split(4)])
        view_title = 'Six renders from the field'
    image_columns = [
        ("Mesh target", data["image"][rows]),
        ("Text → image", outputs["text_to_image"]),
        ("Six mesh views", data["multiview"][rows]),
        (view_title, views),
        ("Physical render", physical),
        ("Learned reconstruction", outputs["field_to_image"]),
    ]
    headers = [
        f"Source description\nMiniLM embedding · {_shape(data['text'])}",
        *(f"{title}\n{_shape(tensor)}" for title, tensor in image_columns),
        f"Retrieved description\nOutput embedding · {_shape(outputs['image_to_text'])}",
    ]
    headers[5] += f"\nField · {_shape(predicted_field)}"

    all_specs = data["specs"]
    specs = [all_specs[index] for index in rows]
    fig, axes = plt.subplots(
        len(specs), len(headers), figsize=(22, 1.95 * len(specs) + 1.2),
        width_ratios=[1.65, 1, 1, 1.2, 1.2, 1.15, 1.1, 1.65], squeeze=False,
    )
    fig.suptitle("Radiance cycle · source text to retrieved text", fontsize=20, y=0.997)
    for axis, title in zip(axes[0], headers):
        axis.set_title(title, fontsize=11, fontweight="bold", pad=10)

    for i, (row, spec) in enumerate(zip(axes, specs)):
        for axis in row:
            axis.axis("off")
        row[0].text(
            0, 0.5, f"{spec['name']}\n\n{fill(spec['description'], 31)}",
            va="center", fontsize=10, transform=row[0].transAxes,
        )
        for axis, (_, tensor) in zip(row[1:-1], image_columns):
            axis.imshow(tensor[i].cpu().clamp(0, 1), origin="lower")
        match = all_specs[int(matches[i])]
        row[-1].text(
            0, 0.5,
            f"{match['name']} · cosine {float(scores[i]):.4f}\n\n{fill(match['description'], 31)}",
            va="center", fontsize=10, transform=row[-1].transAxes,
        )

    fig.subplots_adjust(left=0.025, right=0.985, top=0.962, bottom=0.01,
                        hspace=0.16, wspace=0.14)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def standard_report_format(model, data, output, *, title="Radiance cycle · Full pipeline results"):
    """Write the Experiment 30-style HTML report and its lossless WebP table."""
    output = Path(output)
    if output.suffix.lower() != ".html":
        raise ValueError("The report output must have an .html extension")
    count = len(data["specs"])
    if not count:
        raise ValueError("The report requires at least one training entry")
    if any(len(data[key]) != count for key in ("text", "image", "multiview")):
        raise ValueError("The report dataset must have one target per training entry")

    output.parent.mkdir(parents=True, exist_ok=True)
    figure_path = output.with_suffix(".webp")
    rows = report_subject_rows(data['specs'])
    with TemporaryDirectory(prefix='.pipeline-preview-', dir=output.parent) as temporary:
        staging = Path(temporary)
        inputs = dict(data, text=data["text"].to(next(model.parameters()).device))
        was_training = model.training
        png = staging / 'preview.png'
        webp = staging / figure_path.name
        try:
            final_preview(model, inputs, png, dpi=120, rows=rows)
            with Image.open(png) as image:
                width, height = image.size
                image.save(webp, lossless=True, exact=True)
        finally:
            model.train(was_training)
        name = quote(figure_path.name)
        page = staging / "report.html"
        page.write_text(f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escape(title)}</title>
  <style>
    body {{ font: 1rem/1.5 system-ui, sans-serif; margin: 1.5rem; color-scheme: light dark; }}
    figure {{ margin: 1rem 0; overflow-x: auto; }}
    img {{ display: block; width: 100%; min-width: 70rem; height: auto; }}
  </style>
</head>
<body>
<main>
  <h1>{escape(title)}</h1>
  <p>Showing {len(rows)} distinct subjects from {count:,} training entries. Each row follows a source prompt through the mesh
     targets, generated image, six views, physical voxel render, learned reconstruction,
     and closest retrieved description.</p>
  <figure><img src="{name}" alt="Radiance pipeline comparison for {len(rows)} training subjects."
    width="{width}" height="{height}" loading="lazy" decoding="async"><figcaption>
    <a href="{name}">Open the full-resolution comparison</a></figcaption></figure>
{_unseen_field_section(output.parent)}
</main>
</body>
</html>
""", encoding="utf-8")
        webp.replace(figure_path)
        page.replace(output)
    return output


def _unseen_field_section(directory):
    rows = unseen_field_rows(directory)
    if not rows:
        return ''
    body = '\n'.join('<tr><th scope="row">' + escape(name) + '</th><td>' + '</td><td>'.join(values) + '</td></tr>'
                     for name, *values in rows)
    return f'''  <section id="unseen-fields" aria-labelledby="unseen-fields-title">
    <h2 id="unseen-fields-title">Unseen-object field reconstruction</h2>
    <p>Both models receive the same single image for each held-out mesh. RGB error and silhouette overlap use three novel views. Surface voxel IoU compares the predicted field and mesh-derived surface grid at an opacity threshold of 0.1.</p>
    <figure><img src="unseen-field-reconstruction.webp" loading="lazy" decoding="async" alt="Source images, reference mesh views, and field renders for every held-out object"></figure>
    <table>
      <thead><tr><th>Object</th><th>Foreground RGB error ↓</th><th>Silhouette overlap ↑</th><th>Surface voxel IoU ↑</th></tr></thead>
      <tbody>{body}</tbody>
    </table>
  </section>'''


def update_unseen_field_report(output):
    """Attach the completed unseen-field evaluation below an existing pipeline figure."""
    output = Path(output)
    page = output.read_text(encoding='utf-8')
    section = _unseen_field_section(output.parent)
    if not section or 'id="unseen-fields"' in page:
        return
    with TemporaryDirectory(prefix='.pipeline-preview-', dir=output.parent) as temporary:
        staged = Path(temporary) / output.name
        staged.write_text(page.replace('</main>', f'{section}\n</main>', 1), encoding='utf-8')
        staged.replace(output)
