"""Render experiment pages from saved metrics and preview images."""
from html import escape
import json

REPORT_NAME = 'standard_report_format.html'

STYLE = """
body { background: #f1f1f1; }
.content { max-width: 1024px; margin-inline: auto; }
article + article { margin-top: 2em; }
figure { min-width: 0; margin: 0; }
.tiles { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .5em; }
.tiles.image { grid-template-columns: minmax(0, .55fr) repeat(2, minmax(0, 1fr)); }
.frame { aspect-ratio: 1; overflow: hidden; }
.frame img { display: block; width: calc(100% * var(--tiles)); height: auto;
  transform: translateX(calc(-100% * var(--tile) / var(--tiles))); }
.table { overflow-x: auto; }
th, td { padding-right: 1em; text-align: left; }
@media (max-width: 680px) {
  .tiles.image { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .tiles.image figure:first-child { grid-column: 1 / -1; max-width: 10rem; }
}
"""

CAMERA_SCRIPT = """
const picker = document.querySelector('#camera');
picker.addEventListener('change', () => {
  const offset = 2 * (Number(picker.value) - 1);
  for (const tile of document.querySelectorAll('[data-camera-tile]')) {
    tile.style.setProperty('--tile', Number(tile.dataset.cameraTile) + offset);
  }
});
"""


def tile(filename, title, count, index, camera=False):
    position = f' data-camera-tile="{index}"' if camera else ''
    return (
        f'<figure><figcaption>{escape(title)}</figcaption>'
        f'<div class="frame" style="--tiles:{count};--tile:{index}"{position}>'
        f'<img loading="lazy" decoding="async" src="{escape(filename)}" alt="{escape(title)}">'
        '</div></figure>'
    )


def metric_table(headers, rows):
    headings = ''.join(f'<th scope="col">{escape(label)}</th>' for label in headers)
    cells = ''.join('<tr>' + ''.join(f'<td>{escape(str(value))}</td>' for value in row)
                    + '</tr>' for row in rows)
    return f'<div class="table"><table><thead><tr>{headings}</tr></thead><tbody>{cells}</tbody></table></div>'


def document(title, intro, body):
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>{escape(title)}</title><style>{STYLE}</style></head><body>'
        f'<div class="content"><header><h1>{escape(title)}</h1>{intro}</header>{body}</div></body></html>\n'
    )


def voxel_page(output, scores, hashes=()):
    keys = ('opacity_iou_at_0_5', 'alpha_weighted_rgb_rmse', 'opacity_mae', 'loss')
    history = [scores['initial_validation'], *(row['validation'] for row in scores['epochs'])]
    labels = ('Epoch', 'Occupancy IoU', 'RGB RMSE', 'Opacity MAE', 'Loss')
    if 'sdf_mae_voxels' in history[0]:
        keys += ('sdf_mae_voxels',)
        labels += ('SDF MAE (voxels)',)
    metrics = metric_table(labels,
                           [(epoch, *(f'{values[key]:.5f}' for key in keys))
                            for epoch, values in enumerate(history)])
    previews = []
    for index, path in enumerate(sorted(output.glob('validation-*.png'))):
        label = hashes[index][:12] if index < len(hashes) else path.stem
        previews.append(f'<article><h3>{escape(label)}</h3><div class="tiles">'
                        + tile(path.name, 'Target', 2, 0)
                        + tile(path.name, 'Reconstruction', 2, 1) + '</div></article>')
    intro = (f'<p>{scores["train_objects"]} training objects · '
             f'{scores["validation_objects"]} held-out objects</p>')
    return document(f'{output.name} · Voxel autoencoder', intro,
                    '<h2>Held-out reconstructions</h2>' + ''.join(previews)
                    + '<h2>Validation by epoch</h2><div>' + metrics + '</div>')


def image_page(output, scores):
    cohorts = scores['image_to_3d']
    overview = metric_table(('Cohort', 'Silhouette IoU', 'Wrong-source IoU', 'RGB RMSE', 'Area ratio'),
                            [(label.capitalize(), f'{group["silhouette_iou"]:.3f}',
                              f'{group["wrong_source_iou"]:.3f}', f'{group["foreground_rgb_rmse"]:.3f}',
                              f'{group["silhouette_area_ratio"]:.2f}×')
                             for label, group in cohorts.items()])
    if all('corrected' in group for group in cohorts.values()):
        overview += '<p>Mean RGB change between occupied neighbors, in 8-bit color units.</p>'
        overview += metric_table(
            ('Cohort', 'Grid', 'At patch seam', 'One voxel away'),
            [(label.capitalize(), source.capitalize(), f'{group[source]["boundary"]:.2f}',
              f'{group[source]["adjacent"]:.2f}')
             for label, group in cohorts.items() for source in ('target', 'original', 'corrected')])
    grid_label = 'RGBA'
    if 'sdf' in scores:
        grid_label = 'RGBA + SDF'
        overview += ('<p>Previews render the RGBA channels. Each download also contains the signed '
                     'distance in voxel units, negative inside. The table compares the predicted '
                     'zero level set with the filled target occupancy.</p>')
        overview += metric_table(
            ('Cohort', 'SDF MAE (voxels)', 'SDF occupancy IoU', 'Alpha occupancy IoU'),
            [(label.capitalize(), f'{values["mae"]:.3f}', f'{values["iou"]:.3f}', f'{values["alpha_iou"]:.3f}')
             for label, values in scores['sdf'].items()])
    panels = []
    for label, group in cohorts.items():
        panels.append(f'<section id="{escape(label)}"><h2>'
                      f'{escape(label.capitalize())} objects ({len(group["objects"])})</h2>')
        for row in group['objects']:
            key = escape(row['source_sha256'])
            filename = row['source_sha256'] + '.png'
            panels.append(
                f'<article><h3>{escape(row["name"])}</h3>'
                f'<p>Silhouette IoU {row["silhouette_iou"]:.3f} · RGB RMSE {row["foreground_rgb_rmse"]:.3f}'
                f' · <a href="{key}.npz" download>Download {grid_label} grid</a></p><div class="tiles image">'
                + tile(filename, 'Input image', 7, 0)
                + tile(filename, 'Mesh reference', 7, 1, camera=True)
                + tile(filename, 'Prediction', 7, 2, camera=True)
                + '</div></article>')
        panels.append('</section>')
    intro = ('<p>One input image produces a 64³ RGBA grid. Pick a camera to compare the reference '
             'and predicted novel views across all objects.</p>'
             '<nav><a href="#unknown">Held-out objects</a> · <a href="#known">Known objects</a></nav>')
    controls = ('<p><label for="camera">Novel view</label><select id="camera">'
                '<option value="1">View 1</option><option value="2">View 2</option>'
                '<option value="3">View 3</option></select></p>')
    body = ('<div>' + overview
            + '<p>Silhouette IoU uses opacity ≥ 0.5. The wrong-source control pairs each mesh with '
              'the next prediction in its cohort.</p></div>'
            + controls + ''.join(panels) + f'<script>{CAMERA_SCRIPT}</script>')
    return document(f'{output.name} · Image to 3D', intro, body)


def write_report(output, scores=None, hashes=()):
    if scores is None:
        scores = json.loads((output / 'scores.json').read_text())
        if 'image_to_3d' not in scores and not hashes:
            recipe = json.loads((output / 'recipe.json').read_text())
            hashes = recipe['validation_mesh_hashes']
    page = image_page(output, scores) if 'image_to_3d' in scores else voxel_page(output, scores, hashes)
    path = output / REPORT_NAME
    pending = path.with_suffix('.pending')
    pending.write_text(page, encoding='utf-8')
    pending.replace(path)
    return path
