"""Presentation labels keep measurement direction beside every displayed score."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory


METRICS = {
    f'{prefix}_{view}_psnr': (f'{source} {camera} PSNR', 'dB', 'Higher is better')
    for prefix, source in (('teacher', 'Teacher field'), ('direct', 'Coordinate/text field'),
                           ('cycle', 'Chain-predicted field'))
    for view, camera in (('iso', 'isometric'), ('novel_camera', 'novel-camera'),
                         ('foreground', 'novel-camera foreground'))
}
METRICS.update({
    'first_image_psnr': ('Text → image PSNR', 'dB', 'Higher is better'),
    'last_image_psnr': ('Learned final-image PSNR', 'dB', 'Higher is better'),
    'six_view_psnr': ('Image → six views PSNR', 'dB', 'Higher is better'),
    'embedding_mse': ('Embedding MSE', None, 'Lower is better'),
    'embedding_cosine': ('Embedding cosine', None, 'Higher is better'),
    'independent_image_to_text_cosine': ('Independent image → embedding cosine', None, 'Higher is better'),
    'independent_field_to_text_cosine': ('Independent field → embedding cosine', None, 'Higher is better'),
})


def metric_label(key):
    name, unit, direction = METRICS[key]
    return f'{name} ({unit}) ({direction})' if unit else f'{name} ({direction})'


def metric_title(key):
    titles = {'last_image_psnr': 'Learned final image',
              'cycle_foreground_psnr': 'Physical novel-camera foreground'}
    return titles[key]


def print_metrics(report):
    for name, measurements in report.items():
        print('\n' + name)
        for key, value in measurements.items():
            print(f'  {metric_label(key)}: {value:.6f}')


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2))


def unseen_field_rows(directory):
    """Present paired reference-view scores for unseen meshes and their mean."""
    directory = Path(directory)
    scores = directory / 'varied-angles-image-to-3d-scores.json'
    if not scores.is_file() or not (directory / 'unseen-field-reconstruction.webp').is_file():
        return []
    report = json.loads(scores.read_text())
    models = tuple(str(report[key]) for key in ('parent', 'experiment'))
    rows = [('Mean', report['summary']['unseen']), *report['objects']['unseen'].items()]
    return [(name, *(' → '.join(f"{results[model]['canonical'][metric]:.4f}" for model in models)
                     for metric in ('novel_rgb_rmse', 'novel_silhouette_iou', 'surface_voxel_iou')))
            for name, results in rows]


def save_prompt_set(data_root, prompts):
    """Save a shared prompt snapshot and return its path relative to the data root."""
    payload = json.dumps(prompts, indent=2).encode('utf-8')
    name = hashlib.sha256(payload).hexdigest() + '.json'
    reference = Path('prompt-sets') / name
    path = Path(data_root) / reference
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f'Prompt set content does not match its hash: {path}')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temporary:
            staged = Path(temporary) / name
            staged.write_bytes(payload)
            staged.replace(path)
    return reference.as_posix()
