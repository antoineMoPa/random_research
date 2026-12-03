"""Presentation labels keep measurement direction beside every displayed score."""
import json
from pathlib import Path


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
