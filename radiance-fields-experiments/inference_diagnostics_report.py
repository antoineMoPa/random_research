"""Render the completed CPU inference experiments for a retained checkpoint."""
import argparse
import json
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(number):
    folder = HERE/'data'/str(number)
    calibration = json.loads((folder/'opacity-calibration.json').read_text())
    tests = [('Voxel opacity calibration', 'Field', calibration['summary']['Field'], 'opacity-calibration.json'),
             ('Image opacity calibration', 'Image', calibration['summary']['Image'], 'opacity-calibration.json')]
    for name, filename in (('Source silhouette carving', 'image-silhouette-carving.json'),
                           ('Voxel reencoding', 'image-latent-consistency.json'),
                           ('Translated-image ensemble', 'image-translation-ensemble.json')):
        data = json.loads((folder/filename).read_text())
        tests.append((name, 'Image', data['selected'], filename))
    if (folder/'opacity-spatial-filter.json').exists():
        spatial = json.loads((folder/'opacity-spatial-filter.json').read_text())
        for route, results in spatial['selected'].items():
            tests.append(('Local opacity filter', route, results, 'opacity-spatial-filter.json'))
    refinement = json.loads((folder/'image-latent-refinement.json').read_text())
    selected = str(refinement['selected'])
    tests.append(('Source-view latent optimization', 'Image', dict(
        iterations=selected, seen_baseline=refinement['seen_summary']['0'],
        seen_calibrated=refinement['seen_summary'][selected],
        held_out_baseline=refinement['held_out_summary']['0'],
        held_out_calibrated=refinement['held_out_summary'][selected]), 'image-latent-refinement.json'))
    rows = []
    for name, route, results, filename in tests:
        settings = ', '.join(f'{key} {value}' for key, value in results.items() if not isinstance(value, dict))
        baseline, candidate = results['held_out_baseline'], results['held_out_calibrated']
        values = ''.join(f'<td>{baseline[metric]:.2%} → {candidate[metric]:.2%}</td>' for metric in ('iou','precision','recall'))
        rows.append(f'<tr><th><a href="{filename}">{escape(name)}</a></th><td>{route}</td><td>{escape(settings)}</td>{values}</tr>')
    refinement_rows = ''.join(f'<tr><td>{step}</td><td>{value["iou"]:.2%}</td><td>{value["source_rgb_mae"]:.2%}</td></tr>'
                              for step, value in refinement['held_out_summary'].items())
    density = ''
    if 'density_calibration' in calibration:
        density_rows = ''.join(f'<tr><th>{route}</th><td>{value["fixed_threshold"]}</td><td>{value["thresholds"]}</td>'
                               f'<td>{value["seen_cv_fixed_iou"]:.2%}</td><td>{value["seen_cv_adaptive_iou"]:.2%}</td>'
                               f'<td>{value["held_out_adaptive"]["iou"]:.2%}</td></tr>'
                               for route, value in calibration['density_calibration'].items())
        density = f'''<h2>Density-dependent opacity calibration</h2><p>A two-bin model based on predicted mean opacity was compared by leave-one-out cross-validation on the seen scenes. Both routes selected the simpler fixed threshold.</p>
<table><tr><th>Route</th><th>Fixed threshold</th><th>Low/high density thresholds</th><th>Fixed seen CV IoU</th><th>Density seen CV IoU</th><th>Density held-out IoU</th></tr>{density_rows}</table>'''
    noise_probe = ''
    if (folder/'latent-noise-probe.json').exists():
        probe = json.loads((folder/'latent-noise-probe.json').read_text())['held_out_summary']
        noise_rows = ''.join(f'<tr><th>{escape(name)}</th><td>{value["iou"]:.2%}</td><td>{value["precision"]:.2%}</td><td>{value["recall"]:.2%}</td></tr>'
                             for name, value in probe['variants'].items())
        noise_probe = f'''<h2>Latent error sensitivity</h2><p><a href="latent-noise-probe.json">Per-scene results</a>. Mean held-out field-code RMS {probe['field_rms']:.3f}; image-code error RMS {probe['error_rms']:.3f}. Random perturbations matched to the image-code error are much less damaging than the actual image-code errors. This motivates a decoder continuation using structured image-code mixtures.</p>
<table><tr><th>Latent input</th><th>Voxel IoU</th><th>Precision</th><th>Recall</th></tr>{noise_rows}</table>'''
    fresh = ''
    if (folder/'image-ensemble-fresh.json').exists():
        data = json.loads((folder/'image-ensemble-fresh.json').read_text())
        fresh_rows = ''.join(f'<tr><th>{escape(name)}</th>'+''.join(f'<td>{value[key]:.2%}</td>' for key in
                   ('iou','precision','recall','silhouette_iou','rgb_mae'))+'</tr>' for name, value in data['summary'].items())
        fresh = f'''<h2>Independent fresh cohort</h2><p><a href="image-ensemble-fresh.json">Per-scene scores and source audit</a>. One unused local real mesh and seven independent procedural shapes.</p>
<table><tr><th>Method</th><th>IoU</th><th>Precision</th><th>Recall</th><th>Silhouette IoU</th><th>Voxel RGB MAE</th></tr>{fresh_rows}</table>'''
    page = f'''<!doctype html><meta charset="utf-8"><title>{number} inference precision</title>
<style>body{{background:#f1f1f1}}main{{max-width:1100px;margin:auto}}table{{border-collapse:collapse;width:100%}}td,th{{padding:.5rem;text-align:left;border-bottom:1px solid #ccc}}.scroll{{overflow:auto}}</style>
<main><h1>Experiment {number} inference precision</h1><p><a href="index.html">Model report</a> · <a href="../../opacity_calibration.py">Calibration script</a> · <a href="../../image_translation_ensemble.py">Translation ensemble script</a></p>
<p>Frozen FP32 checkpoint. Settings selected using 32 sampled training scenes, then evaluated on the existing 24 held-out scenes. All geometry scores are macro-averaged across scenes. CPU execution reproduces the original 0.5-threshold per-scene IoU within 0.06 percentage points. Model weights and the published viewer were unchanged.</p>
<div class="scroll"><table><tr><th>Method</th><th>Route</th><th>Selected setting</th><th>Held-out IoU</th><th>Held-out precision</th><th>Held-out recall</th></tr>{''.join(rows)}</table></div>
{density}{noise_probe}<h2>Image-view optimization</h2><p>The visible source error decreases as latent optimization proceeds, while held-out 3D IoU decreases. The seen cohort selected zero optimization steps.</p><table><tr><th>Iterations</th><th>Held-out IoU</th><th>Visible RGB MAE</th></tr>{refinement_rows}</table>{fresh}</main>'''
    (folder/'inference-diagnostics.html').write_text(page)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('number', type=int)
    main(parser.parse_args().number)
