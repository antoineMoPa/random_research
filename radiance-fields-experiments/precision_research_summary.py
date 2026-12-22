"""Summarize canonical, prompt, and independent-cohort evidence for the precision cycle."""
import argparse
from html import escape
import json
from pathlib import Path
from statistics import mean

DATA=Path(__file__).resolve().parent/'data'
OUT=DATA/'precision-cycle'


def read(path):
    return json.loads(path.read_text())


def independent(number):
    folder=DATA/str(number)
    if (folder/'fresh-precision.json').exists():
        result=read(folder/'fresh-precision.json')
        return result['audit'],{route:result['summary'][route]['baseline'] for route in ('Field','Image')},result['scenes'][0]['Image']['baseline']['iou']
    file=folder/'image-ensemble-fresh.json'
    if file.exists():
        result=read(file)
        return result['audit'],{'Field':result['summary']['field_baseline'],'Image':result['summary']['baseline']},result['scenes'][0]['baseline']['iou']
    return None


def prompt_scores(number):
    path=DATA/str(number)/'prompt-rmse.json'
    if not path.exists():
        return None
    scores=read(path)['prompts']
    return {name:entry['mean_rmse'] for name,entry in scores.items()}


def calibration_scores(number):
    path=DATA/str(number)/'opacity-calibration.json'
    if not path.exists():
        return None
    return read(path)['summary']


def main():
    state=read(OUT/'state.json')
    summary=[]
    reference_audit=None
    for row in state['rows']:
        number=row['number']
        item=dict(number=number,status=row['status'],canonical=row.get('metrics'),prompts=prompt_scores(number),
                  calibration=calibration_scores(number))
        measured=independent(number)
        if measured:
            audit,values,real_mesh=measured
            if reference_audit is None:
                reference_audit=audit
            assert audit==reference_audit, number
            item['independent']=values
            item['real_mesh_image_iou']=real_mesh
        ensemble_path = DATA / str(number) / 'image-translation-ensemble.json'
        fresh_ensemble_path = DATA / str(number) / 'image-ensemble-fresh.json'
        if ensemble_path.exists() and fresh_ensemble_path.exists():
            item['translation_ensemble'] = read(ensemble_path)['selected']
            item['translation_ensemble_fresh'] = read(fresh_ensemble_path)['summary']
        summary.append(item)
    output=dict(accepted=state['accepted'],deadline=state['deadline'],audit=reference_audit,experiments=summary)
    (OUT/'research-summary.json').write_text(json.dumps(output,indent=2))
    fresh_rows=[]
    prompt_rows=[]
    calibration_rows=[]
    ensemble_rows=[]
    for row in summary:
        number=row['number']
        status=escape(row['status'])
        if 'independent' in row:
            values=row['independent']
            cells=''.join(f'<td>{values[route][metric]:.2%}</td>' for route in ('Field','Image') for metric in ('iou','precision','recall','rgb_mae'))
            fresh_rows.append(f'<tr><th><a href="../{number}/index.html">{number}</a></th>{cells}<td>{row["real_mesh_image_iou"]:.2%}</td><td>{status}</td></tr>')
        if row['prompts']:
            values=row['prompts']
            held=[value for key,value in values.items() if key.startswith('held_out_')]
            cells=f'<td>{values["canonical"]:.4f}</td><td>{mean(held):.4f}</td>' if held else f'<td>{values["canonical"]:.4f}</td><td>—</td>'
            prompt_rows.append(f'<tr><th><a href="../{number}/prompt-rmse.json">{number}</a></th>{cells}<td>{status}</td></tr>')
        if row['calibration']:
            for route,value in row['calibration'].items():
                baseline=value['held_out_baseline'];candidate=value['held_out_calibrated']
                cells=''.join(f'<td>{baseline[key]:.2%} → {candidate[key]:.2%}</td>' for key in ('iou','precision','recall'))
                calibration_rows.append(f'<tr><th><a href="../{number}/opacity-calibration.json">{number}</a> · {route}</th><td>{value["threshold"]:g}</td>{cells}</tr>')
        if 'translation_ensemble' in row:
            selected = row['translation_ensemble']
            fresh_ensemble = row['translation_ensemble_fresh']
            initial = selected['held_out_baseline']
            calibrated = selected['held_out_calibrated']
            cells = ''.join(f'<td>{initial[key]:.2%} → {calibrated[key]:.2%}</td>' for key in ('iou', 'precision', 'recall'))
            fresh_cells = ''.join(f'<td>{fresh_ensemble[key]["iou"]:.2%}</td>' for key in ('baseline', 'threshold_only', 'ensemble', 'calibrated'))
            ensemble_rows.append(f'<tr><th><a href="../{number}/image-translation-ensemble.json">{number}</a></th>'
                                 f'<td>{selected["radius"]}</td><td>{selected["threshold"]:g}</td>{cells}{fresh_cells}</tr>')
    spatial_link = ' · <a href="spatial-output-comparison.html">Spatial detail transmission</a>' if (OUT/'spatial-output-comparison.html').exists() else ''
    noise_link = ' · <a href="latent-noise-comparison.html">Latent error sensitivity</a>' if (OUT/'latent-noise-comparison.html').exists() else ''
    operating_link = ' · <a href="precision-operating-points.html">Precision at retained recall</a>' if (OUT/'precision-operating-points.html').exists() else ''
    page=f'''<!doctype html><meta charset="utf-8"><title>Precision cycle · supplementary evidence</title>
<style>body{{background:#f1f1f1}}main{{max-width:1250px;margin:auto}}table{{border-collapse:collapse;width:100%}}th,td{{text-align:left;padding:.5rem;border-bottom:1px solid #ccc}}.scroll{{overflow:auto}}</style>
<main><h1>Precision cycle · supplementary evidence</h1><p><a href="index.html">Live canonical experiment results</a> · <a href="research-summary.json">Structured summary</a>{spatial_link}{noise_link}{operating_link}</p>
<p>Current accepted local model {state['accepted']}. The fixed independent cohort contains one source-audited unused real mesh and seven procedural shapes. These scores were collected at opacity 0.5. The canonical gate selects the recommended model.</p>
<h2>Independent geometry</h2><div class="scroll"><table><tr><th>Model</th><th>Voxel IoU</th><th>Voxel precision</th><th>Voxel recall</th><th>Voxel RGB error</th><th>Image IoU</th><th>Image precision</th><th>Image recall</th><th>Image RGB error</th><th>Real mesh image IoU</th><th>Status</th></tr>{''.join(fresh_rows)}</table></div>
<h2>Seen-calibrated opacity thresholds</h2><p>Each threshold maximizes IoU on sampled training scenes. Held-out geometry is then compared with the fixed 0.5 threshold. These settings are available as inference diagnostics.</p><table><tr><th>Model · route</th><th>Threshold</th><th>Held-out IoU</th><th>Held-out precision</th><th>Held-out recall</th></tr>{''.join(calibration_rows)}</table>
<h2>Translated-image inference ensembles</h2><p>Translation radius and opacity are selected using sampled training scenes. Inverse voxel shifts align the five decoded fields. The fresh cohort compares the default, threshold-only, ensemble-only and combined settings.</p><div class="scroll"><table><tr><th>Model</th><th>Radius (pixels)</th><th>Threshold</th><th>Held-out IoU</th><th>Held-out precision</th><th>Held-out recall</th><th>Fresh default IoU</th><th>Fresh threshold IoU</th><th>Fresh ensemble IoU</th><th>Fresh combined IoU</th></tr>{''.join(ensemble_rows)}</table></div>
<h2>Informational prompt reconstruction RMSE</h2><p>The same shared canonical and held-out prompt set is used throughout. Lower RMSE is better.</p><table><tr><th>Model</th><th>Canonical RMSE</th><th>Mean held-out RMSE</th><th>Status</th></tr>{''.join(prompt_rows)}</table></main>'''
    (OUT/'research-summary.html').write_text(page)
    print('Updated supplementary evidence for',len(summary),'experiments')


if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
