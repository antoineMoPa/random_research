"""Compare opacity operating points selected on seen scenes under recall constraints."""
import argparse
from pathlib import Path
from statistics import mean
import json

DATA = Path(__file__).resolve().parent / 'data'
OUT = DATA / 'precision-cycle'
METRICS = ('iou', 'precision', 'recall')
RECALL_FLOORS = (0.95, 0.90, 0.80)


def summarize(rows, route, index):
    return {metric: mean(row[route][metric][index] for row in rows) for metric in METRICS}


def operating_points(record, route):
    thresholds = record['thresholds']
    baseline = thresholds.index(0.5)
    seen = [summarize(record['seen'], route, i) for i in range(len(thresholds))]
    held = [summarize(record['held_out'], route, i) for i in range(len(thresholds))]
    points = [dict(recall_floor=1.0, threshold=0.5, seen=seen[baseline], held_out=held[baseline])]
    for floor in RECALL_FLOORS:
        eligible = [i for i, values in enumerate(seen) if values['recall'] >= floor * seen[baseline]['recall']]
        index = max(eligible, key=lambda i: (seen[i]['precision'], seen[i]['iou']))
        points.append(dict(recall_floor=floor, threshold=thresholds[index], seen=seen[index], held_out=held[index]))
    return points


def fresh_scores(number, result):
    from importlib import import_module
    import torch
    from daytime_fresh import fresh_objects
    from opacity_calibration import pipeline, scores, THRESHOLDS

    torch.set_num_threads(2)
    folder = DATA / str(number)
    record = json.loads((folder / 'provenance.json').read_text())
    checkpoint = folder / record['checkpoint']
    assert pipeline.training.digest(checkpoint) == result['checkpoint_sha256']
    model = import_module(f'{number:06}').build_model(record['latent_dim'])
    state = torch.load(checkpoint, weights_only=True, mmap=True, map_location='cpu')['state']
    model.load_state_dict(state, assign=True)
    model.eval()
    objects, audit = fresh_objects()
    baseline = json.loads((folder / 'fresh-precision.json').read_text())
    assert audit == baseline['audit']
    rows = []
    with torch.inference_mode():
        for obj in objects:
            target = pipeline.surface_field(obj, 64, samples=640000, seed=731565)[None]
            source, _ = pipeline.target_images(obj, 64, (pipeline.ISO,))
            bg = source.new_tensor(pipeline.BACKGROUND)
            pixels = pipeline.quantize(source)
            source = torch.where((pixels == pipeline.quantize(bg)).all(-1, keepdim=True), bg, pixels.float() / 255)
            predictions = {'Field': model.decode(model.encode(target)), 'Image': model.decode(model.image_code(source))}
            rows.append(dict(name=obj['spec']['name'], **{route: scores(value[..., 3], target[..., 3])
                                                          for route, value in predictions.items()}))
    assert [row['name'] for row in rows] == [row['name'] for row in baseline['scenes']]
    for route, points in result['routes'].items():
        for point in points:
            point['fresh'] = summarize(rows, route, THRESHOLDS.index(point['threshold']))
    result['fresh_audit'] = audit


def main(fresh_numbers):
    state = json.loads((OUT / 'state.json').read_text())
    results = []
    for row in state['rows']:
        path = DATA / str(row['number']) / 'opacity-calibration.json'
        if path.exists():
            record = json.loads(path.read_text())
            results.append(dict(number=row['number'], checkpoint_sha256=record['checkpoint_sha256'],
                                routes={route: operating_points(record, route) for route in ('Field', 'Image')}))
    for result in results:
        if result['number'] in fresh_numbers:
            fresh_scores(result['number'], result)
    (OUT / 'precision-operating-points.json').write_text(json.dumps(results, indent=2))
    tables = []
    for route in ('Field', 'Image'):
        rows = []
        for result in results:
            number = result['number']
            points = result['routes'][route]
            cells = []
            for point in points:
                values = point['held_out']
                fresh = point.get('fresh')
                extra = f'<br><small>Fresh {fresh["precision"]:.2%} / {fresh["recall"]:.2%} / {fresh["iou"]:.2%}</small>' if fresh else ''
                cells.append(f'<td>{point["threshold"]:.2f} · {values["precision"]:.2%} / {values["recall"]:.2%} / {values["iou"]:.2%}{extra}</td>')
            rows.append(f'<tr><th><a href="../{number}/index.html">{number}</a></th>{"".join(cells)}</tr>')
        tables.append(f'<h2>{route}</h2><table><tr><th>Experiment</th><th>Default opacity 0.5</th>'
                      '<th>95% recall retained</th><th>90% recall retained</th><th>80% recall retained</th></tr>'
                      f'{"".join(rows)}</table>')
    page = f'''<!doctype html><meta charset="utf-8"><title>Precision operating points</title>
<style>body{{background:#f1f1f1}}main{{max-width:1250px;margin:auto}}table{{border-collapse:collapse;width:100%}}th,td{{padding:.5rem;text-align:left;border-bottom:1px solid #ccc}}.scroll{{overflow:auto}}</style>
<main><h1>Precision operating points</h1><p><a href="research-summary.html">Research evidence</a> · <a href="precision-operating-points.json">Structured results</a></p>
<p>Each threshold maximizes mean precision on sampled training scenes while retaining the specified fraction of mean recall at opacity 0.5 on those scenes. Results below are measured on the fixed 24 held-out scenes, and each cell shows the selected threshold followed by precision, recall and IoU. Where available, the fresh row uses the independent eight-scene cohort at the same threshold. These operating points are informational. The canonical acceptance gate uses opacity 0.5.</p>
<div class="scroll">{''.join(tables)}</div></main>'''
    (OUT / 'precision-operating-points.html').write_text(page)
    print(f'Compared {len(results)} checkpoints')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fresh', type=int, nargs='*', default=[])
    main(parser.parse_args().fresh)
