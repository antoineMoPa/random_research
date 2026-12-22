"""Measure how each candidate's canonical improvement depends on shared source objects."""
import argparse
from html import escape
import json
from pathlib import Path
from statistics import mean

DATA=Path(__file__).resolve().parent/'data'
ROUTES=('Field','Image')


def main(number):
    folder=DATA/str(number)
    record=json.loads((folder/'provenance.json').read_text())
    parent=record['parent_experiment']
    previous=json.loads((DATA/str(parent)/'voxel-scores.json').read_text())
    current=json.loads((folder/'voxel-scores.json').read_text())
    assert previous.keys()==current.keys()
    singles=tuple(previous['Singles'])
    scenes=[]
    for group,rows in previous.items():
        assert rows.keys()==current[group].keys()
        for name,old in rows.items():
            members=name.split(' + ')
            assert all(member in singles for member in members)
            deltas={route:current[group][name][route]['voxel_iou']-old[route]['voxel_iou'] for route in ROUTES}
            scenes.append(dict(group=group,name=name,members=members,deltas=deltas))
    def summarize(rows):
        return {route:dict(delta=mean(row['deltas'][route] for row in rows),
                           improved=sum(row['deltas'][route]>0 for row in rows),
                           total=len(rows)) for route in ROUTES}
    groups={group:summarize([row for row in scenes if row['group']==group]) for group in previous}
    omitted={name:summarize([row for row in scenes if name not in row['members']]) for name in singles}
    result=dict(experiment=number,parent=parent,all=summarize(scenes),groups=groups,omitted=omitted,scenes=scenes)
    (folder/'paired-sensitivity.json').write_text(json.dumps(result,indent=2))
    def table(items):
        rows=[]
        for name,values in items.items():
            cells=''.join(f'<td>{value["delta"]*100:+.2f} pp</td><td>{value["improved"]}/{value["total"]}</td>' for value in values.values())
            rows.append(f'<tr><th>{escape(name)}</th>{cells}</tr>')
        return '<table><tr><th>Group</th><th>Voxel IoU Δ</th><th>Improved</th><th>Image IoU Δ</th><th>Improved</th></tr>'+''.join(rows)+'</table>'
    page=f'''<!doctype html><meta charset="utf-8"><title>{number} paired sensitivity</title>
<style>body{{background:#f1f1f1}}main{{max-width:900px;margin:auto}}table{{border-collapse:collapse;width:100%}}td,th{{padding:.5rem;text-align:left;border-bottom:1px solid #ccc}}</style>
<main><h1>Experiment {number} · Paired geometry sensitivity</h1><p><a href="index.html">Experiment report</a> · <a href="paired-sensitivity.json">Per-scene data</a></p>
<p>All 24 held-out scenes compared against parent {parent} at opacity 0.5. Because pair and four-object scenes reuse the eight base objects, the second table removes every scene containing one source object at a time. The resulting changes describe dependence on individual objects.</p>
<h2>All scenes and composition groups</h2>{table({'All':result['all'],**groups})}<h2>Omit each base object</h2>{table(omitted)}</main>'''
    (folder/'paired-sensitivity.html').write_text(page)
    print(json.dumps({'groups':groups,'omitted':omitted},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('number',type=int)
    main(parser.parse_args().number)
