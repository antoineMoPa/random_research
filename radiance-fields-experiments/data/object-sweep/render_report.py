"""Audit completed object-count runs and rebuild the saved overview without training."""
from pathlib import Path
import sys,json,hashlib,re,base64,subprocess,math,argparse
from datetime import datetime
import torch,nbformat
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from nbconvert import HTMLExporter
root=Path(__file__).resolve().parents[3];data=root/'radiance-fields-experiments/data'
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--study',choices=('object-sweep','object-sweep-2'),default='object-sweep')
args=parser.parse_args();folder=data/args.study
sys.path.insert(0,str(data))
from radiance_cycle.core import Config,Cycle,render_field
from radiance_cycle.object_series import physical_quality_gate,ERROR_KEY
from radiance_cycle.model_report import write_model_report
state=json.loads((folder/'summary.json').read_text());snapshot=json.loads((folder/'baseline.json').read_text())
assert state['status'] not in ('running','baseline_running')
assert datetime.fromisoformat(state['finished_utc']).timestamp() < state['hard_deadline_epoch']
torch.set_num_threads(4)
base_data=torch.load(data/'10/runs/width104/dataset.pt',weights_only=True)
corehash=hashlib.sha256((data/'radiance_cycle/core.py').read_bytes()).hexdigest()
models={};targets={};metrics={};noise={};notes=[];previous_data=None
fresh_numbers={r['number'] for r in state['runs']}
continued=state.get('continued_from_experiment')
numbers=[10]+([continued] if continued and continued!=10 else [])+[r['number'] for r in state['runs']]
for number in numbers:
 p=data/str(number);prov=json.loads((p/'provenance.json').read_text())
 n=nbformat.read(root/f'radiance-fields-experiments/{number}.ipynb',4);nbformat.validate(n)
 assert all(c.execution_count is not None and not any(o.output_type=='error' for o in c.outputs) for c in n.cells if c.cell_type=='code')
 if number in fresh_numbers:
  g=json.loads((p/'quality-gate.json').read_text())
  n.metadata['radiance_experiment']['quality_accepted']=g['passed']
  worst=max(g['objects'].items(),key=lambda item:item[1]['ratio'])
  decision='PASS' if g['passed'] else 'STOP'
  n.cells[0].source = n.cells[0].source.split("\n\n**Physical-render quality gate:",1)[0]
  n.cells[0].source += f"\n\n**Physical-render quality gate: {decision}.** Worst foreground RGB error ratio (Lower is better): {worst[1]['ratio']:.3f} for {worst[0]}; maximum allowed: 1.150. See the final quality table and physical previews."
  nbformat.write(n,root/f'radiance-fields-experiments/{number}.ipynb')
 text='\n'.join(c.source for c in n.cells)
 assert len(re.findall('architecture',text,re.I))==1 and not re.search('dump',text,re.I)
 assert not re.search(r'(?i)experiment\s+[1-9]\b|Exp\s+[1-9]\b|reference_model|reference_metrics',text)
 saved=torch.load(p/prov['checkpoint'],weights_only=True)
 assert saved['config']==prov['config']
 assert prov['config']==json.loads((data/'10/provenance.json').read_text())['config']
 assert saved['phase']=='post_joint' and saved['step']==3500
 assert all(max(h['step'] for h in saved['history'] if h['phase']==phase)==3500 for phase in ('independent','joint','post_joint'))
 direct=torch.load(p/'runs/width104/direct.pt',weights_only=True)
 assert direct['history'][-1]['step']==3000
 assert saved['optimizer']['param_groups'][0]['lr']==0.0001
 assert all(int(s['step'])==7000 for s in saved['optimizer']['state'].values())
 assert hashlib.sha256((p/prov['checkpoint']).read_bytes()).hexdigest()==prov['checkpoint_sha256']
 assert prov['shared_model_sha256']==corehash
 dataset_path=p/'runs/width104/dataset.pt'
 assert hashlib.sha256(dataset_path.read_bytes()).hexdigest()==prov['dataset_sha256']
 dataset=torch.load(dataset_path,weights_only=True)
 for key in ('text','image','multiview','field','heldout'):assert torch.equal(dataset[key][:4],base_data[key])
 if previous_data is not None:
  count=len(previous_data['specs'])
  for key in ('text','image','multiview','field','heldout'):assert torch.equal(dataset[key][:count],previous_data[key])
 previous_data=dataset
 model=Cycle(Config(**prov['config']));model.load_state_dict(saved['state']);model.eval()
 if number in fresh_numbers:write_model_report(Config(**prov['config']),p/'model-details.md')
 models[number]=model;targets[number]=dataset
 metrics[number]=json.loads((p/'metrics.json').read_text());noise[number]=json.loads((p/'noise.json').read_text())
 assert list(metrics[number])==list(noise[number])==[spec['name'] for spec in dataset['specs']]
 assert len(metrics[number])==number-6
 assert all(math.isclose(noise[number][name][ERROR_KEY],10**(-row['cycle_foreground_psnr']/20),rel_tol=1e-5) for name,row in metrics[number].items())
 if number in fresh_numbers:
  prov.update(locked=True,execution_status='complete')
  prov.setdefault('source_commit',subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip())
  prov.setdefault('trainer_sha256',hashlib.sha256((data/'radiance_cycle/experiment.py').read_bytes()).hexdigest())
  if state.get('checkpoint_policy'):prov['checkpoint_policy']=state['checkpoint_policy']
  prov['quality_study']=args.study
  (p/'provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
 for c in n.cells:
  if c.cell_type=='code':
   for output in c.outputs:
    if output.output_type=='stream':assert all('(Higher is better)' in line for line in output.text.splitlines() if 'PSNR' in line)
assert metrics[10]==json.loads((data/'9/metrics.json').read_text())
# Re-evaluate sequential decisions with fixed original anchors.
anchors=dict(snapshot.get('initial_anchors',{name:row[ERROR_KEY] for name,row in noise[10].items()}))
for trial in state['runs']:
 number=trial['number'];g=physical_quality_gate(noise[10],noise[number],anchors)
 assert g==json.loads((data/str(number)/'quality-gate.json').read_text())
 for name,row in noise[number].items():
  if g['passed']:anchors.setdefault(name,row[ERROR_KEY])
 if not g['passed']:
  assert number==state['runs'][-1]['number']
  notes.append(f"Experiment {number} is the first quality failure. Failed per-object limits: {', '.join(g['failed_objects']) or 'none'}; all-object mean {'passes' if g['mean_passed'] else 'fails'}. No subsequent addition was trained.")
accepted=[row for row in state['runs'] if row['gate']['passed']]
chosen=accepted[-1] if accepted else dict(number=continued or 10,objects=(continued-6) if continued else 4)
state['largest_accepted_experiment']=chosen['number']
state['largest_accepted_object_count']=chosen['objects']
state['quality_boundary_found']=any(not row['gate']['passed'] for row in state['runs'])
notes.insert(0,f"Largest accepted completed catalog: **experiment {chosen['number']}, {chosen['objects']} objects**.")
if not state['quality_boundary_found']:
 notes.append('No 15% quality failure was observed among the completed conditions. The study stopped before a further full addition could fit the original 90-minute budget; this is a lower bound on the accepted catalog size, not a discovered capacity ceiling.')
state['validation']=dict(target_prefixes_bit_exact=True,model_config_unchanged=True,
    optimizer_rates_and_steps_verified=True,quality_gates_recomputed=True)
(folder/'summary.json').write_text(json.dumps(state,indent=2)+'\n')
# Current-only figures remain in each notebook; comparisons belong only here.
last=state['runs'][-1]['number'] if state['runs'] else 10
dataset=targets[last]
with torch.no_grad():
 views={number:torch.stack([render_field(model(dataset_for_model['text'])['multiview_to_field'],yaw,pitch,64)
         for yaw,pitch in ((31,17),(211,-23),(77,52))],dim=1)
        for number,model in models.items() for dataset_for_model in [targets[number]]}
display_numbers=[continued or 10]
if state['runs'] and not state['runs'][-1]['gate']['passed'] and last-1>10 and last-1 not in display_numbers:
 display_numbers.append(last-1)
if last not in display_numbers:display_numbers.append(last)
fig,axes=plt.subplots(len(dataset['specs']),1+len(display_numbers),figsize=(6*(1+len(display_numbers)),2.8*len(dataset['specs'])),squeeze=False)
for i,spec in enumerate(dataset['specs']):
 panels=[torch.cat(tuple(dataset['heldout'][i]),dim=1)]
 titles=[spec['name']+' — mesh targets / 3 novel cameras']
 for number in display_numbers:
  panels.append(torch.cat(tuple(views[number][i]),dim=1) if i<len(targets[number]['specs']) else None)
  titles.append(('Four-object baseline' if number==10 else f'Experiment {number}')+' — physical field')
 for ax,panel,title in zip(axes[i],panels,titles):
  if panel is None:ax.text(0.5,0.5,'Added object',ha='center',va='center',transform=ax.transAxes)
  else:ax.imshow(panel.detach().cpu().clamp(0,1),origin='lower')
  ax.set_title(title,fontsize=9);ax.axis('off')
fig.tight_layout();fig.savefig(folder/'physical-comparison.png',dpi=130);plt.close(fig)
names=list(noise[last]);ratios=[];noise_ratios=[]
fig,axes=plt.subplots(1,2,figsize=(max(13,1.2*len(names)+4),4.8))
gate=json.loads((data/str(last)/'quality-gate.json').read_text()) if last!=10 else None
for name in names:
 ratios.append(gate['objects'][name]['ratio'] if gate else 1.)
 base=noise[10].get(name)
 noise_ratios.append(noise[last][name]['physical_novel_foreground_difference_rms']/base['physical_novel_foreground_difference_rms'] if base else float('nan'))
axes[0].bar(names,ratios);axes[0].axhline(1.15,color='red',linestyle='--',label='15% maximum error increase');axes[0].set(ylabel='Foreground RMSE / fixed anchor (Lower is better)',title='Physical-render quality gate');axes[0].legend()
axes[1].bar(names[:4],noise_ratios[:4]);axes[1].axhline(1,color='gray',linestyle='--');axes[1].set(ylabel='Residual first-difference RMS / four-object baseline\n(Lower is better)',title='Original objects: high-frequency residuals')
display_labels={'Streetlamp':'Street\nlamp','Bench vise':'Bench\nvise','Espresso machine':'Espresso\nmachine','Kick scooter':'Kick\nscooter','Cash register':'Cash\nregister','Pedal trash bin':'Pedal\ntrash bin','Food processor':'Food\nprocessor','Drawer cabinet':'Drawer\ncabinet','Vacuum cleaner':'Vacuum\ncleaner'}
axes[0].set_xticks(range(len(names)),[display_labels.get(name,name) for name in names],fontsize=9)
for ax in axes:ax.tick_params(axis='x',rotation=0);ax.grid(axis='y',alpha=.2)
axes[0].tick_params(axis='x',rotation=30)
for label in axes[0].get_xticklabels():label.set_ha('right')
fig.tight_layout();fig.savefig(folder/'quality.png',dpi=140);plt.close(fig)
lines=['','## Findings','',*notes,'',
 '[Pinned optional meshes, source hashes and attributions](../radiance_cycle/assets.json).', '',
 'The gate uses physical volume renders at three held-out camera angles, with target-defined foreground masks. Each original object keeps its four-object error anchor. New objects must fit the absolute worst-original-object error allowance and the all-object mean allowance; accepted new objects then keep fixed anchors. This prevents a lower mean hiding a single-object regression. The figures below are separate from the standalone notebooks.', '',
 '| Experiment | Objects | Final-image PSNR (Higher is better), dB (Higher is better) | Physical foreground PSNR (Higher is better), dB (Higher is better) | Mean physical foreground RMSE (Lower is better) |',
 '|---|---:|---:|---:|---:|']
for number in metrics:
 m=metrics[number];q=noise[number]
 lines.append(f"| [{number}](../../{number}.ipynb) | {len(m)} | {sum(r['last_image_psnr'] for r in m.values())/len(m):.2f} | {sum(r['cycle_foreground_psnr'] for r in m.values())/len(m):.2f} | {sum(r[ERROR_KEY] for r in q.values())/len(q):.6f} |")
lines+=['','The run uses one seed. Numeric tolerance is not a guarantee of subjective visual equivalence; the physical previews show the practical change. High-frequency residuals include geometry/detail errors as well as speckle.','',
         '![Physical quality and residuals](quality.png)','', '![Physical voxel-field renders](physical-comparison.png)','']
(folder/'summary.md').write_text((folder/'summary.md').read_text().split('\n## Findings\n',1)[0]+'\n'.join(lines))
source=(folder/'summary.md').read_text();attachments={}
for name in ('quality.png','physical-comparison.png'):
 source=source.replace(f']({name})',f'](attachment:{name})');attachments[name]={'image/png':base64.b64encode((folder/name).read_bytes()).decode()}
for number in metrics:source=source.replace(f'../../{number}.ipynb',f'../{number}/index.html')
html,_=HTMLExporter(embed_images=True).from_notebook_node(nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(source,attachments=attachments)]))
(folder/'index.html').write_text(html)
print('AUDIT PASS:',state['status'],'last trial',last)
for number in metrics:print(number,'mean physical RMSE (Lower is better):',sum(r[ERROR_KEY] for r in noise[number].values())/len(noise[number]))
print('\n'.join(notes))
