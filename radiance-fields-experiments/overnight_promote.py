"""Export verified passing overnight weights to the local viewer only."""
import json
from pathlib import Path
import sys
import torch
from overnight_models import pipeline
from latent_report import export_state

number=int(sys.argv[1])
out=pipeline.training.DATA/str(number)
record=json.loads((out/'provenance.json').read_text())
assert record['quality_accepted'] and json.loads((out/'quality-gate.json').read_text())['passed']
checkpoint=out/record['checkpoint']
assert pipeline.training.digest(checkpoint)==record['checkpoint_sha256']
state=torch.load(checkpoint,weights_only=True,mmap=True,map_location='cpu')['state']
export_state(state,dict(image_field='latent125',image_only=True,image_side=64,field_side=64,
                        latent_dim=record['latent_dim']),checkpoint,number)
folder=out.parent.parent/'model-viewer/published'
pending=folder/'recommended.pending'
pending.write_text(json.dumps(dict(experiment=number)))
pending.replace(folder/'recommended.json')
