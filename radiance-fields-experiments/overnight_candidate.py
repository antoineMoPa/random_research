"""Keep a promising experimental model's browser weights without promoting it."""
import argparse
import json
from pathlib import Path

import torch

from overnight_models import pipeline
from latent_report import export_state

def main(number):
    out = pipeline.training.DATA / str(number)
    record = json.loads((out / 'provenance.json').read_text())
    checkpoint = out / record['checkpoint']
    assert pipeline.training.digest(checkpoint) == record['checkpoint_sha256']
    state = torch.load(checkpoint, weights_only=True, mmap=True, map_location='cpu')['state']
    return export_state(
        state, dict(image_field='latent125', image_only=True, image_side=64,
                    field_side=64, latent_dim=record['latent_dim']),
        checkpoint, number, experimental=True,
        quality_accepted=record.get('quality_accepted',False),
    )

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('numbers',nargs='+',type=int)
    args=parser.parse_args()
    for number in args.numbers: main(number)
