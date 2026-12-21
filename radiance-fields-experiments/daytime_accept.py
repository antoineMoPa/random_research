"""Promote an evaluated candidate locally after the controller's held-out acceptance test."""
import argparse
import json
from pathlib import Path

from overnight_candidate import main as export
from overnight import metrics, write, DATA, PUBLISHED

CRITERION = ('Held-out voxel geometry and image geometry with RGB error tolerance; '
             'require a material gain in geometry or color contrast.')


def assessment(number, reference):
    current, previous=metrics(number),metrics(reference)
    if current is None or previous is None:
        raise ValueError('Both held-out evaluations are required')
    # User prioritizes field geometry, but the full pipeline must remain competitive.
    checks={
        'field_iou': current['field_voxel_iou'] >= previous['field_voxel_iou']-.003,
        'image_iou': current['image_voxel_iou'] >= previous['image_voxel_iou']-.01,
        'field_rgb': current['field_rgb_error'] <= previous['field_rgb_error']+.01,
        'image_rgb': current['image_rgb_error'] <= previous['image_rgb_error']+.01,
    }
    contrast_gain=abs(1-previous['field_chroma'])-abs(1-current['field_chroma'])
    image_color_gain=abs(1-previous['image_chroma'])-abs(1-current['image_chroma'])
    material=(current['field_voxel_iou'] >= previous['field_voxel_iou']+.005 or
              current['image_voxel_iou'] >= previous['image_voxel_iou']+.005 or
              max(contrast_gain,image_color_gain)>=.05)
    return dict(passed=all(checks.values()) and material,checks=checks,material_gain=material,
                previous=reference,current_metrics=current,reference_metrics=previous,criterion=CRITERION)


def main(number,reference):
    result=assessment(number,reference)
    folder=DATA/str(number)
    write(folder/'held-out-acceptance.json',result)
    record=json.loads((folder/'provenance.json').read_text())
    record['quality_accepted']=result['passed']
    record['quality_criterion']=CRITERION
    write(folder/'provenance.json',record)
    if not result['passed']:
        return False
    manifest_file=PUBLISHED/f'latent-{number}.json'
    if not manifest_file.exists():
        export(number)
    manifest=json.loads(manifest_file.read_text())
    assert manifest['checkpoint_sha256']==record['checkpoint_sha256']
    binary=PUBLISHED/(manifest['checkpoint_sha256']+'.bin')
    assert binary.stat().st_size==manifest['weight_bytes']
    manifest['experimental']=False
    manifest['quality_accepted']=True
    write(manifest_file,manifest)
    write(PUBLISHED/'recommended.json',dict(experiment=number))
    print('Promoted local viewer to',number,flush=True)
    return True

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('number',type=int);p.add_argument('reference',type=int)
    a=p.parse_args();main(a.number,a.reference)
