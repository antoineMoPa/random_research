"""Export the latest accepted local radiance checkpoint and update its symlink."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'data'
STAGES = ('text_to_image', 'image_to_multiview', 'multiview_to_field')


def file_hash(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def accepted_checkpoints():
    for directory in sorted((p for p in DATA.iterdir() if p.name.isdecimal()),
                            key=lambda path: int(path.name), reverse=True):
        manifest_file = directory / 'provenance.json'
        if not manifest_file.is_file():
            continue
        record = json.loads(manifest_file.read_text())
        tuning = directory / 'regularized/tuning-results.json'
        if tuning.is_file():
            report = json.loads(tuning.read_text())
            winner = report['trials'].get(report.get('selected'))
            if winner and winner['accepted']:
                yield directory, record, winner['checkpoint'], winner['sha256'], True
        if record.get('quality_accepted') and 'checkpoint' in record:
            yield directory, record, record['checkpoint'], record['checkpoint_sha256'], False


def export_latest(*, if_available=False):
    for directory, record, checkpoint, digest, tuned in accepted_checkpoints():
        path = directory / checkpoint
        if path.is_file():
            break
    else:
        if if_available:
            return
        raise FileNotFoundError('No accepted local radiance checkpoint is available.')
    target = HERE / 'models' / digest
    link = HERE / 'latest'
    if link.is_symlink() and link.resolve() == target and target.is_dir():
        return
    if not target.exists():
        import torch

        if file_hash(path) != digest:
            raise ValueError(f'Checkpoint hash mismatch for {path}')
        data = torch.load(path, map_location='cpu', weights_only=True)
        config = data['config']
        if (config['text_dim'], config['image_side'], config['field_side']) != (384, 64, 32):
            raise ValueError('The executor requires 384D text, 64px images and 32³ voxels')
        target.parent.mkdir(exist_ok=True)
        dataset = directory / 'runs' / f"width{config['width']}" / 'dataset.pt'
        specs = torch.load(dataset, map_location='cpu', weights_only=True)['specs']
        manifest = dict(config=config, tensors={}, checkpoint_sha256=digest,
                        experiment=int(directory.name), tuned=tuned, prompts=[
                            {'name': spec['name'], 'description': spec['description']} for spec in specs
                        ])
        with TemporaryDirectory(prefix='.export-', dir=target.parent) as temporary:
            staging = Path(temporary)
            offset = 0
            with (staging / 'weights.bin').open('wb') as out:
                for name, tensor in data['state'].items():
                    if not name.startswith(tuple(f'stages.{stage}.' for stage in STAGES)):
                        continue
                    raw = tensor.detach().contiguous().numpy().astype('<f4').tobytes()
                    manifest['tensors'][name] = {'offset': offset, 'shape': list(tensor.shape)}
                    out.write(raw)
                    offset += len(raw)
            manifest['weight_bytes'] = offset
            (staging / 'weights.json').write_text(json.dumps(manifest, separators=(',', ':')) + '\n')
            try:
                staging.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    temporary_link = HERE / f'.latest-{uuid4().hex}'
    temporary_link.symlink_to(target.relative_to(HERE), target_is_directory=True)
    try:
        os.replace(temporary_link, link)
    finally:
        temporary_link.unlink(missing_ok=True)
    print(f'Executor now points to Experiment {directory.name} ({digest[:12]}).')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--if-available', action='store_true', help='Skip when no accepted checkpoint is present')
    export_latest(if_available=parser.parse_args().if_available)
