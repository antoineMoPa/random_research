"""Export the latest accepted radiance checkpoint for the browser."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'data'
STAGES = ('text_to_image', 'image_to_multiview', 'multiview_to_field')
VIEWER_PREFIXES = (*[f'stages.{stage}.' for stage in STAGES], 'denoisers.', 'image_field.')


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
        # 101 uses a separate, explicitly selectable manifest and executor.
        if record.get('viewer') == 'experimental':
            continue
        if record.get('config', {}).get('decoder_attention_width'):
            continue
        tuning = directory / 'regularized/tuning-results.json'
        if tuning.is_file():
            report = json.loads(tuning.read_text())
            winner = report['trials'].get(report.get('selected'))
            if winner and winner['accepted']:
                yield directory, record, winner['checkpoint'], winner['sha256'], True
        if record.get('quality_accepted') and 'checkpoint' in record:
            yield directory, record, record['checkpoint'], record['checkpoint_sha256'], False


def export_latest(*, if_available=False, publish=False):
    published = HERE / 'published'
    recommended = published / 'recommended.json'
    if recommended.is_file() and json.loads(recommended.read_text()).get('experiment') == 'baseline':
        record = json.loads((DATA / 'baseline/provenance.json').read_text())
        local = published / 'local-weights.json'
        manifest = json.loads((local if local.is_file() else published / 'latent-baseline.json').read_text())
        compact = record.get('compact_model', {})
        if compact.get('quality_accepted'):
            if manifest.get('checkpoint_sha256') != compact.get('checkpoint_sha256'):
                manifest=json.loads((DATA/'baseline/compact/viewer-manifest.json').read_text())
            weights = published / f"{compact['checkpoint_sha256']}.bin"
            if manifest.get('checkpoint_sha256') != compact['checkpoint_sha256'] or not weights.is_file() or weights.stat().st_size != manifest['weight_bytes'] or not manifest.get('quality_accepted'):
                raise ValueError('The compact baseline viewer weights are incomplete')
            targets=(published/'weights.json', published/'latent-baseline.json') if publish else (local,)
            for target in targets:
                pending=target.with_suffix('.pending')
                pending.write_text(json.dumps(manifest,separators=(',', ':'))+'\n')
                pending.replace(target)
            print(f'{"Published" if publish else "Exported local"} compact viewer weights: {weights.name}')
            return
        if manifest.get('checkpoint_sha256') != record['checkpoint_sha256']:
            manifest = json.loads((published / 'latent-baseline.json').read_text())
        digest = manifest['checkpoint_sha256']
        weights = published / f'{digest}.bin'
        if not record.get('quality_accepted') or record['checkpoint_sha256'] != digest:
            raise ValueError('The recommended baseline does not match the accepted checkpoint')
        if not weights.is_file() or weights.stat().st_size != manifest['weight_bytes']:
            raise ValueError('The baseline viewer weights are incomplete')
        manifest_file = published / ('weights.json' if publish else 'local-weights.json')
        pending = manifest_file.with_suffix('.pending')
        pending.write_text(json.dumps(manifest, separators=(',', ':')) + '\n')
        pending.replace(manifest_file)
        if publish:
            live = published / 'latent-baseline.json'
            pending = live.with_suffix('.pending')
            pending.write_text(json.dumps(manifest, separators=(',', ':')) + '\n')
            pending.replace(live)
        action = 'Published' if publish else 'Exported local'
        print(f'{action} viewer weights for baseline: {weights.relative_to(HERE.parent.parent)}')
        return
    for directory, record, checkpoint, digest, tuned in accepted_checkpoints():
        path = directory / checkpoint
        if path.is_file():
            break
    else:
        if if_available:
            return
        raise FileNotFoundError('No accepted local radiance checkpoint is available.')
    target = HERE / 'models' / digest
    published = HERE / 'published'
    weights = published / f'{digest}.bin'
    manifest_file = published / ('weights.json' if publish else 'local-weights.json')
    if (weights.is_file() and manifest_file.is_file()
            and json.loads(manifest_file.read_text()).get('checkpoint_sha256') == digest):
        return
    if not target.exists():
        import torch

        if file_hash(path) != digest:
            raise ValueError(f'Checkpoint hash mismatch for {path}')
        data = torch.load(path, map_location='cpu', weights_only=True)
        config = data['config']
        if (config['text_dim'], config['image_side']) != (384, 64) or config['field_side'] not in (32, 64):
            raise ValueError('The executor requires 384D text, 64px images and a 32³ or 64³ voxel grid')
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
                    if not name.startswith(VIEWER_PREFIXES):
                        continue
                    # Keep the full 64³ field projection within a single publishable file.
                    half = config['field_side'] == 64 and name == 'stages.multiview_to_field.output.weight'
                    raw = tensor.detach().contiguous().numpy().astype('<f2' if half else '<f4').tobytes()
                    spec = {'offset': offset, 'shape': list(tensor.shape)}
                    if half:
                        spec['dtype'] = 'float16'
                    manifest['tensors'][name] = spec
                    out.write(raw)
                    offset += len(raw)
            manifest['weight_bytes'] = offset
            (staging / 'weights.json').write_text(json.dumps(manifest, separators=(',', ':')) + '\n')
            try:
                staging.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    published.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix='.publish-', dir=target.parent) as temporary:
        staging = Path(temporary)
        if not weights.is_file():
            copyfile(target / 'weights.bin', staging / 'weights.bin')
            os.replace(staging / 'weights.bin', weights)
        copyfile(target / 'weights.json', staging / 'weights.json')
        os.replace(staging / 'weights.json', manifest_file)
    action = 'Published' if publish else 'Exported local'
    print(f'{action} viewer weights for Experiment {directory.name}: {weights.relative_to(HERE.parent.parent)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--if-available', action='store_true', help='Skip when no accepted checkpoint is present')
    parser.add_argument('--publish', action='store_true', help='Update the tracked deployment manifest')
    args = parser.parse_args()
    export_latest(if_available=args.if_available, publish=args.publish)
