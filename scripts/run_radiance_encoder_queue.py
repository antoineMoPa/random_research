"""Finish 123 and run 124 on the same host GPU."""

import argparse
import fcntl
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / 'radiance-fields-experiments'


def run(number, *, already_started=False):
    folder = EXPERIMENTS / 'data' / str(number)
    local = folder / 'runs' / 'latent'
    local.mkdir(parents=True, exist_ok=True)
    checkpoint = local / 'training.pt'
    options = []
    if checkpoint.exists():
        saved_report = all((folder / name).is_file() for name in (
            'provenance.json', 'examples.json', 'voxel-scores.json',
        ))
        options = ['--html-only' if saved_report else '--report-only']
    elif already_started and not (local / 'field-stage.pt').exists():
        raise RuntimeError(f'Experiment {number} stopped before saving a checkpoint. See {local / "progress.log"}.')
    with (local / 'progress.log').open('a') as log:
        subprocess.run([sys.executable, '-u', str(EXPERIMENTS / f'{number:06}.py'), *options],
                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f'Experiment {number} report ready at {folder / "index.html"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-for-123', type=int, metavar='PID', help='Wait for an already running 123 process')
    args = parser.parse_args()
    if args.wait_for_123 is not None and args.wait_for_123 <= 1:
        parser.error('PID must identify the already running experiment 123')

    local = EXPERIMENTS / 'data/124/runs/latent'
    local.mkdir(parents=True, exist_ok=True)
    with (local / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.wait_for_123:
            print(f'Experiment 124 queued behind 123 (PID {args.wait_for_123})', flush=True)
            while Path(f'/proc/{args.wait_for_123}').exists():
                time.sleep(15)
        run(123, already_started=args.wait_for_123 is not None)
        run(124)


if __name__ == '__main__':
    main()
