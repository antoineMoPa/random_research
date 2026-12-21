"""Independent deadline and completion record for a detached overnight controller."""
import argparse
import errno
import json
import os
from pathlib import Path
import signal
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / 'data/overnight'
REVIEW = ROOT / '.moontasks/reviews/requested/random_research-overnight-125-architecture-search.md'


def process(pid):
    try:
        raw = Path(f'/proc/{pid}/stat').read_text()
        fields = raw[raw.rfind(')')+2:].split()
        return dict(state=fields[0], parent=int(fields[1]), group=int(fields[2]),
                    start=fields[19])
    except (FileNotFoundError, ProcessLookupError):
        return None


def live(pid, start):
    info = process(pid)
    return info is not None and info['state'] != 'Z' and info['start'] == start


def children(parent):
    result = {}
    for path in Path('/proc').iterdir():
        if not path.name.isdecimal():
            continue
        try:
            pid = int(path.name)
            info = process(pid)
            if info and info['parent'] == parent and info['state'] != 'Z' and info['group'] == pid:
                result[pid]=info['start']
        except (PermissionError, ProcessLookupError):
            continue
    return result


def kill_group(pid, start, sig):
    if live(pid,start):
        try:
            os.killpg(pid,sig)
        except ProcessLookupError:
            pass


def main(pid, deadline):
    initial = process(pid)
    if initial is None:
        raise SystemExit('Controller already exited')
    start = initial['start']
    args = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    assert any(a.endswith(b'/overnight.py') for a in args)
    observed = {}
    while live(pid,start) and time.time()<deadline-5:
        observed.update(children(pid))
        time.sleep(min(15,max(0,deadline-5-time.time())))
    # If an unexpected controller failure leaves the training group alive, terminate it.
    observed.update(children(pid) if live(pid,start) else {})
    for child,identity in observed.items():
        kill_group(child,identity,signal.SIGTERM)
    if live(pid,start):
        kill_group(pid,start,signal.SIGTERM)
    time.sleep(1)
    for child,identity in observed.items():
        kill_group(child,identity,signal.SIGKILL)
    if live(pid,start):
        kill_group(pid,start,signal.SIGKILL)
    state_path=OUT/'state.json'
    state=json.loads(state_path.read_text())
    if state['status']=='Running':
        state['status']='Hard deadline enforced by watchdog' if time.time()>=deadline-7 else 'Controller exited unexpectedly'
        pending=state_path.with_suffix('.pending')
        pending.write_text(json.dumps(state,indent=2))
        pending.replace(state_path)
        page=OUT/'index.html'
        text=page.read_text().replace('Status: Running.',f'Status: {state["status"]}.')
        page.write_text(text)
    result=dict(stopped_at=time.time(), deadline=deadline, controller_pid=pid,
                remaining_process_groups=[child for child,identity in observed.items() if live(child,identity)],
                controller_alive=live(pid,start), final_state=state['status'])
    (OUT/'completion.json').write_text(json.dumps(result,indent=2))
    REVIEW.write_text('''---
task: 3d-latents-820e51da-3ab9-413b-b4e7-d3aefe47b707
repo: .
---
Review overnight radiance architecture experiments

Compare the local overnight results, physical prompt quality gates and full pipeline reconstructions. Retain the accepted viewer and recent checkpoints, archive older report imagery, and keep all changes local.
''')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pid',type=int)
    parser.add_argument('deadline',type=float)
    args=parser.parse_args()
    main(args.pid,args.deadline)
