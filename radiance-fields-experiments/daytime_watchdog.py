"""Enforce the daytime deadline independently of its controller."""
import argparse
import json
import os
from pathlib import Path
import signal
import time

from overnight_watchdog import process, live, children, kill_group

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=HERE/'data/daytime'


def main(pid,deadline):
    initial=process(pid)
    if initial is None:raise SystemExit('Controller already exited')
    start=initial['start']
    assert b'/daytime.py' in Path(f'/proc/{pid}/cmdline').read_bytes()
    observed={}
    while live(pid,start) and time.time()<deadline-5:
        observed.update(children(pid))
        time.sleep(min(15,max(0,deadline-5-time.time())))
    observed.update(children(pid) if live(pid,start) else {})
    for child,identity in observed.items():kill_group(child,identity,signal.SIGTERM)
    if live(pid,start):kill_group(pid,start,signal.SIGTERM)
    time.sleep(1)
    for child,identity in observed.items():kill_group(child,identity,signal.SIGKILL)
    if live(pid,start):kill_group(pid,start,signal.SIGKILL)
    state_path=OUT/'state.json'
    state=json.loads(state_path.read_text())
    if state['status']=='Running':
        state['status']='Hard deadline enforced' if time.time()>=deadline-7 else 'Controller exited unexpectedly'
        state_path.write_text(json.dumps(state,indent=2))
        page=OUT/'index.html'
        page.write_text(page.read_text().replace('Status: Running.',f'Status: {state["status"]}.'))
    result=dict(stopped_at=time.time(),deadline=deadline,controller_pid=pid,
                remaining_process_groups=[p for p,identity in observed.items() if live(p,identity)],
                controller_alive=live(pid,start),final_state=state['status'])
    (OUT/'completion.json').write_text(json.dumps(result,indent=2))
    (ROOT/'.moontasks/reviews/requested/random_research-daytime-latent-growth.md').write_text('''---
task: 3d-latents-820e51da-3ab9-413b-b4e7-d3aefe47b707
repo: .
---
Review daytime latent capacity and improvement experiments

Compare widened latent candidates and equal-training controls on held-out geometry, color, training time, and spatial detail. Keep only the verified accepted local viewer and retain the recent checkpoint and report policy. No GitHub pushes.
''')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('pid',type=int);p.add_argument('deadline',type=float)
    a=p.parse_args();main(a.pid,a.deadline)
