"""Resume an overnight plan after its active training subprocess finishes."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from overnight_watchdog import process, live

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE/'data'
RUNS = DATA/'overnight/runs'


def verify(pid, fragment):
    info = process(pid)
    if info is None or fragment.encode() not in Path(f'/proc/{pid}/cmdline').read_bytes():
        raise RuntimeError(f'Expected process not found: {pid}, {fragment}')
    return info['start']


def main(controller, child, watchdog, number, deadline):
    old_start=verify(controller,'/overnight.py')
    child_start=verify(child,f'/{number:06}.py')
    watch_start=verify(watchdog,'/overnight_watchdog.py')
    assert process(controller)['state']=='T'
    assert process(child)['parent']==controller
    while live(child,child_start) and live(controller,old_start) and time.time()<deadline-20:
        time.sleep(10)
    if not live(controller,old_start) or time.time()>=deadline-20:
        return
    folder=DATA/str(number)
    # If training failed, let the original controller handle its return code.
    if not (folder/'provenance.json').is_file() or 'Unseen geometry' not in (folder/'index.html').read_text():
        os.kill(controller,signal.SIGCONT)
        print('Training did not complete; original controller resumed.',flush=True)
        return
    if live(watchdog,watch_start):
        os.kill(watchdog,signal.SIGTERM)
    # The training child is terminal. Only the suspended parent is stopped.
    os.kill(controller,signal.SIGKILL)
    while live(controller,old_start):
        time.sleep(.1)
    with (RUNS/'controller.log').open('a') as log:
        new=subprocess.Popen([sys.executable,'-u',str(HERE/'overnight.py'),str(deadline),'--resume'],
                             cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                             start_new_session=True)
    with (RUNS/'watchdog.log').open('a') as log:
        watch=subprocess.Popen([sys.executable,'-u',str(HERE/'overnight_watchdog.py'),str(new.pid),str(deadline)],
                               cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                               start_new_session=True)
    result=dict(old_controller=controller,new_controller=new.pid,new_watchdog=watch.pid,
                completed_training=number,deadline=deadline)
    (RUNS/'handoff.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('controller',type=int);p.add_argument('child',type=int)
    p.add_argument('watchdog',type=int);p.add_argument('number',type=int)
    p.add_argument('deadline',type=float)
    main(**vars(p.parse_args()))
