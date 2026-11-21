"""Event-wait for our already-running supervisor, without restarting or polling it."""
from __future__ import annotations
import json
import os
from pathlib import Path
import select
import subprocess

root = Path(__file__).resolve().parents[1]
unit = 'fl-wz-classical-si-fresh-v4-20261118.service'
value = subprocess.run(['systemctl', '--user', 'show', unit, '-p', 'MainPID', '--value'], capture_output=True, text=True, check=True).stdout.strip()
pid = int(value or 0)
if pid:
    try:
        descriptor = os.pidfd_open(pid)
    except ProcessLookupError:
        descriptor = None
    if descriptor is not None:
        poll = select.poll()
        poll.register(descriptor, select.POLLIN)
        poll.poll()
        os.close(descriptor)
state = json.loads((root / 'results/final_fresh_v4_control/supervisor.json').read_text())
print(json.dumps({'supervisor': state, 'queue_complete': (root / 'results/queue_complete.json').exists(),
    'reports': [str(p) for p in root.glob('results/*v4/report/summary.json')]}, indent=2), flush=True)
