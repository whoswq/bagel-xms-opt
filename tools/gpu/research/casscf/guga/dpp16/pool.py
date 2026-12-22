"""Coordinate the per-scope hard limits of independent GPU jobs on one host."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import uuid


def live(entry):
    # Before systemd starts the scope the launching process owns the claim.
    # Once activated, retain the claim even if the launcher exits early.
    if 'scope' not in entry:
        return Path('/proc', str(entry['pid'])).exists()
    try:
        events = (Path(entry['scope'])/'cgroup.events').read_text().splitlines()
    except FileNotFoundError:
        return False
    return 'populated 0' not in events


@contextmanager
def ledger():
    path = Path(os.environ['GUGA_POOL_DIR']).resolve()
    total = int(os.environ['GUGA_POOL_BYTES'])
    if total <= 0:
        raise ValueError('Expected positive GUGA_POOL_BYTES')
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    state = path/'reservations.json'
    with (path/'reservations.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = json.loads(state.read_text()) if state.exists() else {}
        entries = {k:v for k,v in previous.items() if live(v)}
        if any(v['total'] != total for v in entries.values()):
            raise ValueError('Inconsistent active GUGA_POOL_BYTES')
        yield entries, total
        if sum(v['bytes'] for v in entries.values()) > total:
            raise ValueError('Overcommitted host memory pool')
        tmp = state.with_suffix('.tmp')
        tmp.write_text(json.dumps(entries))
        tmp.replace(state)


def reserve(request):
    if not ({'GUGA_POOL_BYTES', 'GUGA_POOL_DIR'} & os.environ.keys()):
        return request
    if not os.environ.get('GUGA_POOL_DIR') or not os.environ.get('GUGA_POOL_BYTES'):
        raise ValueError('Specify both GUGA_POOL_DIR and GUGA_POOL_BYTES')
    key = uuid.uuid4().hex
    with ledger() as (entries,total):
        available = total - sum(x['bytes'] for x in entries.values())
        grant = min(request,available)
        if grant < os.sysconf('SC_PAGE_SIZE'):
            raise ValueError('No unreserved host memory')
        entries[key] = dict(pid=os.getpid(), bytes=grant, total=total)
    os.environ['GUGA_CLAIM'] = key
    print(f'pool_bytes={total} request_bytes={request} granted_bytes={grant}',flush=True)
    return grant


def activate(scope, cap):
    if 'GUGA_POOL_DIR' not in os.environ:
        return
    with ledger() as (entries,_):
        entry = entries[os.environ.pop('GUGA_CLAIM')]
        if 'scope' in entry or not 0 < cap <= entry['bytes']:
            raise ValueError('Invalid host memory reservation')
        entry.update(scope=str(scope),bytes=cap)
