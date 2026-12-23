"""Build a single-card V2 profile from an XMS joint sample and its Nsight Systems replay."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

from tools.gpu.bench.timings import records, require, timings


def union(intervals):
    """Elapsed nanoseconds with any activity, accounting for concurrent streams."""
    first = last = None
    busy = 0
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if first is None:
            first = last = a
        busy += max(0, b - max(a, last))
        last = max(last, b)
    require(busy > 0, 'No CUDA activity')
    return last - first, busy


def trace(db):
    events, devices = [], set()
    for table in ('KERNEL', 'MEMSET', 'MEMCPY'):
        query = f'SELECT deviceId,start,end FROM CUPTI_ACTIVITY_KIND_{table}'
        for device, a, b in db.execute(query):
            devices.add(device)
            events.append((a, b))
        if table == 'KERNEL':
            _, kernels = union(events)
    require(len(devices) == 1, 'Expected a single-device timeline')
    span, busy = union(events)
    report = dict(span_s=span*1e-9, active_s=busy*1e-9, kernel_s=kernels*1e-9,
                  idle_s=(span-busy)*1e-9, active_fraction=busy/span)
    # Clip all CPU threads to the device span. Runtime waiting on busy
    # streams must not be counted again as a device idle interval.
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_RUNTIME'").fetchone():
        first = min(a for a, b in events if b > a)
        last = first + span
        calls = db.execute('SELECT start,end FROM CUPTI_ACTIVITY_KIND_RUNTIME')
        events.extend((max(first, a), min(last, b)) for a, b in calls)
        _, combined = union(events)
        report.update(idle_in_runtime_s=(combined-busy)*1e-9,
                      idle_outside_runtime_s=(span-combined)*1e-9)
    # CUPTI copy kinds 1 and 2 are HtoD and DtoH. Per-direction effective
    # rates are ratios of summed bytes and durations, not peak link speeds.
    for kind, name in [(1, 'h2d'), (2, 'd2h')]:
        size, ns = db.execute('SELECT sum(bytes),sum(end-start) FROM CUPTI_ACTIVITY_KIND_MEMCPY '
                              'WHERE copyKind=? AND end>start', (kind,)).fetchone()
        require(size and ns, 'Missing ' + name + ' transfers')
        report[name+'_GBs'] = size/ns
        report[name+'_bytes'] = size
    return report


def build(text, tile, activity):
    hw, = records(text, 'CUDA_CAS_DEVICE')
    request, = records(text, 'GPU_REQUEST')
    graphs = [g for g in records(text, 'CASPT2_GPU_COST') if g['calibrated']]
    require(graphs, 'No calibrated derivative batches')
    require(all(0 < g['peak'] <= g['budget'] for g in graphs), 'Invalid graph memory accounting')
    def dimension(key):
        value, = re.findall(r'^\s*\*\s+' + key + r'\s*:\s*(\d+)\s*$', text, re.M)
        return int(value)
    frozen = re.findall(r'\* freezing (\d+) orbitals?', text)
    require(len(frozen) <= 1, 'Expected a single XMS reference')
    closed = dimension('nclosed') - (int(frozen[0]) if frozen else 0)
    require(closed >= 0 and tile > 0, 'Invalid closed space or tile size')
    profile = {key: hw[key] for key in ('sm', 'copy_GBs', 'fp64_GFLOPs', 'int8_GOPs', 'launch_us')}
    if hw.get('l2_bytes', 0) > 0:
        profile['l2_bytes'] = hw['l2_bytes']
    profile.update(precision=request['precision'], n_closed=closed, n_active=dimension('nact'),
                   n_virt=dimension('nvirt'), tile_size=tile, available_bytes=min(g['budget'] for g in graphs),
                   link_GBs=min(activity['h2d_GBs'], activity['d2h_GBs']))
    totals = {key: sum(g[key] for g in graphs) for key in
              ('flops', 'gemm_bytes', 'pack_bytes', 'upload', 'download', 'native_us', 'candidate_us',
               'products', 'candidates', 'probes', 'int8_calls', 'rejected')}
    totals.update(max_batch_bytes=max(g['peak'] for g in graphs),
                  fp64_flop_per_byte=hw['fp64_GFLOPs']/hw['copy_GBs'],
                  raw_int8_op_per_byte=hw['int8_GOPs']/hw['copy_GBs'],
                  transfer_model_s=(totals['upload']/activity['h2d_GBs'] +
                                    totals['download']/activity['d2h_GBs'])*1.e-9)
    timers = timings(text, ['energy', 'gradient', 'nac'])['stages_s']
    # Do not add these timers. Some modes nest phases or move work between them.
    stages = {name: sum(values) for name, values in timers.items() if name.startswith(
        ('CASPT2 energy evaluation', 'CASPT2 lambda equation', 'Correlated density matrix',
         'CI derivative evaluation', 'Fused direct4', 'Yrs evaluation', 'Z-CASSCF solution',
         'CASPT2_RDM_PROFILE.diagonalize', 'Effective densities', 'Gradient integral contraction'))}
    return dict(**profile, trace=activity, graph=totals, stages_s=stages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sample', type=Path, help='Directory with run.log and input.json')
    parser.add_argument('sqlite', type=Path, help='nsys export -t sqlite for this input and backend')
    args = parser.parse_args()
    config = json.loads((args.sample/'input.json').read_text())
    method, = config['bagel'][-1]['method']
    with closing(sqlite3.connect(args.sqlite.resolve().as_uri()+'?mode=ro', uri=True)) as db:
        activity = trace(db)
    data = build((args.sample/'run.log').read_text(), method['smith']['maxtile'], activity)
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
