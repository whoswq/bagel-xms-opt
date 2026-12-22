"""Summarize GPU runs. A small residual in an intermediate block is not a pass."""
import json
import math
from pathlib import Path
import re
import sys
from statistics import median
from typing import NamedTuple


class Log(NamedTuple):
    name: str
    body: str

    def read_text(self):
        return self.body


def unpack(text):
    """Parse the verbatim, newline-terminated records saved by analyze_full."""
    parts = re.split(r'^@@ ([a-zA-Z0-9-]+\.txt)\n',text,flags=re.M)
    logs = {name:Log(name,body) for name,body in zip(parts[1::2],parts[2::2])}
    if parts[0] or len(logs)*2+1!=len(parts):
        raise ValueError('Malformed or duplicate log record')
    return logs


def read_samples(directory):
    """Small individual GPU runs, stored verbatim under their original names."""
    path = directory/'checks.txt'
    if path.is_file():
        return unpack(path.read_text())
    return {p.name:p for p in directory.glob('*.txt') if p.name not in ('job.txt','macros.txt')}


def run(path):
    text = path.read_text()
    blocks = [(int(a), float(b)) for a,b in re.findall(r'^block=\d+ count=(\d+) sigma_s=(\S+)',text,re.M)]
    timing = re.search(r'converged iterations=(\d+) restarts=(\d+) actions=(\d+) max_rms=(\S+)',text)
    energies = [float(e) for e in re.findall(r'^root=\d+ total=(\S+)',text,re.M)]
    result = dict(source=path.name, blocks=len(blocks), vectors=sum(a for a,b in blocks),
                  sigma_s=round(sum(b for a,b in blocks),6),
                  median_batch5_s=median(b for a,b in blocks if a==5),
                  device_used_sample_GiB=max(int(x) for x in re.findall(r'global_used=(\d+)',text))/2**30,
                  device_buffers_peak_GiB=max(int(x) for x in re.findall(r'allocated_peak=(\d+)',text))/2**30,
                  fallback='CUDA_CI_DAVIDSON_FALLBACK' in text, converged=False)
    for key in ('limit_bytes','scope_peak_bytes','rss_bytes','host_h2d','host_d2h',
                'requested','resident','selected','wall_s','total_s','ci_s','density_s'):
        val = re.search(r'\b'+key+r'=(\S+)',text)
        if val:
            result[key] = float(val[1]) if key.endswith('_s') else int(val[1])
    if 'probe failed:' in text:
        result['failure'] = text.split('probe failed: ')[1].splitlines()[0]
    elif timing and len(energies)==5 and 'average=' in text and float(timing[4])<1e-10:
        if 'exit_code=' in text and 'exit_code=0 ' not in text:
            raise ValueError('Failed run')
        if 'fp64_audit=1' not in text:
            raise ValueError('Missing FP64 residual check')
        if not all(map(math.isfinite,energies)) or sorted(energies)!=energies:
            raise ValueError('Invalid roots')
        result.update(converged=True, iterations=int(timing[1]), restarts=int(timing[2]),
                      rms=float(timing[4]), energies_Eh=energies, mean_Eh=math.fsum(energies)/5)
    else:
        raise ValueError(f'Incomplete {path}')
    return result


def compare(left,right):
    a,b = left['energies_Eh'],right['energies_Eh']
    errors = [abs(x-y) for x,y in zip(a,b)]
    gaps = [abs((a[i]-a[j])-(b[i]-b[j])) for i in range(5) for j in range(i)]
    return dict(first=left['source'],second=right['source'],max_energy_Eh=max(errors),
                max_gap_Eh=max(gaps), checks=15, failed=sum(x>1.e-9 for x in errors+gaps), abs_fallback=0)


def report(directory):
    names = ('frontier','resident30','host75','initial-recheck','warm75','warm30',
             'reduced','reduced-host','cap16','cap8')
    logs = read_samples(directory)
    runs = {name:run(logs[name+'.txt']) for name in names}
    pairs = [('reduced','reduced-host'),('host75','initial-recheck'),('warm75','warm30'),
             ('initial-recheck','cap16'),('initial-recheck','cap8')]
    comparisons = [compare(runs[a],runs[b]) for a,b in pairs]
    samples = (directory/'memory.tsv').read_text().splitlines()[1:]
    peak = 1024*max(int(row.split()[1]) for row in samples)
    if any(c['failed'] for c in comparisons):
        raise ValueError('Energy or gap discrepancy')
    for name in ('warm75','warm30','cap16','cap8'):
        r = runs[name]
        if r['scope_peak_bytes'] > r['limit_bytes']:
            raise ValueError(f'Over budget in {name}')
    return dict(runs=runs,comparisons=comparisons,concurrent_sample_rss_bytes=peak)


if __name__ == '__main__':
    if sys.argv[1:]:
        result = dict(runs=[run(Path(arg)) for arg in sys.argv[1:]])
    else:
        result = report(Path(__file__).resolve().parent/'results')
    print(json.dumps(result, indent=2, allow_nan=False))
