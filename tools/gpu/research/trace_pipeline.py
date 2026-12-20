"""Measure warm DF contractions in a single-rank Nsight Systems CUDA SQLite export."""
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys


def merged(intervals):
    result = []
    for a, b in sorted(intervals):
        if result and result[-1][1] >= a:
            result[-1] = result[-1][0], max(result[-1][1], b)
        else:
            result.append((a, b))
    return result


def casscf(path):
    """Count device work within each NVTX range, excluding overlapping time once."""
    uri = Path(path).resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as db:
        spans = list(db.execute("SELECT text,start,end FROM NVTX_EVENTS WHERE text LIKE 'cas/%'"))
        kernels = list(db.execute(
            "SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "JOIN StringIds s ON k.demangledName=s.id"))
        copies = list(db.execute("SELECT start,end,copyKind,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY"))
    ranges = {}
    for label, a, b in spans:
        if b is None or b <= a:
            raise ValueError('incomplete NVTX range')
        ranges.setdefault(label[4:], []).append((a, b))
    if not kernels or len(ranges.get('solve', [])) != 1 or 'micro' not in ranges:
        raise ValueError('expected an instrumented single CASSCF calculation')

    def ms(intervals):
        return round(sum(b-a for a, b in intervals)/1e6, 4)

    result = {}
    for label, windows in sorted(ranges.items()):
        def clipped(events):
            return merged((max(a, s), min(b, e)) for s, e in windows
                          for a, b in events if a < e and b > s)
        compute = clipped([(a, b) for a, b, _ in kernels])
        dma = clipped([(a, b) for a, b, kind, _ in copies if kind in (1, 2)])
        row = dict(count=len(windows), duration_ms=ms(windows), kernel_union_ms=ms(compute),
                   host_copy_union_ms=ms(dma), overlap_ms=round(overlap(compute, dma)/1e6, 4))
        if label in ('micro', 'denom'):
            # Several distinct kernels share the short name "multiply".
            groups = defaultdict(list)
            for a, b, full in kernels:
                name = full.split('<', 1)[0].split('(', 1)[0].split()[-1]
                groups[name].append((a, b))
            top = sorted(((k, ms(clipped(v))) for k, v in groups.items()), key=lambda x: -x[1])
            row['top_kernel_union_ms'] = {k: v for k, v in top[:5] if v}
        for key, kind in [('h2d', 1), ('d2h', 2), ('d2d', 8)]:
            # Attribute a transfer's full payload to the range containing its start.
            row[key+'_bytes'] = sum(size for a, _, k, size in copies if k == kind
                                    and any(s <= a < e for s, e in windows))
        result[label] = row
    return result


def overlap(first, second):
    """Intersect two sorted sequences of disjoint intervals."""
    j = total = 0
    for a, b in first:
        while j < len(second) and second[j][1] <= a:
            j += 1
        i = j
        while i < len(second) and second[i][0] < b:
            total += min(b, second[i][1]) - max(a, second[i][0])
            i += 1
    return total


def analyze(path):
    uri = Path(path).resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as db:
        data = list(db.execute(
            "SELECT start,end,streamId,s.value,d.value FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "JOIN StringIds s ON k.shortName=s.id JOIN StringIds d ON k.demangledName=d.id ORDER BY start"))
        copies = list(db.execute(
            "SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=1 ORDER BY start"))
    starts = [(a, stream) for a, _, stream, name, _ in data if name == 'fold']
    stops = [b for _, b, _, name, _ in data if name == 'assemble']
    if len(stops) != len(starts) or len(stops) < 3:
        raise ValueError('expected complete pipeline J/K builds')
    times = Counter()
    # Skip fractional guess and first occupied build, as in analyze.py.
    for i in range(2, len(starts)):
        begin, main = starts[i]
        end = stops[i]
        if not stops[i-1] <= begin < end:
            raise ValueError('overlapping or incomplete J/K builds')
        stage = 'H'
        primary, jstream = [], []
        seen = set()
        for a, b, stream, name, full in data:
            if a < begin or b > end:
                continue
            if stream != main:
                jstream.append((a, b))
                times['J stream'] += b-a
                continue
            primary.append((a, b))
            direct = '::load_mma::multiply<' in full
            restore = '::rhf_gram::restore(' in full
            if direct:
                key = 'H fused'
                seen.add('H')
            elif restore:
                key = 'K CRT'
            elif '::rhf_gram::encode_half<' in full:
                key = 'K encoding'
            elif '::rhf_gram::panels(' in full:
                key = 'K setup'
            elif '::load_mma::pack_pairs(' in full:
                key = 'H encoding'
            elif name in ('fold', 'assemble', 'inflate', 'transpose_blocks', 'packed_encode', 'encode_scaled'):
                key = name
            elif name == 'Kernel2' and 'gemm_s8_' in full:
                key = stage + ' MMA'
                seen.add(stage)
            elif name.startswith(('scaling', 'calc_sft')):
                key = stage + ' encoding'
            elif name.startswith(('mod_', 'undo_scaling')):
                key = stage + ' CRT'
            else:
                key = 'other'
            times[key] += b-a
            if name == 'transpose_blocks' or direct:
                stage = 'K'
            elif stage == 'K' and (name.startswith('undo_scaling') or restore):
                stage = 'H'
        if seen != {'H', 'K'} or stage != 'H':
            raise ValueError('unrecognized INT8 kernels or incomplete H/K sequence')
        dma = [(max(a, begin), min(b, end)) for a, b in copies if a < end and b > begin]
        times['H2D'] += sum(b-a for a, b in dma)
        times['H2D overlap main'] += overlap(dma, primary)
        times['J overlap main'] += overlap(jstream, primary)
        times['main gaps'] += end-begin-sum(b-a for a, b in primary)
        times['elapsed'] += end-begin
    return {k: round(v/1e6/(len(starts)-2), 3) for k, v in times.items()}


if __name__ == '__main__':
    if sys.argv[1:2] == ['--casscf']:
        path, = sys.argv[2:]
        print(json.dumps(casscf(path), indent=2))
    else:
        print(json.dumps({p: analyze(p) for p in sys.argv[1:]}, indent=2))
