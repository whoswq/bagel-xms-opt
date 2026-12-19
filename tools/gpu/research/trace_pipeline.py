"""Measure warm DF contractions in a single-rank Nsight Systems CUDA SQLite export."""
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys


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
    print(json.dumps({p: analyze(p) for p in sys.argv[1:]}, indent=2))
