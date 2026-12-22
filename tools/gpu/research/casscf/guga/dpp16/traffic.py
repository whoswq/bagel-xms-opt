"""Replay streamed Davidson H2D traffic at fixed layout and iteration history.

Run python3 -B traffic.py results/full/macros.txt to check the saved run.
Only the setting recorded in each log is measured. The other byte count is
a prediction for the same panels, excluding initial vectors and CI audits.
"""
import json
from pathlib import Path
import re
import sys
from summary import unpack


def traffic(path):
    """Return (bytes_without_tail_reuse, bytes_with_tail_reuse) for one CI log."""
    text = path.read_text()

    def one(pattern):
        matches = re.findall(pattern, text, re.M)
        if len(matches) != 1:
            raise ValueError(f'{path}: expected one {pattern}')
        return matches[0]

    rows, roots = map(int, one(r'^n=\d+ rows=(\d+) states=(\d+) '))
    cap, q, h = map(int, one(r'^stream capacity=(\d+) keep_q=(\d+) keep_h=(\d+) '))
    widths = [int(c) for c in re.findall(r'^block=\d+ count=(\d+) .* fp64_audit=0\b', text, re.M)]
    resets = {int(k) for k in re.findall(r'^refine iteration=(\d+) ', text, re.M)}
    if (len(widths) != int(one(r'^converged iterations=(\d+) ')) or
            not widths or widths[0] != roots or not all(0 < c <= roots for c in widths) or
            not 0 < roots <= min(q, h) <= max(q, h) <= cap-roots):
        raise ValueError(f'{path}: invalid streamed Davidson history')

    old = previous = loaded = saved = 0
    for step, count in enumerate(widths):
        if step in resets:  # Recompute all roots at higher precision.
            old = previous = 0
        if old + count > cap:  # Ritz collapse retains root images.
            old, previous = roots, 0
        spill = max(0, old-q)
        tail = max(0, spill-2*roots)  # Two output panels already cache Q.
        loaded += spill + 3*tail + max(0, old-h)
        # Newest spill carried over, suffix reused on the second pass,
        # spare Q/HQ columns also reused in projection and rotation.
        suffix = min(roots, tail)
        head = min(roots-count, tail-suffix)
        saved += min(spill, previous) + suffix + 2*min(roots-count, suffix) + 3*head
        old += count
        previous = count

    base, reduced = loaded*rows*8, (loaded-saved)*rows*8
    enabled = 'tail_saved_h2d=' in text
    if (int(one(r'^host_h2d=(\d+) ')) != (reduced if enabled else base) or
            (enabled and int(one(r'^tail_saved_h2d=(\d+)\b')) != base-reduced)):
        raise ValueError(f'{path}: replay disagrees with device transfer counters')
    return base, reduced


if __name__ == '__main__':
    if not sys.argv[1:]:
        raise SystemExit('usage: python3 -B traffic.py CI_LOG [CI_LOG ...]')
    inputs = []
    for path in map(Path,sys.argv[1:]):
        if path.name=='macros.txt':
            inputs.extend(log for name,log in unpack(path.read_text()).items() if name.endswith('-ci.txt'))
        else:
            inputs.append(path)
    base, reduced = map(sum, zip(*(traffic(path) for path in inputs)))
    print(json.dumps(dict(logs=len(inputs), without_bytes=base, with_bytes=reduced,
                          saved_pct=round(100*(base-reduced)/base, 3) if base else 0.0)))
