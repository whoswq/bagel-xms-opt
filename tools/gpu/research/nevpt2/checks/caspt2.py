"""Compare stock and V2 CASPT2 queues on a shared archived reference."""
import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import re
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import TOL, launch, read_log, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("smith", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--roots", type=int, default=3)
    args = parser.parse_args()
    require(args.roots > 0, "invalid root count")
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "ref.archive").symlink_to(args.archive.resolve(strict=True))
        for mode in (0, 2):
            name = f"queue{mode}"
            options = dict(enabled=True, auto_codegen=mode, caspt2_iter_profile=True)
            job = dict(bagel=[dict(title="load_ref", file="ref"),
                              dict(title="smith", method="caspt2", ms=True, xms=True, sssr=True,
                                   shift=.2, shift_imag=True, frozen=True, thresh=1.e-10,
                                   maxtile=24, maxiter=200, smith_opt=options)])
            launch(args.smith.resolve(), folder, name, job)
            text, _ = read_log(folder, name)
            matches = re.findall(r'CASPT2_ENERGY_FULLPREC state=(\d+) E=(\S+)', text)
            energies = {int(i): float(e) for i, e in matches}
            require("METHOD: SMITH" in text and len(matches) == args.roots and
                    sorted(energies) == list(range(args.roots)) and
                    all(math.isfinite(e) for e in energies.values()), "missing or invalid CASPT2 root")
            results[name] = [energies[i] for i in range(args.roots)]
    a, b = results.values()
    states = [abs(x-y) for x, y in zip(a, b)]
    gaps = [abs((a[i]-a[j])-(b[i]-b[j])) for i, j in combinations(range(args.roots), 2)]
    results.update(state_differences=states, gap_differences=gaps, tolerance_Eh=TOL,
                   failed=sum(x > TOL for x in states+gaps), abs_fallback=0)
    print(json.dumps(results, indent=2, allow_nan=False))
    return int(results['failed'] != 0)


if __name__ == '__main__':
    sys.exit(main())
