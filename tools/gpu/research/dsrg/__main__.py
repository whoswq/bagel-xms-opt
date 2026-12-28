# SPDX-License-Identifier: GPL-3.0-or-later
"""Equal-weight SA-DSRG-MRPT2c on a native MR-CISD CSF reference."""
import argparse
import json
from pathlib import Path

import numpy as np

from .solver import solve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--s", type=float, default=0.5, help="flow parameter in Eh^(-2)")
    parser.add_argument("--max-mib", type=int, default=2048, help="per-stage scratch target in MiB")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new result path")
    with np.load(args.input, allow_pickle=False) as ref:
        result = solve(ref, s=args.s, backend=args.backend, max_mib=args.max_mib)
    report = json.dumps(result, default=lambda a: a.tolist(), allow_nan=False, indent=2)
    with args.output.open("x") as f:
        print(report, file=f)
    print(result["method"], result["backend"], "E / Eh", result["energies"])
    print("gaps / eV", result["gap_eV"], "seconds", result["total_seconds"])


if __name__ == "__main__":
    main()
