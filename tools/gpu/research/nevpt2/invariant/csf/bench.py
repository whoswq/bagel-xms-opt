"""Single-device experiments on a fresh standard reference, outside accepted benchmarks."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import numpy as np

from tools.gpu.bench.cases import CASES, DEFAULT, ROOT
from tools.gpu.bench.prepare import job, write
from tools.gpu.bench.run import launch, settings
from .difference import central

# Match the geometry reader in src/util/constants.h.
BOHR_TO_ANGSTROM = 0.52917721067


def displaced(spec, coordinate, step):
    data = deepcopy(spec)
    mol = data["bagel"][0]
    xyz = mol["geometry"][coordinate // 3]["xyz"]
    xyz[coordinate % 3] += step * (BOHR_TO_ANGSTROM if mol.get("angstrom", False) else 1.0)
    return data


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=DEFAULT)
    parser.add_argument("build", type=Path, help="directory with native.so and graph.so")
    parser.add_argument("output", type=Path)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--xms", action="store_true")
    parser.add_argument("--derivative", choices=["gradient", "both"])
    parser.add_argument("--step", type=float, default=2.0e-4)
    args = parser.parse_args()
    tables = args.tables.resolve(strict=True)
    base = job(args.name, "casscf", ["energy"], "gpu", tables=tables)
    frozen = CASES[args.name]["frozen"]
    wave = args.derivative == "both"
    closed = (CASES[args.name]["electrons"] - base["bagel"][2]["nelec"]) // 2
    if wave and frozen != closed:
        parser.error("the numerical coupling requires all closed orbitals to be frozen")
    if not 0 < args.step < np.inf or not args.device.isdigit():
        parser.error("expected a positive step in bohr and one physical GPU index")
    native = str((args.build / "native.so").resolve(strict=True))
    env = settings(4, args.device)
    env["BAGEL_GUGA_LIBRARY"] = str((args.build / "graph.so").resolve(strict=True))
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    out = args.output.resolve()
    out.mkdir(parents=True)

    def run(folder, module, *extra):
        cmd = [sys.executable, "-Bu", "-m", f"{__package__}.{module}", native, *map(str, extra)]
        write(
            folder / "meta.json",
            dict(command=cmd, device=args.device, affinity=sorted(os.sched_getaffinity(0))),
        )
        record = launch(cmd, folder, env)
        write(folder / "exit.json", record)
        if record["code"] != 0:
            raise RuntimeError(f"failed {module}, see {folder}/run.log")

    def point(label, spec):
        path = out / label
        ref = path / "ref"
        calc = path / "calc"
        ref.mkdir(parents=True)
        calc.mkdir()
        write(ref / "input.json", spec)
        run(ref, "prepare", *(["--xms"] if label == "center" and args.xms else []))
        if "Second-order optimization converged." not in (ref / "run.log").read_text():
            raise RuntimeError(f"unconverged reference in {ref}")
        run(calc, "run", ref, "--frozen", frozen, "--device", "cuda", *(["--wave"] if wave else []))
        e = np.asarray(read(calc / "post.json")["result"]["energies"])
        if args.derivative and (len(e) < 2 or np.min(np.diff(e[:3])) <= 1.0e-7):
            raise ValueError("unresolved S0/S1 or S1/S2 gap")
        if not wave or label == "center":
            return e, None
        cross = path / "cross"
        cross.mkdir()
        run(
            cross,
            "difference",
            out / "center/ref/input.json",
            out / "center/calc/wave.npz",
            ref / "input.json",
            calc / "wave.npz",
            "--device",
            "cuda",
        )
        return e, read(cross / "overlap.json")

    energies, _ = point("center", base)
    print("CSF_ENERGIES", energies, flush=True)
    if args.derivative:
        gradients, couplings, residuals = [], [], []
        for i in range(3 * len(base["bagel"][0]["geometry"])):
            minus, sm = point(f"{i}-", displaced(base, i, -args.step))
            plus, sp = point(f"{i}+", displaced(base, i, args.step))
            gradients.append((plus[1] - minus[1]) / (2 * args.step))
            if wave:
                value, residual = central(sm, sp, args.step)
                couplings.append(value)
                residuals.append(residual)
        write(
            out / "derivatives.json",
            dict(
                step_bohr=args.step,
                gradient_s1=gradients,
                nac_01=couplings or None,
                symmetric_residual=residuals or None,
            ),
        )
    if args.xms:
        path = out / "xms"
        path.mkdir()
        full = job(args.name, "xms-caspt2", ["energy"], "gpu", tables=tables)
        if full["bagel"][:-1] != base["bagel"]:
            raise ValueError("XMS reference settings differ")
        write(path / "smith.json", dict(smith=full["bagel"][-1]))
        run(path, "xms", out / "center/ref")


if __name__ == "__main__":
    main()
