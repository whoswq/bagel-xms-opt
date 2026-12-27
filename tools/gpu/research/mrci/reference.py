#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Export a converged BAGEL singlet CSF reference for MR-CISD +Q.

Use one CUDA rank and a fresh output directory. Pass --no-archive to
keep only the NPZ reference and diagnostics.
"""
import argparse
import json
from math import comb
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


def checked_input(args):
    job = json.loads(args.input.read_text())
    blocks = job["bagel"]
    if [b["title"] for b in blocks] != ["molecule", "hf", "active_guess", "casscf"]:
        raise ValueError("Expected molecule, hf, active_guess and casscf")
    mol, hf, guess, cas = blocks
    n = guess["nact"]
    if not (4 <= n <= 16 and n % 2 == 0 and guess["nelec"] == n and cas.get("nspin", 0) == 0):
        raise ValueError("Direct CSF requires a half-filled singlet with 4 to 16 active orbitals")
    if args.nfrozen < 0:
        raise ValueError("nfrozen must be nonnegative")
    if guess.get("diagnostics", "") not in ("", "guess.json"):
        raise ValueError("Use guess.json for active_guess diagnostics")
    if hf.get("charge", 0) != cas.get("charge", 0):
        raise ValueError("HF and CAS charges differ")
    # Request numerical evidence without modifying method or thresholds.
    hf["report_scf"] = True
    cas.setdefault("casscf_opt", {})["profile"] = True
    return job, str(args.nfrozen)


def record(log, key):
    matches = re.findall(r"^\s*" + key + r" ([^\n]+)", log, re.MULTILINE)
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {key} record")
    return dict(word.split("=", 1) for word in matches[0].split() if "=" in word)


def check_reference(log):
    if record(log, "DIRECT_CSF")["det_vectors"] != "0":
        raise RuntimeError("Unexpected determinant expansion")
    rhf, result = record(log, "RHF_THRESH"), record(log, "RHF_RESULT")
    cas = record(log, "CAS_THRESH")
    for norm, target in [(result["residual"], rhf["scf"]), (cas["orbital_rms"], cas["orbital"]),
                         (cas["fci_rms"], cas["fci"])]:
        if not 0.0 <= float(norm) <= float(target) < np.inf:
            raise RuntimeError("Reference did not converge")


def orthogonal(matrix, metric=None):
    gram = matrix.T @ (matrix if metric is None else metric @ matrix)
    if not np.linalg.norm(gram - np.eye(len(gram))) < 1.0e-8:
        raise ValueError("Nonorthogonal or nonfinite coefficients")


def export_reference(filename, blocks, frozen):
    mol, _, guess, cas = blocks
    with filename.open("rb") as f:
        n, q, m, nc, a, nv, ne, rows, ns = map(int, np.fromfile(f, "=i8", 9))
        if (min(n, q, m, rows, ns) < 1 or not 0 <= frozen <= nc or nv < 0 or nc + a + nv != m
                or a != guess["nact"] or ne != guess["nelec"] or ns != cas.get("nstate", 1)):
            raise ValueError("Inconsistent reference dimensions")
        half = ne // 2
        if rows != comb(a, half)**2 - comb(a, half-1)*comb(a, half+1):
            raise ValueError("Inconsistent singlet CSF count")
        size = 9 + 2 + ns + n*m + rows*ns + 2*n*n + q*q + q*n*n + rows
        if filename.stat().st_size != 8*size:
            raise ValueError("Unexpected length of AO export")

        def get(*shape):
            return np.fromfile(f, "=f8", int(np.prod(shape))).reshape(shape, order="F")

        angstrom, enuc = get(2)
        energies, mo, ci = get(ns), get(n, m), get(rows, ns)
        h, overlap, w = get(n, n), get(n, n), get(q, q)
        # BAGEL stores the auxiliary index first in Fortran order.
        raw = np.memmap(filename, mode="r", dtype="=f8", offset=f.tell(), shape=(q, n*n), order="F")
        f.seek(raw.nbytes, 1)
        paths = np.fromfile(f, "=u8", rows)
    if not np.isfinite(enuc) or not np.isfinite(energies).all():
        raise ValueError("Nonfinite reference energies")
    orthogonal(mo, overlap)
    orthogonal(ci)
    h1 = mo.T @ h @ mo
    if not np.linalg.norm(h1-h1.T) < 1.0e-8:
        raise ValueError("Invalid one-electron integrals")
    df = np.empty((q, m, m))
    tile = max(1, (32 << 20) // (8*n*n))
    for start in range(0, q, tile):
        sl = slice(start, start + tile)
        factors = (w[sl] @ raw).reshape(-1, n, n, order="F")
        df[sl] = mo.T @ (np.ascontiguousarray(factors) @ mo)
        if not np.linalg.norm(df[sl]-df[sl].swapaxes(1, 2)) < 1.0e-8:
            raise ValueError("Invalid DF factors")
    xyz = np.array([g["xyz"] for g in mol["geometry"]], dtype=float) * angstrom
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Invalid input geometry")
    return dict(atoms=[g["atom"] for g in mol["geometry"]], xyz_angstrom=xyz,
                nclosed=nc, nfrozen=frozen, nact=a, nvirt=nv, nelec_active=ne,
                enuc=enuc, h1=h1, df=df, mo=mo, overlap=overlap, e_cas=energies,
                ci=ci, paths=paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--driver", type=Path, required=True)
    prepare.add_argument("--input", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--nfrozen", type=int, required=True)
    prepare.add_argument("--no-archive", action="store_true",
                         help="Only export the NPZ reference and diagnostics, without a BAGEL restart")
    args = parser.parse_args()
    driver = args.driver.resolve(strict=True)
    job, value = checked_input(args)
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    text = json.dumps(job, indent=2, allow_nan=False) + "\n"
    (dest/"input.json").write_text(text)
    logfile = dest/"run.log"
    with TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp)
        (stage/"input.json").write_text(text)
        with logfile.open("w") as log:
            mode = "prepare-npz" if args.no_archive else "prepare"
            subprocess.run([driver, mode, value], cwd=stage, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        evidence = logfile.read_text()
        check_reference(evidence)
        arrays = export_reference(stage/"data.bin", job["bagel"], args.nfrozen)
        np.savez(stage/"reference.npz", **arrays)
        outputs = ["reference.npz"]
        if not args.no_archive:
            outputs.append("reference.archive")
        if (stage/"guess.json").is_file():
            outputs.append("guess.json")
        for name in outputs:
            (stage/name).rename(dest/name)
    print(dest, "energies (Eh)", *(f"{e:.15f}" for e in arrays["e_cas"]))


if __name__ == "__main__":
    main()
