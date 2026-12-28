#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate a direct singlet CSF reference or run XMS using its research archive.

Run reference.py prepare --driver ./reference --input cas.json --nfrozen 4 --output ref
and reference.py xms --driver ./reference --input mm.json --archive ref/reference.archive
--output mm. Both commands require a new output directory. Use a single CUDA rank
and load only trusted archives produced by the same driver and BAGEL build.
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
    if args.command == "prepare":
        blocks = job["bagel"]
        if [b["title"] for b in blocks] != ["molecule", "hf", "active_guess", "casscf"]:
            raise ValueError("Expected molecule, hf, active_guess and casscf")
        mol, hf, guess, cas = blocks
        n = guess["nact"]
        ne = guess["nelec"]
        if not (type(n) is int and type(ne) is int and 2 <= n <= 16 and
                2 <= ne <= 2*n and ne % 2 == 0 and cas.get("nspin", 0) == 0):
            raise ValueError("Expected 2 to 16 active orbitals and a positive even singlet occupation")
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
    if "bagel" in job:
        if len(job["bagel"]) != 1:
            raise ValueError("Only one smith block is accepted with --archive")
        job = job["bagel"][0]
    smith = job.get("smith", job)
    if smith.get("title") != "smith" or smith.get("method") != "caspt2" or "ncore" not in smith:
        raise ValueError("Expected a smith CASPT2 block with explicit ncore")
    if smith["ncore"] and not smith.get("frozen", True):
        raise ValueError("A positive ncore conflicts with frozen=false")
    if not smith.get("convergence_throw", True):
        raise ValueError("XMS requires convergence_throw=true")
    opt = smith["smith_opt"]
    if opt.get("precision") != "fp64":
        raise ValueError("Direct XMS requires smith_opt.precision=fp64")
    opt["caspt2_iter_profile"] = True
    archive = args.archive.resolve(strict=True)
    if archive.suffix != ".archive":
        raise ValueError("Expected a direct CSF .archive file")
    return {"smith": smith}, str(archive.with_suffix(""))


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


def transform_one(h, mo):
    """Transform a verified symmetric AO operator, including diffuse bases."""
    if not np.allclose(h, h.T, atol=1.e-12, rtol=0.) or not np.isfinite(h).all():
        raise ValueError("Non-Hermitian AO one-electron integrals")
    h1 = mo.T @ h @ mo
    # Check the skew against the componentwise forward-error scale of the
    # two GEMMs before restoring the exact symmetry of a congruence.
    if not np.isfinite(h1).all():
        raise ValueError("Nonfinite MO one-electron integrals")
    skew = np.abs(h1-h1.T)
    if skew.max() > 1.e-10:
        amp = np.abs(mo)
        bound = amp.T @ (np.abs(h-h.T)+8*len(h)*np.finfo(float).eps*np.abs(h)) @ amp
        if np.any(skew > np.maximum(bound, 1.e-10)):
            raise ValueError("Inconsistent MO one-electron integrals")
    return (h1+h1.T)*0.5


def export_reference(filename, blocks, frozen, *, raw_ao=False, orbitals_only=False):
    """Read the direct-CSF bridge. Only the explicit orbital import accepts
    a prepare-orbitals file with no metric or three-center integral blocks.
    """
    if raw_ao and orbitals_only:
        raise ValueError("raw_ao and orbitals_only are mutually exclusive")
    mol, _, guess, cas = blocks
    with filename.open("rb") as f:
        n, q, m, nc, a, nv, ne, rows, ns = map(int, np.fromfile(f, "=i8", 9))
        if (min(n, q, m, rows, ns) < 1 or not 0 <= frozen <= nc or nv < 0 or nc + a + nv != m
                or a != guess["nact"] or ne != guess["nelec"] or ns != cas.get("nstate", 1)):
            raise ValueError("Inconsistent reference dimensions")
        half = ne // 2
        if rows != comb(a, half)**2 - comb(a, half-1)*comb(a, half+1):
            raise ValueError("Inconsistent singlet CSF count")
        size = 9 + 2 + ns + n*m + rows*ns + 2*n*n + rows
        nbytes = filename.stat().st_size
        full = nbytes == 8*(size + q*q + q*n*n)
        if not full and not (orbitals_only and nbytes == 8*size):
            raise ValueError("Unexpected length of AO export")

        def get(*shape):
            return np.fromfile(f, "=f8", int(np.prod(shape))).reshape(shape, order="F")

        angstrom, enuc = get(2)
        energies, mo, ci = get(ns), get(n, m), get(rows, ns)
        h, overlap = get(n, n), get(n, n)
        raw = None
        if full:
            if orbitals_only:
                f.seek(8*q*q, 1)
            else:
                w = get(q, q)
            # BAGEL stores the auxiliary index first in Fortran order.
            pos = f.tell()
            raw = np.memmap(f, mode="r", dtype="=f8", offset=pos, shape=(q, n*n), order="F")
            f.seek(pos+raw.nbytes)
        paths = np.fromfile(f, "=u8", rows)
    if not np.isfinite(enuc) or not np.isfinite(energies).all():
        raise ValueError("Nonfinite reference energies")
    orthogonal(mo, overlap)
    orthogonal(ci)
    h1 = transform_one(h, mo)
    if orbitals_only:
        return dict(h1=h1, hcore=h, overlap=overlap, enuc=enuc, nclosed=nc, nfrozen=frozen,
                    nact=a, nelec_active=ne, e_cas=energies, ci=ci, mo=mo, paths=paths,
                    naux=q, raw=raw.T.reshape(n, n, q) if full else None)
    if raw_ao:
        # Only valid for the lifetime of the bridge buffer. This branch
        # avoids allocating an additional Q x nMO x nMO array.
        return dict(h1=h1, enuc=enuc, nclosed=nc, nfrozen=frozen, nact=a,
                    nelec_active=ne, e_cas=energies, ci=ci, mo=mo,
                    raw=raw.T.reshape(n, n, q), whitener=w)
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


def export_xms(filename, job, log):
    ns = int(record(log, "DIRECT_CSF")["roots"])
    if not 2 <= ns <= 16 or filename.stat().st_size != 8*(1 + ns + ns*ns):
        raise ValueError("Unexpected XMS dimensions")
    with filename.open("rb") as f:
        if np.fromfile(f, "=i8", 1)[0] != ns:
            raise ValueError("Unexpected state count")
        energy = np.fromfile(f, "=f8", ns)
        rotation = np.fromfile(f, "=f8", ns*ns).reshape(ns, ns, order="F")
    orthogonal(rotation)
    if not np.isfinite(energy).all() or record(log, "DIRECT_CSF")["det_vectors"] != "0":
        raise ValueError("Invalid XMS result")
    states = re.findall(r"CASPT2_STATE state=(\d+) iters=\d+ residual=(\S+) converged=1\b", log)
    if sorted(int(i) for i, _ in states) != list(range(ns)):
        raise RuntimeError("Missing converged XMS roots")
    residual = np.array([float(x) for i, x in sorted(states, key=lambda row: int(row[0]))])
    target = float(job.get("thresh", 1.e-6))
    if not (0.0 <= residual.min() <= residual.max() <= target < np.inf):
        raise RuntimeError("XMS residual exceeds requested threshold")
    # Rows are original CAS roots. Weights describe model-space mixing only.
    heff = (rotation*(energy-energy[0])) @ rotation.T + np.eye(ns)*energy[0]
    return dict(energy=energy, cas_to_final=rotation, weights=rotation**2, heff_in_cas=heff,
                residual=residual, nfrozen=job["ncore"], sssr=job.get("sssr", True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare, xms = sub.add_parser("prepare"), sub.add_parser("xms")
    for command in (prepare, xms):
        command.add_argument("--driver", type=Path, required=True)
        command.add_argument("--input", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--nfrozen", type=int, required=True)
    prepare.add_argument("--no-archive", action="store_true",
                         help="Only export the NPZ reference and diagnostics, without a BAGEL restart")
    xms.add_argument("--archive", type=Path, required=True)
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
            mode = "prepare-npz" if args.command == "prepare" and args.no_archive else args.command
            subprocess.run([driver, mode, value], cwd=stage, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        evidence = logfile.read_text()
        if args.command == "prepare":
            check_reference(evidence)
            arrays = export_reference(stage/"data.bin", job["bagel"], args.nfrozen)
            np.savez(stage/"reference.npz", **arrays)
            outputs = ["reference.npz"]
            if not args.no_archive:
                outputs.append("reference.archive")
            if (stage/"guess.json").is_file():
                outputs.append("guess.json")
        else:
            arrays = export_xms(stage/"data.bin", job["smith"], evidence)
            np.savez(stage/"xms.npz", **arrays)
            outputs = ["xms.npz"]
        for name in outputs:
            (stage/name).rename(dest/name)
    print(dest, "energies (Eh)", *(f"{e:.15f}" for e in arrays.get("energy", arrays.get("e_cas"))))


if __name__ == "__main__":
    main()
