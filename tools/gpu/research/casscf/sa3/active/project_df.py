"""Single-thread, shell-blocked DF projection for nested TPE CASCI checks.

Uses the archived BAGEL overlap, core Hamiltonian and coordinates. The auxiliary
metric and 3c integrals are recomputed with PySCF. Outputs tiny h and ERI files,
not the complete AO DF tensor.
"""
import argparse
from pathlib import Path
import json
import sys
from time import monotonic

import numpy as np
from pyscf import df, fci, lib
from pyscf.ao2mo import _ao2mo
import scipy.linalg as la

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3]))
from frozen_energy import molecule

OCC = (83, 81, 84)
VIR = (113, 119)


def read(path, cols=778):
    return np.fromfile(path, dtype="<f8").reshape((778, cols), order="F")


def basis_permutation(mol):
    """PySCF -> BAGEL local indices for the two real d shells on carbon."""
    perm = np.arange(mol.nao)
    for _, _, first, last in mol.aoslice_by_atom():
        if last - first == 23:
            for start in (first + 13, first + 18):
                perm[start : start + 5] = start + np.array([1, 3, 4, 2, 0])
        elif last - first != 9:
            raise ValueError("Expected C/H aug-cc-pVDZ shells")
    return perm


def diffuse(sa3):
    """Sixth SA natural orbital of the optimized three-state CAS(8,8)."""
    base = sa3 / "full" / "snapshots"
    ref = fci.cistring.make_strings(range(8), 4)
    for spin in ("alpha", "beta"):
        masks = np.loadtxt(base / (spin + ".txt"), dtype=int)
        if not np.array_equal(masks, ref):
            raise ValueError("determinant ordering")
    coeff = np.fromfile(base / "final.ci", dtype="<f8").reshape(3, 70, 70)
    dm = np.mean([fci.direct_spin1.make_rdm1(c, 8, 8) for c in coeff], axis=0)
    occ, rot = la.eigh(dm)
    if not 0.32 < occ[-6] < 0.34:
        raise ValueError("Unexpected SA natural orbital")
    return read(base / "final.mo", 92)[:, 84:] @ rot[:, -6]


def frames(root, s, sa3, labels):
    rhf = read(root / "rhf/cpu-high.bin")
    active = json.loads((root / "cpu/C/input.json").read_text())["bagel"][1]["active"]
    idx = np.array(active) - 1
    inactive = np.array([i for i in range(88) if i not in idx])
    frames = {"rhf": rhf[:, np.r_[inactive, idx]]}
    for key in ("cpu/C", "cpu/D"):
        frames[key.replace("/", "-")] = read(root / key / "snapshots/final.mo", 92)
    if sa3:
        if labels and 'sa2-expanded' in labels:
            folder = sa3 / "sa2expanded"
            cas = json.loads((folder/"input.json").read_text())["bagel"][-1]
            if (cas["nclosed"], cas["nact"], cas["nstate"]) != (83, 10, 2):
                raise ValueError("Expected two-state ten-orbital control")
            frame = read(folder / "snapshots/final.mo", 93)
            if la.norm(frame.T @ s @ frame - np.eye(93), ord=np.inf) > 1.e-8:
                raise ValueError("Nonorthogonal SA2 frame")
            yield "sa2-expanded", frame, 83, np.empty(0)
        for label in ("full", "expanded"):
            folder = sa3 / label
            if not (folder / "snapshots/final.mo").exists():
                continue
            config = json.loads((folder / "input.json").read_text())["bagel"][-1]
            nc, na = config["nclosed"], config["nact"]
            assert (nc, na) == ((84, 8) if label == "full" else (83, 10))
            if config["nstate"] != 3 or not np.allclose(
                s, read(folder / "snapshots/overlap.bin"), atol=1.0e-12, rtol=0
            ):
                raise ValueError("Invalid SA3 inputs")
            frame = read(folder / "snapshots/final.mo", nc + na)
            if label == "expanded":
                if la.norm(frame.T @ s @ frame - np.eye(nc + na), ord=np.inf) > 1.0e-8:
                    raise ValueError("Nonorthogonal orbital frame")
                if not labels or "sa3-expanded" in labels:
                    yield "sa3-expanded", frame, nc, np.empty(0)
                if not labels or "sa3-diffuse" in labels:
                    x = diffuse(sa3)
                    x -= frame @ (frame.T @ s @ x)
                    w = float(x @ s @ x)
                    if w < 1.0e-5:
                        raise ValueError("Dependent diffuse orbital")
                    yield "sa3-diffuse", np.column_stack([frame, x / np.sqrt(w)]), nc, np.array([w])
            else:
                frames["sa3-full"] = frame
    for name, frame in frames.items():
        if labels and name not in labels:
            continue
        if la.norm(frame.T @ s @ frame - np.eye(92), ord=np.inf) > 1.0e-8:
            raise ValueError("Nonorthogonal orbital frame")
        closed = frame[:, :84]
        # Each candidate is used separately. The occupied and
        # virtual candidates need not be mutually orthogonal.
        c = closed @ (closed.T @ s @ rhf[:, np.array(OCC) - 1])
        v = rhf[:, np.array(VIR) - 1]
        v = v - frame @ (frame.T @ s @ v)
        x = np.column_stack([c, v])
        weight = np.diag(x.T @ s @ x)
        if min(weight) < 1.0e-5:
            raise ValueError("Near-linear dependence of an inserted orbital")
        yield name, np.column_stack([frame, x / np.sqrt(weight)]), 84, weight


def reduce_df(name, b, w, c, h, enuc, dest, nc, weights):
    """Form the common frozen-core potential; remove one doubly
    occupied MO from that potential to embed the original CI in each CAS10."""
    k = c.shape[1]
    i, j = np.tril_indices(k)
    l = np.empty((k, k, w.shape[0]))
    l[i, j] = l[j, i] = (w @ b).T
    rho = np.einsum("iiq->q", l[:nc, :nc])
    ec = enuc + 2 * np.trace(c[:, :nc].T @ h @ c[:, :nc]) + 2 * rho @ rho
    ec -= np.einsum("ijq,ijq", l[:nc, :nc], l[:nc, :nc])
    v = l[nc:, nc:].reshape((k - nc) ** 2, -1)
    eri = (v @ v.T).reshape((k - nc,) * 4)
    z = l[nc:, :nc].copy().reshape(k - nc, -1)
    f = c[:, nc:].T @ h @ c[:, nc:] + 2 * (v @ rho).reshape(k - nc, k - nc) - z @ z.T
    np.savez(dest / (name + ".npz"), f=f, eri=eri, ec=ec, weights=weights)
    print(name, "core", ec, "weights", weights, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("hcore", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--sa3", type=Path, help="SA3 gpu/ directory")
    p.add_argument("--only", nargs="+")
    args = p.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    lib.num_threads(1)
    now = monotonic()
    mol, aux = molecule(args.root / "cpu/C/input.json", HERE.parents[6] / "src/basis")
    perm = basis_permutation(mol)
    s = read(args.root / "rhf/overlap.bin")
    h = read(args.hcore)
    err = np.max(abs(mol.intor_symmetric("int1e_ovlp") - s[perm][:, perm]))
    if err > 1.0e-12:
        raise ValueError("Orbital convention or basis disagreement")
    print("S max", err, "nuc", mol.energy_nuc(), flush=True)
    vecs = list(frames(args.root, s, args.sa3, args.only))
    if not vecs or (args.only and set(args.only) != {x[0] for x in vecs}):
        raise ValueError("Missing requested frames")
    cc = [np.asfortranarray(c[perm]) for _, c, _, _ in vecs]
    cols = [np.tril_indices(c.shape[1]) for c in cc]
    pairs = [np.empty((aux.nao, len(i))) for i, _ in cols]
    loc = aux.ao_loc_nr()
    print("DF prep", monotonic() - now, flush=True)
    for first in range(0, aux.nbas, 8):
        last = min(first + 8, aux.nbas)
        a = df.incore.aux_e2(
            mol, aux, aosym="s2ij", shls_slice=(0, mol.nbas, 0, mol.nbas, first, last)
        )
        a = np.ascontiguousarray(a.T)
        for b, c, (i, j) in zip(pairs, cc, cols):
            k = c.shape[1]
            temp = _ao2mo.nr_e2(a, c, (0, k, 0, k), aosym="s2")
            b[loc[first] : loc[last]] = temp[:, i * k + j]
        del a
        if first % 120 == 0:
            print("shell", first, aux.nbas, monotonic() - now, flush=True)
    lam, u = la.eigh(aux.intor_symmetric("int2c2e"), driver="evd")
    use = lam > 1.0e-8
    print("metric", np.count_nonzero(use), lam[:4], flush=True)
    if np.count_nonzero(use) != 2874:
        raise ValueError("DF rank changed")
    w = (u[:, use] / np.sqrt(lam[use])).T
    for (name, c, nc, weights), b in zip(vecs, pairs):
        reduce_df(name, b, w, c, h, mol.energy_nuc(), args.dest, nc, weights)
    print("done", monotonic() - now)


if __name__ == "__main__":
    main()
