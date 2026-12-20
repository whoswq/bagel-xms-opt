"""Diagnose optimized TPE active spaces in a common RHF orbital basis."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from pyscf import fci, lib
import scipy.linalg as la
from scipy.spatial.distance import cdist

from project_df import basis_permutation, molecule, read

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "stability"))
from symmetry import representation


def carbon_pi(geometry, s):
    """Two compact radial p shells along a local normal at each carbon."""
    xyz = np.asarray([a["xyz"] for a in geometry])
    index = np.where([a["atom"] == "C" for a in geometry])[0]
    # In ta the central C=C is along x in the xy plane of its four neighbors.
    # Outside this pair the four phenyl rings occur consecutively in the input.
    central = index[np.argsort(la.norm(xyz[index], axis=1))[:2]]
    index = np.r_[central, np.setdiff1d(index, central)]
    centers = xyz[index]
    distances = cdist(centers, centers)
    adjacency = (distances < 1.60) & (distances > 1.20)
    if len(index) != 26 or adjacency.sum() != 58:
        raise ValueError("Unexpected TPE carbon skeleton")
    normal = np.zeros_like(centers)
    for start, stop in ((0, 2), (2, 8), (8, 14), (14, 20), (20, 26)):
        if start == 0:
            plane = centers[adjacency[:2].any(axis=0)]
        else:
            if not np.all(adjacency[start:stop, start:stop].sum(0) == 2):
                raise ValueError("Phenyl group missing")
            plane = centers[start:stop]
        _, sig, vt = la.svd(plane - plane.mean(axis=0))
        if sig[-1] > 1.0e-8:
            raise ValueError("Local plane assumption failed")
        normal[start:stop] = vt[-1]
    start = np.cumsum([0] + [23 if a["atom"] == "C" else 9 for a in geometry])
    x = np.zeros((len(s), 52))
    for j, atom in enumerate(index):
        for k in range(2):
            first = start[atom] + 4 + 3 * k
            x[first : first + 3, 2 * j + k] = normal[j]
    # Symmetric orthogonalization keeps the two radial components per site.
    v, q = la.eigh(x.T @ s @ x)
    pi = (x @ q / np.sqrt(v)) @ q.T
    colors = np.zeros(26)
    colors[0] = 1
    for _ in range(26):
        for i in np.flatnonzero(colors):
            colors[adjacency[i]] = -colors[i]
    if 0 in colors or np.any((colors[:, None] + colors)[adjacency]):
        raise ValueError("Non-bipartite carbon graph")
    return pi.T @ s, np.repeat(colors, 2)


def radial_moments(source, s):
    mol, _ = molecule(source, HERE.parents[6] / "src/basis")
    perm = basis_permutation(mol)
    if np.max(abs(mol.intor_symmetric("int1e_ovlp") - s[perm][:, perm])) > 1.0e-12:
        raise ValueError("Basis mismatch")
    r1 = mol.intor("int1e_r", comp=3)
    r2 = mol.intor_symmetric("int1e_r2")

    def spread(mo):
        c = mo[perm]
        mean = np.einsum("ip,aij,jp->ap", c, r1, c, optimize=True)
        sq = np.einsum("ip,ij,jp->p", c, r2, c, optimize=True)
        return 0.52917721067 * np.sqrt(sq - np.sum(mean**2, axis=0))

    return spread


def snapshot(folder, s, rhf, pi, spread):
    config = json.loads((folder / "input.json").read_text())["bagel"][-1]
    nc, n, ns = config["nclosed"], config["nact"], config["nstate"]
    if config.get("weight") or config.get("weights") or nc + n // 2 != 88:
        raise ValueError("Expected equal weights and 176 electrons")
    src = folder / "snapshots"
    masks = fci.cistring.make_strings(range(n), n // 2)
    for label in ("alpha", "beta"):
        if not np.array_equal(np.loadtxt(src / (label + ".txt"), dtype=int), masks):
            raise ValueError("Unexpected string ordering")
    ci = np.fromfile(src / "final.ci", dtype="<f8").reshape(ns, len(masks), len(masks))
    vectors = ci.reshape(ns, -1)
    mo = read(src / "final.mo", nc + n)
    active = mo[:, nc:]
    cierr = np.max(abs(vectors @ vectors.T - np.eye(ns)))
    moerr = np.max(abs(mo.T @ s @ mo - np.eye(nc + n)))
    s2 = max(abs(fci.spin_op.spin_square0(z, n, n)[0]) for z in ci)
    if max(cierr, moerr, s2) > 1.0e-8:
        raise ValueError("Endpoint validation failed")
    dm = np.asarray([fci.direct_spin1.make_rdm1(z, n, n) for z in ci])
    if max(abs(dm.trace(axis1=1, axis2=2) - n)) > 1.0e-8:
        raise ValueError("Invalid one-particle density trace")
    occ = np.linalg.eigvalsh(dm)[:, ::-1]
    mean, rot = la.eigh(dm.mean(axis=0))
    rot = rot[:, ::-1]
    no = active @ rot
    diagonal = np.einsum("ia,kij,ja->ka", rot, dm, rot)
    if np.max(abs(diagonal.mean(axis=0) - mean[::-1])) > 1.0e-10:
        raise ValueError("Invalid SA orbital transformation")
    squared = (rhf.T @ s @ no) ** 2
    if np.max(abs(squared.sum(axis=0) - 1)) > 1.0e-8:
        raise ValueError("RHF reference not complete")
    leading = [{str(j + 1): row[j] for j in np.argsort(-row)[:5]} for row in squared.T]
    result = dict(
        active=config["active"],
        ci_orthogonality_max=cierr,
        mo_orthogonality_max=moerr,
        spin_square_max=s2,
        occupations=occ.tolist(),
        sa_occupations=mean[::-1].tolist(),
        state_diagonal_in_sa=diagonal.tolist(),
        sa_leading_rhf=leading,
        sa_compact_pi=np.sum((pi @ no) ** 2, axis=0).tolist(),
        sa_spread_angstrom=spread(no).tolist(),
    )
    return result, squared.sum(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("abcd", type=Path)
    parser.add_argument("hcore", type=Path)
    parser.add_argument("sa3", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--controls", action="store_true", help="Evaluate the extra SA2 and restarted SA3 controls only")
    args = parser.parse_args()
    lib.num_threads(1)
    root = args.abcd
    source = root / "cpu/C/input.json"
    spec = json.loads(source.read_text())["bagel"]
    geometry = spec[0]["geometry"]
    s = read(root / "rhf/overlap.bin")
    rhf = read(root / "rhf/cpu-high.bin")
    operations, _ = representation(geometry, s, read(args.hcore))
    pi, parity = carbon_pi(geometry, s)
    cmp = pi @ rhf
    spread = radial_moments(source, s)
    if args.controls:
        paths = ("gpu/sa2expanded", "seeds/C", "seeds/D", "seeds/rhf-C", "seeds/rhf-D", "cpu/D", "seeds/continued")
        controls = {k:snapshot(args.sa3.parent/k,s,rhf,pi,spread)[0] for k in paths}
        args.dest.write_text(json.dumps(controls,indent=2,allow_nan=False)+"\n")
        return
    frames = {x.replace("/", "-"): root / x for x in ("cpu/C", "cpu/D", "gpu/D")}
    frames.update({"sa3-" + x: args.sa3 / x for x in ("full", "expanded")})
    data, sub = {}, {}
    for name, path in frames.items():
        data[name], sub[name] = snapshot(path, s, rhf, pi, spread)
    # Rank unselected orbitals against the two symmetry-inequivalent SA2 endpoints.
    score = np.minimum(sub["cpu-C"], sub["cpu-D"])
    remaining = np.setdiff1d(np.arange(1, len(s) + 1), spec[1]["active"])
    ranking = {}
    for key, ids in (
        ("occupied", remaining[remaining <= 88]),
        ("virtual", remaining[remaining > 88]),
    ):
        ranking[key] = ids[np.argsort(-score[ids - 1])[:6]].tolist()
    selected = sorted(
        set(
            spec[1]["active"]
            + ranking["occupied"]
            + ranking["virtual"]
            + [75, 89, 94, 97, 102, 103, 115, 119, 122]
        )
    )
    ids = np.asarray(selected) - 1
    c = rhf[:, ids]
    characters = np.array(
        [np.sum((s @ c) * (operations[rot] @ c), axis=0) for rot in ("C2x", "C2y", "C2z")]
    ).T
    if np.max(abs(abs(characters) - 1)) > 1.0e-6:
        raise ValueError("Mixed RHF symmetry")
    orbital_data = {}
    pi_weight = np.sum(cmp**2, axis=0)
    for i, signs, width in zip(selected, characters, spread(c)):
        orbital_data[str(i)] = dict(
            characters="".join("+" if t > 0 else "-" for t in signs),
            compact_pi=pi_weight[i - 1],
            spread_angstrom=width,
            final_projection={k: t[i - 1] for k, t in sub.items()},
        )
    pairs = {}
    for occupied, virtual in [([83, 87], [109, 113]), ([81], [119]), ([84], [115])]:
        left = la.orth(cmp[:, np.array(occupied) - 1])
        right = la.orth(cmp[:, np.array(virtual) - 1])
        key = ",".join(map(str, occupied)) + "/" + ",".join(map(str, virtual))
        pairs[key] = la.svdvals((left.T * parity) @ right).tolist()
    # The full GPU inputs contain permuted RHF columns (core, active,
    # virtual), while the ABCD initial RHF matrices are energy ordered.
    source_mo = {"cpu-fp64": root / "rhf/cpu-fp64.bin", "gpu-high": root / "rhf/gpu-high.bin"}
    source_mo.update({"sa3-" + k: args.sa3 / k / "initial.bin" for k in ("full", "expanded")})
    matches = {}
    for name, file in source_mo.items():
        overlaps = abs(c.T @ s @ read(file))
        best = overlaps.argmax(axis=1) + 1
        if name.startswith("sa3"):
            active = data[name]["active"]
            order = (
                [i for i in range(1, 89) if i not in active]
                + active
                + [i for i in range(89, len(s) + 1) if i not in active]
            )
            if not np.array_equal(np.array(order)[best - 1], selected):
                raise ValueError("Unexpected SA3 orbital sorting")
        elif not np.array_equal(best, selected):
            raise ValueError("RHF indices have moved")
        matches[name] = dict(
            min_abs_overlap=float(overlaps.max(axis=1).min()), matched_columns=best.tolist()
        )
    out = dict(
        reference="rhf/cpu-high.bin",
        frames=data,
        rhf=orbital_data,
        larger_minimum_first=ranking,
        alternant_singular_values=pairs,
        reference_indices=selected,
        rhf_matches=matches,
    )
    args.dest.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
