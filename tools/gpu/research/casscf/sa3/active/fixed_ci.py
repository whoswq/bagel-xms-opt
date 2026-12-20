"""State-resolved fixed-orbital singlet CI controls for the TPE SA3 study."""
import argparse
from pathlib import Path
import json
import re
import sys
import time
import numpy as np
from pyscf import fci, lib
from project_df import OCC, VIR, diffuse, read


def singlet_guess(n, nroots, nelec):
    """Random closed-shell determinants and symmetric single excitations."""
    masks = fci.cistring.make_strings(range(n), nelec // 2)
    diff = masks[None, :] ^ masks[:, None]
    pairs = {2**i + 2**j for i in range(n) for j in range(i)}
    keep = np.isin(diff, [0, *pairs])
    rng = np.random.default_rng(17291)
    start = []
    for _ in range(nroots):
        v = rng.standard_normal(diff.shape)
        v = (v + v.T) * keep
        start.append(v / np.linalg.norm(v))
    return start


def solve(h, eri, core, nroots=5, nelec=None):
    n = len(h)
    nelec = n if nelec is None else nelec
    solver = fci.direct_spin0.FCISolver()
    solver.threads = 1
    solver.conv_tol_residual = 2.0e-8
    e4, _ = solver.kernel(
        h, eri, n, nelec, tol=1.0e-12, nroots=4, max_space=40, max_cycle=180, lindep=1.0e-18
    )
    if not np.all(solver.converged):
        raise RuntimeError("Initial CI failed")
    solver.conv_tol_residual = 1.0e-9
    e, c = solver.kernel(
        h,
        eri,
        n,
        nelec,
        tol=1.0e-13,
        nroots=nroots,
        ci0=singlet_guess(n, nroots, nelec),
        max_space=64,
        max_cycle=180,
        lindep=1.0e-22,
    )
    delta = np.max(abs(e4 - e[:4]))
    c = np.asarray(c)
    ss = np.array([solver.spin_square(cj, n, nelec)[0] for cj in c])
    two = fci.direct_spin1.absorb_h1e(h, eri, n, nelec, 0.5)
    residual = [
        np.linalg.norm(fci.direct_spin1.contract_2e(two, cj, n, nelec) - ej * cj)
        for ej, cj in zip(e, c)
    ]
    print("singlets", e + core, "residual", residual, "S2", ss, flush=True)
    if (
        not np.all(solver.converged)
        or max(abs(ss)) > 1.0e-7
        or max(residual) > 1.0e-7
        or delta > 1.0e-8
    ):
        raise RuntimeError("Inadequate singlet roots")
    dm = np.array([solver.make_rdm1(cj, n, nelec) for cj in c])
    out = dict(
        energy=(e + core).tolist(),
        gaps=np.diff(e).tolist(),
        four_root_control=(e4 + core).tolist(),
        max_energy_difference=float(delta),
        S2=ss.tolist(),
        residual=residual,
        natural_occupations=[np.linalg.eigvalsh(d)[::-1].tolist() for d in dm],
        sa3_natural=np.linalg.eigvalsh(dm[:3].mean(axis=0))[::-1].tolist(),
        diagonal_occupations=np.diagonal(dm, axis1=1, axis2=2).tolist(),
    )
    return out, c


def check_snapshot(result, c, folder):
    nact = len(json.loads((folder / "input.json").read_text())["bagel"][-1]["active"])
    strings = fci.cistring.make_strings(range(nact), nact // 2)
    for spin in ("alpha", "beta"):
        if not np.array_equal(
            np.loadtxt(folder / "snapshots" / (spin + ".txt"), dtype=int), strings
        ):
            raise ValueError("Unexpected determinant order")
    src = np.fromfile(folder / "snapshots/final.ci", dtype="<f8").reshape(
        -1, c.shape[1], c.shape[2]
    )
    (line,) = re.findall(r"^CAS_FINAL (.+)", (folder / "run.log").read_text(), re.M)
    reported = np.array([float(s) for s in line.split()[2:]])
    new = np.array(result["energy"][: len(reported)])
    overlap = abs(src.reshape(len(src), -1) @ c.reshape(len(c), -1).T)
    result.update(
        delta_vs_CAS_FINAL=(new - reported).tolist(),
        gap_delta_vs_CAS_FINAL=(np.diff(new) - np.diff(reported)).tolist(),
        archived_overlap=overlap.tolist(),
    )
    if min(np.diag(overlap)) < 0.99999 or max(abs(new - reported)) > 1.0e-6:
        raise RuntimeError("Snapshot CI not reproduced")
    print("reference", folder, "deviation", new - reported, "overlap", np.diag(overlap), flush=True)


def diffuse_overlap(folder, x, weight, hcore):
    """Compare the original SA3-CAS8 and the augmented, fixed CAS(10,11)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from compare import Run, Snapshot, characterize, representation

    geo = json.loads((folder / "input.json").read_text())["bagel"][0]["geometry"]
    s = read(folder / "snapshots/overlap.bin")
    u = np.linalg.cholesky(s).T
    ops, _ = representation(geo, s, read(hcore))
    frame = read(folder / "snapshots/final.mo", 93)
    add = diffuse(folder.parent)
    add -= frame @ (frame.T @ s @ add)
    if abs(add @ s @ add - weight) > 1.0e-10:
        raise ValueError("Mismatched diffuse orbital")
    mo = np.column_stack([frame, add / np.sqrt(weight)])
    masks = fci.cistring.make_strings(range(11), 5)
    bits = np.array([[k for k in range(11) if (m >> k) & 1] for m in masks])
    src = Run(folder.parent / "full", s).read(83)
    result = {}
    for name, op in ops.items():
        target = Snapshot(u @ (op @ mo), x.copy(), (bits, bits)).normalized(83)
        result[name] = characterize(src, target, 83)
    return result


def run(path, snapshot, hcore):
    data = np.load(path)
    f, e0, g = data["f"], float(data["ec"]), data["eri"]
    if path.stem == "sa3-diffuse":
        # Keep all 10 optimized orbitals. Bit ten clear in both strings
        # embeds CAS(10,10) with the extra diffuse orbital empty.
        origin, v = solve(f[:10, :10], g[:10, :10, :10, :10].copy(), e0)
        check_snapshot(origin, v, snapshot)
        result, x = solve(f, g, e0, nelec=10)
        index = np.array(
            [fci.cistring.str2addr(11, 5, int(k)) for k in fci.cistring.make_strings(range(10), 5)]
        )
        old = x[:, index, :][:, :, index]
        result["cas10_projected_weight"] = np.sum(old**2, axis=(1, 2)).tolist()
        overlap = v.reshape(len(v), -1) @ old.reshape(len(x), -1).T
        result["abs_overlap"] = np.abs(overlap).tolist()
        result["shift"] = (np.array(result["energy"]) - origin["energy"]).tolist()
        result["gap_shift"] = (np.array(result["gaps"]) - origin["gaps"]).tolist()
        if max(result["shift"]) > 1.0e-7:
            raise RuntimeError("Inconsistent variational subspace")
        result["sa3_full_comparison"] = diffuse_overlap(
            snapshot, x, float(data["weights"][0]), hcore
        )
        return {
            "cas10": origin,
            "cas10_11": result,
            "diffuse_projection": float(data["weights"][0]),
        }
    if path.stem in ("sa2-expanded", "sa3-expanded"):
        result, c = solve(f, g, e0)
        check_snapshot(result, c, snapshot)
        return {"cas10": result}
    base, c = solve(f[:8, :8], g[:8, :8, :8, :8].copy(), e0)
    if snapshot:
        check_snapshot(base, c, snapshot)
    masks = fci.cistring.make_strings(range(8), 4)
    index = np.array([fci.cistring.str2addr(10, 5, 2 * int(k) + 1) for k in masks])
    results = {"cas8": base, "candidate_projection": data["weights"].tolist()}
    for occ, vir in [(83, 113), (81, 113), (84, 113), (81, 119)]:
        i = 8 + OCC.index(occ)
        j = 8 + len(OCC) + VIR.index(vir)
        # Undo the double occupancy of MO i in the 84-orbital potential.
        ind = np.r_[i, 0:8, j]
        core = e0 - 2 * f[i, i] + g[i, i, i, i]
        h = (f - 2 * g[:, :, i, i] + g[:, i, :, i])[np.ix_(ind, ind)]
        eri = g[np.ix_(ind, ind, ind, ind)]
        trial, x = solve(h, eri, core)
        # Embedded active strings have bit zero set and bit nine clear.
        # The two orderings carry the same common phase for both spins.
        old = x[:, index, :][:, :, index]
        projection = np.sum(old**2, axis=(1, 2))
        overlap = c.reshape(len(c), -1) @ old.reshape(len(x), -1).T
        trial["abs_overlap"] = np.abs(overlap).tolist()
        trial["cas8_projected_weight"] = projection.tolist()
        trial["shift"] = (np.array(trial["energy"]) - base["energy"]).tolist()
        trial["gap_shift"] = (np.array(trial["gaps"]) - base["gaps"]).tolist()
        if (
            min(projection) < -1.0e-12
            or max(projection) > 1 + 1.0e-12
            or max(trial["shift"]) > 1.0e-7
        ):
            raise RuntimeError("Inconsistent variational subspace")
        print("embedded", occ, vir, projection, np.diag(overlap), trial["gap_shift"], flush=True)
        results[f"{occ}+{vir}"] = trial
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("projection", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("abcd", type=Path)
    p.add_argument("sa3", type=Path)
    p.add_argument("hcore", type=Path)
    p.add_argument("--only", nargs="+")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    lib.num_threads(1)
    now = time.monotonic()
    combined = {}
    for key in args.only or ("sa3-expanded", "sa3-diffuse", "sa3-full", "cpu-C", "cpu-D", "rhf"):
        path = args.projection / (key + ".npz")
        print("frame", key, flush=True)
        snapshot = None
        if key == "sa2-expanded":
            snapshot = args.sa3 / "sa2expanded"
        if key.startswith("sa3-"):
            snapshot = args.sa3 / ("expanded" if key == "sa3-diffuse" else key[4:])
        if key.startswith("cpu-"):
            snapshot = args.abcd / "cpu" / key[-1]
        results = run(path, snapshot, args.hcore)
        combined[key] = results
        (args.out / (key + ".json")).write_text(
            json.dumps(results, indent=2, allow_nan=False) + "\n"
        )
        print("elapsed", time.monotonic() - now, flush=True)
    if not args.only:
        ordered = dict(sorted(combined.items()))
        (args.out / "fixed_ci.json").write_text(
            json.dumps(ordered, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
