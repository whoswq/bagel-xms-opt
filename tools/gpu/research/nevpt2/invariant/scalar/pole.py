"""Test the balanced projection on both sides of a physical Dyall pole in H2."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
from scipy.optimize import brentq
from pyscf.lib import param

INV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(INV))
import dyall
import model
from proof import h2
from scalar import krylov
from verify import require


def run():
    zero = brentq(lambda r: h2.pole(h2.rhf(r)[2])[0], 1.2, 1.35, xtol=1.e-13)
    radii = [zero+x for x in (-.08, -.04, -.01, -.001, -.0001, 0., .0001, .001, .01, .04, .08)]
    # Independent full-space diagnostic for the whole path, before choosing
    # the projection. The 20 mEh example cutoff is not a production default.
    screen = 0.02
    candidates = set()
    prepared = []
    for r in radii:
        mf, c, data = h2.rhf(r)
        full = dyall.solve(**data, s=100., contraction="full", inspect_resonance=True)
        for group in model.candidate_orbitals(full["resonance"], screen):
            if group["selected"]:
                candidates.update(group["indices"])
        prepared.append((r, mf.mol, c, data, full))
    require(candidates == {2}, "unexpected resonance window")
    sing = h2.singlets(4)
    rows, previous = [], None
    for r, mol, c, data, full in prepared:
        new, rot = model.promote_singlets(data, full["resonance"], candidates, 3)
        vector = c @ rot[:,2]
        ov = None
        if previous is not None:
            pmol, pv = previous
            ov = float(abs(pv @ h2.gto.intor_cross("int1e_ovlp", pmol, mol) @ vector))
            require(ov > 0.98, "orbital tracking failed")
        previous = mol, vector
        e, v = np.linalg.eigh(sing.T @ h2.two(data["h"],data["eri"]) @ sing)
        target = e[:3] + data["enuc"]
        delta, b = h2.pole(data)
        item = dict(r_bohr=r, denominator_Eh=delta, coupling_Eh=b, overlap=ov, fci_Eh=target.tolist())
        for key, x, frame in (("initial",data,np.eye(4)), ("expanded",new,rot)):
            g = frame[:,:x["nact"]]
            weights = np.sum(((np.kron(g,g) @ x["ci"]).T @ sing @ v[:,:3])**2, axis=0)
            y = krylov.solve(**x, order="balanced", s=100., eta=1.e-6, backend="moments")
            z = krylov.solve(**x, order="balanced", s=100., eta=1.e-6, backend="qr")
            ref = dyall.solve(**x,s=100.,contraction="full",inspect_resonance=True)
            err = float(np.linalg.norm(y["heff"]-z["heff"]))
            require(err < 1.e-12 and np.all(np.isfinite(y["energies"])), "matrix check failed")
            item[key] = dict(weights=weights.tolist(), balanced_Eh=y["energies"].tolist(),
                             balanced_error_Eh=(y["energies"]-target).tolist(), qr_error_Eh=err,
                             full_Eh=ref["energies"].tolist(), residual_Eh=ref["resonance"]["norm"])
        require(item["initial"]["residual_Eh"] > screen > item["expanded"]["residual_Eh"]
                and item["expanded"]["weights"][2] > .95 and
                abs(item["expanded"]["balanced_error_Eh"][2]) < .01, "unexpected model response")
        rows.append(item)
    require(abs(rows[5]["denominator_Eh"]) < 1.e-10 and rows[5]["coupling_Eh"] > .03, "not a pole")
    return dict(zero_angstrom=zero*param.BOHR, screen_Eh=screen, eta=1.e-6, s=100., scan=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    result = run()
    with args.out.open("x") as f:
        print(json.dumps(result, indent=2, allow_nan=False),file=f)
