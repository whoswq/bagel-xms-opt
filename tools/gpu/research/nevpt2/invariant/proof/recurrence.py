"""Independent tests of the polynomial path and spin-coupled radical additivity."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from pyscf import fci, gto, mcscf, scf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dyall
import model
import polynomial
import response
import verify as v
from h2 import rhf


def coefficients():
    out = []
    for width, s, tol in ((.4, 1., .01), (6., 7., .01), (6., 7., 1.e-7), (10., 100., 1.e-12)):
        f, r, info = polynomial.coefficients(width, s, tol)
        a, b = np.zeros(2*len(f)), np.zeros(2*len(f)+1)
        a[1::2], b[::2] = f, r
        x = np.r_[np.linspace(-1., 1., 2001), 0., 1.e-16, -.0001, 1.e-10]
        ef = float(abs(np.polynomial.chebyshev.chebval(x, a)-response.kernel(width*x, s)).max())
        er = float(abs(np.polynomial.chebyshev.chebval(x, b)-np.exp(-.5*s*(width*x)**2)).max())
        v.require(ef < info['kernel_tail']+3.e-13 and er < info['residual_tail']+3.e-13,
                  'scalar tail')
        out.append(dict(s=s, tol=tol, **info, f_error=ef, r_error=er))
    return out


def oracle():
    case = v.fixture()
    h0, blocks = v.oracle(case, 7.)
    result = {}
    u = v.unitary(2, 417)
    for tol in (1.e-2, 1.e-6, 1.e-12):
        r = dyall.solve(**case, s=7., contraction='polynomial', window=9., kernel_tol=tol)
        err = float(np.linalg.norm(r['heff']-h0-sum(blocks.values()), 2))
        v.require(err <= r['polynomial']['energy_tail_Eh']+2.e-13, 'operator tail')
        result[tol] = dict(**r['polynomial'], heff_error_Eh=err)
    v.require(blocks.keys() == r['sectors'].keys() and len(blocks) == 8, 'missing class')
    result['classes'] = {k: v.compare(r['sectors'][k], b) for k, b in blocks.items()}
    t = dyall.solve(**v.rotate(v.fixture(df=True), u), s=7., contraction='polynomial',
                    window=9., tile_mib=.003)
    result['gauge_df_tiled'] = v.compare(t['heff'], u.conj().T @ r['heff'] @ u)
    try:
        dyall.solve(**case, s=7., contraction='polynomial', window=.05)
    except ValueError as exc:
        v.require('cannot certify' in str(exc), 'wrong guard')
    else:
        raise AssertionError('accepted an invalid spectral window')
    pole = rhf(1.2656728530582555)[2]
    f = dyall.solve(**pole, inspect_resonance=True)
    p = dyall.solve(**pole, inspect_resonance=True, contraction='polynomial', window=5.)
    result['H2'] = dict(heff=v.compare(f['heff'], p['heff']),
                        gram=v.compare(f['resonance']['gram'], p['resonance']['gram']),
                        orbitals=v.compare(f['resonance']['orbital_weights'],
                                           p['resonance']['orbital_weights']))
    return result


def radical(x):
    mol = gto.M(atom=[('H', (0., 0., 0.)), ('H', (1.72, 0., 0.)),
                      ('H', (x, 1.58, 0.))], basis='6-31g', unit='Bohr', spin=1, verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1.e-12)
    mc = mcscf.CASCI(mf, 3, (2, 1))
    mc.canonicalization = False
    mc.fcisolver.nroots = 2
    mc.kernel()
    v.require(mf.converged and mc.converged, 'ROHF or CASCI not converged')
    data = dyall.cas_input(mc)
    tags = [k[0] for k in model.spin_blocks(data['ci'], 3, (2, 1))]
    v.require(tags == [1], 'two pure doublets required')
    return data


def down(d):
    return dict(d, nelec=(1, 2), ci=model.raising(3, (1, 2)).T @ d['ci'])


def radicals():
    l, r = radical(.71), radical(1.13)
    ab, ba = v.fragments(l, down(r)), v.fragments(down(l), r)
    plus = model.raising(6, (3, 3))
    sign = -np.sign(np.vdot(plus @ ab['ci'], plus @ ba['ci']))
    singlet = dict(ab, ci=(ab['ci']+sign*ba['ci'])/np.sqrt(2.))
    triplet = v.fragments(l, r)
    v.require(np.linalg.norm(plus @ singlet['ci']) < 1.e-10, 'singlet construction')
    u = v.unitary(4, 71)
    singlet = v.rotate(singlet, u)
    out = {}
    for mode in ('full', 'shared', 'polynomial'):
        def solve(d):
            return dyall.solve(**d, contraction=mode, window=10.)
        a, b = solve(l), solve(r)
        h = np.kron(a['heff'], np.eye(2))+np.kron(np.eye(2), b['heff'])
        sg, tr = solve(singlet), solve(triplet)
        err = np.linalg.norm(sg['heff']-u.conj().T @ h @ u)
        if mode != 'shared':
            v.require(err < 1.e-11, 'loss of separability')
        item = dict(local_Eh=[i['energies'].tolist() for i in (a, b)],
                    max_cas_residual_Eh=max(i['residual'] for i in (a,b,sg,tr)),
                    singlet_Eh=sg['energies'].tolist(), singlet_matrix_error_Eh=float(err),
                    singlet_nonadditive_Eh=(sg['energies']-np.linalg.eigvalsh(h)).tolist(),
                    triplet=v.compare(tr['heff'], h), seconds_singlet=sg['seconds'])
        if mode == 'full':
            exact = sg['heff']
        if mode == 'polynomial':
            item.update(poly=sg['polynomial'], vs_full=v.compare(sg['heff'], exact))
        out[mode] = item
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = dict(coefficients=coefficients(), oracle=oracle(), radicals=radicals())
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        with args.output.open('x') as stream:
            print(text, file=stream)
    else:
        print(text)
