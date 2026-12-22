"""Independent finite-dimensional witnesses for the perturbation identities."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import block_diag, expm, expm_frechet
from pyscf import ao2mo, fci, gto, mcscf, scf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dyall
import model
import response as rsp
from audit.counterexamples import mixed, triplet
from verify import compare, fixture, fragments, require, rotate, state_check, unitary


def by_exponential(a, d, b, da, dd, db, s):
    """Independent Kronecker implementation using a matrix exponential and its derivative."""
    def liouvillian(h, q):
        return np.kron(np.eye(len(a)), q)-np.kron(h.T, np.eye(len(d)))
    ell = liouvillian(a, d)
    dell = liouvillian(da, dd)
    n = len(ell)
    z = np.zeros_like(ell)
    f = s*np.block([[-ell@ell, ell], [z, z]])
    df = s*np.block([[-dell@ell-ell@dell, dell], [z, z]])
    mat, dot = expm_frechet(f, df)
    vec = b.ravel(order='F')
    x = (mat[:n, n:] @ vec).reshape(b.shape, order='F')
    dx = (dot[:n, n:] @ vec+mat[:n, n:] @ db.ravel(order='F')).reshape(b.shape, order='F')
    return -rsp.herm(b.conj().T @ x), -rsp.herm(db.conj().T @ x+b.conj().T @ dx)


def kernel_checks(seed=27):
    rng = np.random.default_rng(seed)
    def rand(n, m):
        return .12*(rng.normal(size=(n, m))+1j*rng.normal(size=(n, m)))
    a = np.diag([.0, .0, .12])
    d = np.diag([.0, .0, .12+1.e-14, -.3])
    da, dd = rsp.herm(rand(3, 3)), rsp.herm(rand(4, 4))
    b, db = rand(4, 3), rand(4, 3)
    out = {}
    for s in (1., 100., 300.):
        k, dk = rsp.block(a, d, b, da, dd, db, s)
        ek, edk = by_exponential(a, d, b, da, dd, db, s)
        x, rem, z = rsp.bch(a, d, b, s)
        u, v = unitary(3, 6), unitary(4, 74)
        def turn(a, d, b):
            return u.conj().T@a@u, v.conj().T@d@v, v.conj().T@b@u
        kt, dkt = rsp.block(*turn(a, d, b), *turn(da, dd, db), s)
        out[s] = dict(kernel=compare(k, ek), tangent=compare(dk, edk),
                      bch=compare(k, rsp.herm((b+rem).conj().T@x)+a@z-z@a),
                      first_order=compare(b+d@x-x@a, rem), skew=compare(z, -z.conj().T),
                      covariance=compare(kt, u.conj().T@k@u),
                      derivative_covariance=compare(dkt, u.conj().T@dk@u))
    # Independent expansion of the entire transformed Hamiltonian including V_QQ.
    h0 = block_diag(a, d)
    v = np.block([[np.zeros_like(a), b.conj().T], [b, dd]])
    j = np.block([[np.zeros_like(a), -x.conj().T], [x, np.zeros_like(d)]])
    j2 = block_diag(z, np.zeros_like(d))
    errors = []
    for t in (.01, .005, .0025, .00125):
        w = expm(t*j+t*t*j2)
        h = w.conj().T @ (h0+t*v) @ w
        errors.append(float(np.linalg.norm(h[:3, :3]-a-t*t*k)))
    rates = np.log2(np.asarray(errors[:-1])/errors[1:])
    require(rates[-1] > 2.95, 'second-order Taylor remainder test failed')
    out['expansion'] = dict(max_lambda=.01, errors=errors, observed_orders=rates.tolist())
    # A purely imaginary rotation direction on real base matrices is valid.
    args = (a, d, b.real, 1j*da.imag, dd.real, db.real, 100.)
    out['complex_direction'] = compare(rsp.block(*args)[1], by_exponential(*args)[1])
    try:
        rsp.observables(a, da, np.zeros_like(a))
    except ValueError as err:
        require('degenerate' in str(err), 'wrong exception at crossing')
    else:
        raise AssertionError('accepted a derivative coupling at a degeneracy')
    return out


def projected_check():
    rng = np.random.default_rng(92)
    a = np.diag([.1, .1])
    d = np.diag([-.18, -.05, .09, .1, .18])
    b = rng.normal(size=(5, 2))*.1
    z = rng.normal(size=(5, 4))*.2
    z[:, -1] = z[:, 1]  # rank changes along the direction
    dz, db = rng.normal(size=z.shape)*.15, rng.normal(size=b.shape)*.05
    da, dd = rsp.herm(rng.normal(size=a.shape)), rsp.herm(rng.normal(size=d.shape))
    eta = .04
    h, w, dh, dw = rsp.shared(a, d, z, da, dd, dz, eta)
    k, dk = rsp.block(a, h, w@b, da, dh, dw@b+w@db, 100.)
    # Independent smooth polar frame by spectral inverse square root.
    def value(t):
        zm = z+t*dz
        aug = np.vstack((zm, eta*np.eye(4)))
        u, _, vh = np.linalg.svd(aug, full_matrices=False)
        q = u@vh
        hp = q.T @ block_diag(d+t*dd, a+t*da, a+t*da) @ q
        bp = q[:len(d)].T @ (b+t*db)
        return by_exponential(a+t*da, hp, bp, 0*da, 0*hp, 0*bp, 100.)[0]
    errors = []
    for hstep in (.002, .001, .0005, .00025, .000125, .0000625):
        diff = (value(hstep)-value(-hstep))/(2*hstep)
        errors.append(float(np.linalg.norm(diff-dk)))
    rate = np.log2(np.array(errors[:-1])/errors[1:])
    require(np.min(rate[-3:]) > 1.95, 'QR response did not converge quadratically')
    aug_d = block_diag(d, a, a)
    aug_b = np.vstack([b, np.zeros((4, 2))])
    q = np.linalg.qr(np.vstack((z, eta*np.eye(4))), mode='reduced')[0]
    bound = rsp.compression_bound(a, aug_d, aug_b, q, 100.)
    actual = float(np.linalg.norm(k-by_exponential(a, d, b, da, dd, db, 100.)[0], 2))
    require(0. < actual <= bound, 'violated compression bound')
    return dict(base=compare(k, value(0.)), eta=eta, first_step=.002, errors=errors,
                rates=rate.tolist(), compression_error=actual, compression_bound=bound)


def spin_checks():
    x, y = triplet()
    out = {}
    for method in ('shared', 'full'):
        def solve(case):
            return model.solve_spin(**case, contraction=method)
        z = dict(x, nelec=(0, 2))
        states = [solve(k)['energies'] for k in [x, y, z]]
        out[method] = dict(triplet_Eh=[float(e[0]) for e in states],
                           same_triplet=state_check(np.hstack(states), np.repeat(states[0], 3)))
        for data in (mixed(), mixed(5, (2, 2))):
            r = solve(data)
            u = unitary(2, 424)
            turn = solve(rotate(data, u))
            label = str(r['twice_spin'].tolist())
            off = float(abs(r['heff'][0, 1]))
            require(off < 1.e-12, 'spin-forbidden coupling')
            out[method][label] = dict(coupling_Eh=off, rotation=compare(turn['heff'], u.conj().T@r['heff']@u),
                                      **state_check(turn['energies'], r['energies']))
            bad = dict(data, ci=(data['ci'] @ u)[:, :1])
            try:
                solve(bad)
            except ValueError as err:
                require('closed under S^2' in str(err), 'wrong exception')
            else:
                raise AssertionError('mixed ray accepted')
    return out


def monomer(r):
    mol = gto.M(atom=f'Li 0 0 0;H 0 0 {r}', unit='Angstrom', basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-12)
    mc = mcscf.CASSCF(mf, 2, 2)
    mc.fcisolver = fci.direct_spin0.FCISolver(mol)
    mc.state_average_([.5, .5])
    mc.conv_tol = 1.e-12
    mc.conv_tol_grad = 1.e-7
    mc.kernel()
    require(mf.converged and mc.converged, 'LiH convergence')
    h1, ec = mc.get_h1eff()
    e, v = model.singlet_spectrum(h1, ao2mo.restore(1, mc.get_h2eff(), 2), mc.nelecas)
    state_check(e[:2]+ec, np.asarray(mc.e_states))
    return dyall.cas_input(mc, [c.reshape(2, 2) for c in v[:, :2].T])


def size_checks():
    left, right = monomer(1.6), monomer(1.85)
    pair = fragments(left, right)
    u = unitary(3, 86)
    sel = np.eye(4)[:, :3] @ u
    coeff = sel.reshape(2, 2, 3)
    out = {}
    for method in ('full', 'shared'):
        sol = model.separated(left, right, coeff, contraction=method)
        q = sol['embedding']
        expanded = dyall.solve(**rotate(pair, q), contraction=method)
        cut = dyall.solve(**rotate(pair, sel), contraction=method)
        prod_e = np.sort(sol['energies'].ravel())
        lost = float(np.linalg.norm(cut['heff']-sel.conj().T@q@sol['heff']@q.conj().T@sel))
        require(lost > 1.e-8, 'unexpected trivial truncation')
        out[method] = dict(ranks=sol['support_ranks'], product_Eh=prod_e.tolist(),
                           truncated_Eh=cut['energies'].tolist(), cut_change_Eh=lost,
                           truncated_vs_lowest_Eh=(cut['energies']-prod_e[:3]).tolist(),
                           matrix=compare(expanded['heff'], sol['heff']),
                           **state_check(expanded['energies'], prod_e))
    return out


def inspect_checks():
    out = {}
    for method in ('full', 'shared'):
        case, u = fixture(), unitary(2, 491)
        def run(inp):
            return dyall.solve(**inp, contraction=method, inspect_resonance=True, s=2.5)
        x, y = run(case), run(rotate(case, u))
        l, r = (k['resonance'] for k in [x, y])
        out[method] = dict(gram=compare(r['gram'], u.conj().T@l['gram']@u),
                           orbitals=compare(r['orbital_weights'], l['orbital_weights']))
        bf = fixture(p=1, a=2, nv=1, occ=(1, 1))
        df = fixture(p=1, a=2, nv=1, occ=(1, 1), df=True)
        models = [model.promote_singlets(k, run(k)['resonance'], [0, 3], 2)[0] for k in (bf, df)]
        out[method]['df_promotion'] = state_check(*(run(k)['energies'] for k in models))
    return out


def guards():
    case = fixture(p=1, a=2, nv=2, occ=(1, 1))
    res = dyall.solve(**case, inspect_resonance=True)['resonance']
    res['eps'][4] = res['eps'][3]
    x = 5.e-10
    amb = np.diag([np.sqrt(1-x*x), x])[:, :, None]
    zero = dict(case, h=case['h']*0., eri=case['eri']*0.)
    result = []
    for text, run in (
        ('Fock cluster', lambda: model.promote_singlets(case, res, [3], 1)),
        ('singlet cluster', lambda: model.promote_singlets(zero, res, [3,4], 1)),
        ('ambiguous fragment', lambda: model.product_support(amb)),
        ('orthonormal', lambda: model.product_support(2*amb))
    ):
        try:
            run()
        except ValueError as err:
            require(text in str(err), 'wrong exception')
            result.append(text)
        else:
            raise AssertionError('failed guard: '+text)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    result = dict(kernel=kernel_checks(), projector=projected_check(), spin=spin_checks(),
                  size=size_checks(), residual=inspect_checks(), rejected=guards())
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        with args.output.open('x') as stream:
            print(text, file=stream)
    else:
        print(text)
