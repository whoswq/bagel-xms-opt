"""Validate the stationary response against independently reconverged wavefunctions."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import fci, gto
import scipy
from scipy import linalg

import sacasscf
from sa_refs import reference
import dyall


def aligned(center, other):
    """Polar alignment of each complete MO block, then the entire model frame."""
    p, a = center.ncore, center.ncas
    active = slice(p, p+a)
    overlap = center.mo_coeff.T @ gto.intor_cross(
        'int1e_ovlp', center.mol, other.mol) @ other.mo_coeff
    u = np.eye(len(overlap))
    for s in (slice(p), active, slice(p+a, None)):
        if len(overlap[s, s]):
            u[s, s], metric = linalg.polar(overlap[s, s].T)
            if np.linalg.eigvalsh(metric)[0] <= .99:
                raise ValueError('MO subspace lost')
    rotated = copy.copy(other)
    rotated.mo_coeff = other.mo_coeff @ u
    ci = [fci.addons.transform_ci_for_orbital_rotation(v, a, other.nelecas, u[active, active])
          for v in other.ci]
    data = dyall.cas_input(rotated, ci)
    c0 = np.column_stack([v.ravel() for v in center.ci])
    w, metric = linalg.polar(data['ci'].T @ c0)
    if np.linalg.eigvalsh(metric)[0] <= .99:
        raise ValueError('model subspace lost')
    return dict(dh=data['h'], deri=data['eri'], dci=data['ci'] @ w,
                denuc=data['enuc'], gamma=overlap @ u, dmodel=w.T @ np.diag(other.e_states) @ w)


def model_tangent(resp, tangent):
    h, g = tangent['dh'], tangent['deri']
    c, p = resp.c, resp.p
    df = h + 2*np.einsum('pqii->pq', g[:, :, :p, :p])-np.einsum('piiq->pq', g[:, :p, :p, :])
    dcore = np.trace((h+df)[:p, :p])+tangent['denuc']
    # At a stationary point H_cas C=C M and C^T dC=0, so dC terms vanish.
    return c.T @ resp._active(h, g) @ c + dcore*np.eye(resp.m)


def independent(mc, tangent, displacement):
    """State-specific PySCF gradients and finite S0/S1 coupling numerator."""
    grad = mc.nuc_grad_method()
    grad.conv_atol = grad.conv_rtol = 1.e-10
    grad.max_cycle = 500
    values = []
    for i in range(len(mc.ci)):
        values.append(np.sum(grad.kernel(state=i)*displacement))
        if not grad.converged:
            raise ValueError('PySCF Lagrange gradient did not converge')
    result = dict(diagonal_error=max(abs(np.diag(tangent)-values)))
    if mc.mol.spin:
        # The ROHF core subtraction in PySCF's NAC driver expects a different
        # energy-weighted density shape. At exact degeneracy both combinations
        # remain eigenstates, so obtain the off-diagonal by polarization instead.
        if len(mc.ci) != 2 or abs(np.diff(mc.e_states)[0]) > 1.e-11:
            raise ValueError('polarization requires the degenerate pair')
        rotated = copy.copy(mc)
        u = np.array([[1., 1.], [1., -1.]])/np.sqrt(2.)
        rotated.ci = list(np.einsum('ji,jab->iab', u, mc.ci))
        test = rotated.nuc_grad_method()
        test.conv_atol = test.conv_rtol = 1.e-10
        test.max_cycle = 500
        vals = []
        for i in range(2):
            vals.append(np.sum(test.kernel(state=i)*displacement))
            if not test.converged:
                raise ValueError('PySCF polarized gradient failed')
        result['polarized_01_error'] = abs((vals[0]-vals[1])*.5-tangent[0, 1])
    else:
        nac = mc.nac_method()
        nac.conv_atol = nac.conv_rtol = 1.e-10
        nac.max_cycle = 500
        coupling = nac.kernel(state=(0, 1), mult_ediff=True)
        if not nac.converged:
            raise ValueError('PySCF Lagrange coupling did not converge')
        result['coupling_01_error'] = abs(np.sum(displacement*coupling)-tangent[0, 1])
    if max(result.values()) > 1.e-8:
        raise ValueError('independent PySCF response mismatch')
    return result


def rotation(mc, v, expected):
    m = len(mc.ci)
    u, _ = np.linalg.qr(np.random.default_rng(42).normal(size=(m, m)))
    rotated = copy.copy(mc)
    rotated.ci = list(np.einsum('ji,jab->iab', u, mc.ci))
    test = sacasscf.prepare(rotated).direction(v)
    errors = {key: np.linalg.norm(x-(expected[key] @ u if key == 'dci' else expected[key]))
              for key, x in test.items()}
    if max(errors.values()) > 1.e-10:
        raise ValueError('model covariance failure')
    return errors


def check(case):
    mc = reference(case)
    v = np.random.default_rng(2026).normal(size=(mc.mol.natm, 3))
    v /= np.linalg.norm(v)
    response = sacasscf.prepare(mc)
    exact = response.direction(v)
    if (np.linalg.norm(response.c.T @ exact['dci']) > 1.e-12 or
            np.linalg.norm(exact['gamma'] + exact['gamma'].T) > 1.e-12):
        raise ValueError('invalid horizontal gauge')
    covariance = rotation(mc, v, exact)
    exact['dmodel'] = model_tangent(response, exact)
    pyscf_errors = independent(mc, exact['dmodel'], v)
    steps = [.002, .001]
    previous = None
    fd = []

    def error(x):
        return {k: np.linalg.norm(x[k]-ref) for k, ref in exact.items()}

    for step in steps:
        plus, minus = (aligned(mc, reference(case, sign*step*v)) for sign in (1, -1))
        diff = {k: (plus[k]-minus[k])/(2*step) for k in exact}
        fd.append(error(diff))
        if previous is not None:
            fourth = error({k: (4*diff[k]-previous[k])/3 for k in exact})
        previous = diff
    if max(fourth.values()) > 1.e-7:
        raise ValueError(f'{case} displaced-reference mismatch: {fourth}')
    return dict(states_Eh=np.asarray(mc.e_states).tolist(), direction=v.tolist(),
                response=response.info, analytic_norms={k: np.linalg.norm(x) for k, x in exact.items()},
                dmodel=exact['dmodel'].tolist(), rotation_errors=covariance,
                independent_errors=pyscf_errors, central_steps_bohr=steps, central_errors=fd,
                fourth_order_errors=fourth)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = dict(pyscf=pyscf.__version__, numpy=np.__version__, scipy=scipy.__version__,
                  cases={case: check(case) for case in ('lih', 'water', 'ethylene', 'h3')})
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        with args.output.open('x') as out:
            print(text, file=out)
    else:
        print(text)
