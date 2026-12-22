"""Independent displaced-state test of the lifted ethylene graph and its connection."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from pyscf import gto
from scipy import linalg, sparse
from scipy.optimize import linear_sum_assignment

import sacasscf
from sa_refs import reference, twist
import dyall
import pt


def require(ok, message):
    if not ok:
        raise ValueError(message)


def occupied(strings, n):
    _, j = np.where((strings[:, None] >> np.arange(n)) & 1)
    return j.reshape(len(strings), -1)


class Minor:
    """Linear coefficient of det((I + t B)[bra, ket]) for spin determinant pairs."""
    def __init__(self, strings, n):
        self.size = len(strings)
        self.occ = occupied(strings, n)
        bits = 1 << np.arange(n)
        links = []
        for slot, q in enumerate(self.occ.T):
            # Replace a single ket column q by p. Restoring ascending bra
            # order supplies the sign of the minor cofactor. Includes p=q.
            rest = strings-bits[q]
            bra = rest[:, None]+bits
            address = np.searchsorted(strings, bra).clip(max=len(strings)-1)
            ket, p = np.where(((rest[:, None] & bits) == 0) & (strings[address] == bra))
            row = address[ket, p]
            new_slot = np.sum(self.occ[row] < p[:, None], axis=1)
            sign = 1-2*((new_slot+slot) % 2)
            links.append((row.astype(np.int32), ket.astype(np.int32), p.astype(np.int8),
                          q[ket].astype(np.int8), sign.astype(np.int8)))
        self.i, self.j, self.p, self.q, self.sign = [np.concatenate(x) for x in zip(*links)]

    def matrix(self, b):
        return sparse.csr_matrix((self.sign*b[self.p, self.q], (self.i, self.j)),
                                 shape=(self.size, self.size))


def test_minor():
    # Two occupied orbitals give a quadratic polynomial, so its odd part
    # is the *exact* linear term, including signs and diagonal overlaps.
    strings = np.sort([2**i + 2**j for i, j in combinations(range(5), 2)])
    minor = Minor(strings, 5)
    b = np.random.default_rng(23).normal(size=(5, 5))
    rows, cols = minor.occ[:, None, :, None], minor.occ[None, :, None, :]
    plus, minus = (np.linalg.det(x[rows, cols]) for x in (np.eye(5)+b, np.eye(5)-b))
    error = np.linalg.norm((plus-minus)*.5-minor.matrix(b).toarray())
    require(error < 1.e-12, 'Slater cofactor signs failed')
    return error


class Slater:
    """Only one spin string can change at linear order, with the other held fixed."""
    def __init__(self, masks, n):
        self.strings, self.index = np.unique(masks, return_inverse=True)
        self.index = self.index.reshape(masks.shape)
        self.keys = self.packed(self.index)
        self.order = np.argsort(self.keys)
        require(min(np.diff(self.keys[self.order])) > 0, 'duplicate determinant labels')
        self.occ = occupied(self.strings, n)
        self.masks = masks
        self.blocks = {}
        # Group identical domains for the spin that changes. Reuse the operator
        # across all spectator labels and between alpha and beta when possible.
        for actual, other in (masks.T, masks.T[::-1]):
            sort = np.lexsort((actual, other))
            _, start, count = np.unique(other[sort], return_index=True, return_counts=True)
            for d in np.unique(count):
                idx = sort[start[count == d, None]+np.arange(d)]
                domains = actual[idx]
                require(np.all(domains == domains[0]), 'unequal spin domains in an ethylene class')
                key = domains[0].tobytes()
                if key not in self.blocks:
                    self.blocks[key] = (Minor(domains[0], n), [])
                self.blocks[key][1].append(idx)

    def packed(self, ab):
        return ab[:, 0]*len(self.strings)+ab[:, 1]

    def align(self, mo, states):
        # Match displaced semicanonical orbitals, including determinant parity.
        _, perm = linear_sum_assignment(-abs(mo))
        phases = np.sign(np.diag(mo[:, perm]))
        matched = mo[:, perm]*phases
        b = matched-np.eye(len(mo))
        require(np.linalg.norm(b) < .01, 'orbitals not aligned near the identity')
        ids = perm[self.occ]
        parity = np.zeros(len(ids), dtype=int)
        for i in range(ids.shape[1]):
            parity += (ids[:, :i] > ids[:, i, None]).sum(axis=1)
        signs = phases[self.occ].prod(axis=1)*(1-2*(parity % 2))
        labels = (1 << ids).sum(axis=1)
        old = np.searchsorted(self.strings, labels)
        require(np.all(old < len(labels)) and np.array_equal(self.strings[old], labels),
                'orbital permutation changed determinant support')
        target = self.packed(old[self.index])
        loc = np.searchsorted(self.keys[self.order], target)
        require(max(loc) < len(target), 'missing determinant after orbital permutation')
        rows = self.order[loc]
        require(np.array_equal(self.keys[rows], target), 'permutation failed')
        return b, states[rows]*signs[self.index].prod(axis=1)[:, None]

    def derivative(self, left, right, b):
        result = np.zeros((left.shape[1], right.shape[1]))
        for minor, groups in self.blocks.values():
            op = minor.matrix(b)
            for idx in groups:
                x = right[idx].transpose(1, 0, 2)
                y = (op @ x.reshape(len(x), -1)).reshape(x.shape)
                result += np.einsum('sdi,dsj->ij', left[idx], y)
        return result


def test_spin_pair():
    """Compare the full signed two-spin expansion with explicit 4-electron Slater products."""
    rng = np.random.default_rng(37)
    strings = np.sort([2**i + 2**j for i, j in combinations(range(5), 2)])
    masks = np.stack([np.repeat(strings, 10), np.tile(strings, 10)], axis=1)
    slater = Slater(masks, 5)
    left, right = (np.linalg.qr(rng.normal(size=(100, 3)))[0] for _ in range(2))
    mo = np.eye(5)[[4, 2, 3, 1, 0]]*np.array([1., -1., 1., 1., -1.])
    perturb = rng.normal(size=(5, 5))*.001
    b, r = slater.align(mo+perturb, right)
    occ = occupied(strings, 5)

    def direct(t):
        x = (mo+t*perturb)[occ[:, None, :, None], occ[None, :, None, :]]
        u = np.linalg.det(x)
        return left.T @ np.kron(u, u) @ right

    # Degree four in t. The odd powers are exactly linear and cubic.
    coeff = (8*(direct(.5)-direct(-.5))-(direct(1.)-direct(-1.)))/6
    error = max(np.linalg.norm(direct(0.)-left.T @ r),
                np.linalg.norm(coeff-slater.derivative(left, r, b)))
    require(error < 1.e-12, 'signed orbital or spectator handling failed')
    return error


def cas_frame(mc):
    return twist.Frame(mc.mol, mc.mo_coeff[:, :9], np.asarray(mc.e_states), np.asarray(mc.ci))


def displaced(mc, base, new_mc, other, slater):
    require(np.array_equal(other.masks, slater.masks), 'changed determinant ordering')
    ao = gto.intor_cross('int1e_ovlp', mc.mol, new_mc.mol)
    mo = (mc.mo_coeff @ base.rot).T @ ao @ (new_mc.mo_coeff @ other.rot)
    b, right = slater.align(mo, other.states)
    labels = base.states.T @ right
    orbital = slater.derivative(base.states, right, b)
    signs = np.sign(np.diag(labels+orbital))
    require(min(abs(np.diag(labels+orbital))) > .99, 'lost a physical state')
    # Track the corresponding model eigenvectors separately to isolate the
    # additional connection of the normalized external first-order graph.
    s = twist.overlap(cas_frame(mc), cas_frame(new_mc), crosscheck=True)
    model = (base.u @ base.v).T @ s @ (other.u @ other.v)
    return dict(energies=other.energies, labels=labels*signs, orbital=orbital*signs,
                model=model*signs), np.linalg.norm(b)


def compare(center, exact, fd):
    nac = fd['labels']+fd['orbital']
    conn = nac-fd['model']
    gaps = center.energies[None, :]-center.energies[:, None]
    off = ~np.eye(len(nac), dtype=bool)
    return dict(max_gradient_error=np.max(abs(fd['energies']-exact['gradients'])),
                max_nac_error=np.max(abs(nac-exact['nac'])[off]),
                max_connection_error=np.max(abs(conn-exact['connection'])[off]),
                max_nac_diagonal=np.max(abs(np.diag(nac))),
                max_connection_diagonal=np.max(abs(np.diag(conn))),
                max_offdiagonal_numerator_error=np.max(abs(
                    gaps*(nac-exact['nac']))),
                nac01_from_labels=fd['labels'][0, 1], nac01_from_orbitals=fd['orbital'][0, 1],
                nac=nac.tolist(), connection=conn.tolist(), gradients=fd['energies'].tolist())


def run(balanced=False):
    steps = [.0004, .0002, .0001, .00005]
    mc = reference('ethylene')
    v = np.random.default_rng(2026).normal(size=(mc.mol.natm, 3))
    v /= np.linalg.norm(v)
    resp = sacasscf.prepare(mc)
    tangent = resp.direction(v)
    eta = 1.e-6 if balanced else 1.e-5
    bases = {order: pt.Surface(resp.data, order=order, eta=eta)
             for order in (0, 'balanced' if balanced else 3)}
    exact = {k: obj.direction(**tangent) for k, obj in bases.items()}
    slater = Slater(bases[0].masks, bases[0].n)
    report = dict(molecule='ethylene', direction=v.tolist(), steps_bohr=steps, s=100., eta=eta,
                  determinants=len(slater.masks), unique_strings=len(slater.strings),
                  minor_error=test_minor(), spin_pair_error=test_spin_pair(), cases={})
    for k, obj in bases.items():
        require(np.array_equal(obj.masks, slater.masks), 'different base labels')
        report['cases'][k] = dict(energies=obj.energies.tolist(), central=[], fourth_order=[],
                                  **{key: exact[k][key].tolist() for key in
                                     ('gradients', 'nac', 'connection')})
    previous = {}
    for h in steps:
        pairs = {k: [] for k in bases}
        for sign in (1., -1.):
            new_mc = reference('ethylene', sign*h*v)
            data = dyall.cas_input(new_mc)
            for k, base in bases.items():
                other = pt.Surface(data, order=k, eta=eta)
                pairs[k].append(displaced(mc, base, new_mc, other, slater))
        for k, ((plus, np_), (minus, nm)) in pairs.items():
            central = {field: (plus[field]-minus[field])/(2*h) for field in plus}
            row = report['cases'][k]
            row['central'].append(dict(step_bohr=h, mo_delta_norms=[np_, nm],
                                       **compare(bases[k], exact[k], central)))
            if k in previous:
                high = {field: (4*central[field]-previous[k][field])/3 for field in central}
                row['fourth_order'].append(dict(steps_bohr=[2*h, h], **compare(bases[k], exact[k], high)))
            previous[k] = central
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--balanced', action='store_true')
    args = parser.parse_args()
    result = run(args.balanced)
    for case in result['cases'].values():
        for row in case['fourth_order']:
            require(row['max_gradient_error'] < 1.e-8 and row['max_nac_error'] < 1.e-6
                    and row['max_connection_error'] < 1.e-7, 'displaced-state check failed')
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        with args.output.open('x') as out:
            print(text, file=out)
    else:
        print(text)
