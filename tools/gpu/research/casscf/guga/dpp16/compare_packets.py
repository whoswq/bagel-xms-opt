"""Check the energy shifts using saved DPP16 integral, density and CI files in place."""
import json
from pathlib import Path
import re
import sys

import numpy as np


def packet(folder):
    raw = np.fromfile(folder / 'active.bin', '<f8')
    if raw.size != 1 + 136 + 136**2:
        raise ValueError('Expected a 16-orbital integral packet')
    # Same packed h, ordered pair Gram and real singlet conventions as probe.cuh.
    x = np.arange(16)
    high = np.maximum.outer(x, x)
    pair = (high*(high+1)//2 + np.minimum.outer(x, x)).ravel()
    h = raw[1:137][pair]
    v = raw[137:].reshape(136, 136)[np.ix_(pair, pair)]
    operator = np.r_[raw[0], h, 0.5*v.ravel()]
    rdm = np.fromfile(folder / 'density.bin', '<f8').reshape(5, 256+256**2)
    density = np.column_stack((np.ones(5), rdm))
    energy = np.array([float(z) for z in re.findall(r'^root=\d+ total=(\S+)', (folder / 'ci.log').read_text(), re.M)])
    if energy.shape != (5,) or not np.isfinite(energy).all() or not np.all(np.diff(energy) > 0):
        raise ValueError('Missing or unordered roots')
    error = np.max(np.abs(np.sum(density*operator, axis=1, dtype=np.longdouble) - energy))
    if not error < 1.e-11:
        raise ValueError('Inconsistent density and integral files')
    return operator, density, energy, float(error)


def align(a, b):
    # Find the orbital signs maximizing the scalar product of h and V/2
    # via a Walsh-Hadamard transform of the index parity counts.
    bits = 1 << np.arange(16)
    pair = np.bitwise_xor.outer(bits, bits).ravel()
    masks = np.r_[0, pair, np.bitwise_xor.outer(pair, pair).ravel()]
    score = np.bincount(masks, weights=a*b, minlength=1 << 16)
    score[0] = 0
    for step in bits:
        block = score.reshape(-1, 2, step)
        x, y = block.transpose(1, 0, 2).copy()
        block[:, 0], block[:, 1] = x+y, x-y
    mask = int(np.argmax(score))
    parity = np.array([1-2*(bin(i).count('1') % 2) for i in range(1 << 16)])
    return mask, parity[mask & masks]


def csf_signs(mask):
    # paths.h orders a singlet by its 16-bit singles mask. Doubles give
    # even parity. For 2k singles each choice of doubles has Catalan(k) paths.
    from math import comb

    multiplicity = [comb(16-2*k, 8-k)*comb(2*k, k)//(k+1) for k in range(9)]
    pop = np.array([bin(i).count('1') for i in range(1 << 16)])
    singles = np.flatnonzero(pop % 2 == 0)
    size = np.array(multiplicity)[pop[singles]//2]
    return np.repeat(1-2*(pop[singles & mask] % 2).astype(np.int8), size)


def overlaps(left, right, mask):
    # This checks CSF coefficients, not many-electron overlaps between
    # different orbital bases. Select signs from H alone, never by fitting CI.
    def coefficients(folder):
        return np.memmap(folder / 'solution.bin', mode='r', dtype='<f8').reshape(5, -1)

    a, b = coefficients(left), coefficients(right)
    signs = csf_signs(mask)
    if a.shape != b.shape or a.shape[1] != len(signs):
        raise ValueError('Invalid CSF dimension')
    gram = np.zeros((10, 10))
    aligned = np.zeros((5, 5))
    for first in range(0, len(signs), 131072):
        region = slice(first, first+131072)
        block = np.vstack([a[:, region], b[:, region]])
        gram += block @ block.T
        aligned += (block[:5]*signs[region]) @ block[5:].T
    if not all(np.linalg.norm(gram[s, s]-np.eye(5)) <= np.sqrt(5)*1.e-12
               for s in (slice(0, 5), slice(5, 10))):
        raise ValueError('Check normalization of saved roots')

    def metrics(cross):
        return dict(min_abs_diagonal=float(np.min(np.abs(cross.diagonal()))),
                    max_abs_off_diagonal=float(np.max(np.abs(cross[~np.eye(5, dtype=bool)]))))

    return dict(original=metrics(gram[:5, 5:]), aligned=metrics(aligned))


def compare(left, right, initial):
    a, da, ea, erra = packet(left)
    b, db, eb, errb = packet(right)
    delta = eb-ea
    mask, signs = align(a, b)
    out = dict(before=left.name, after=right.name,
               same_integrals=bool(np.array_equal(a, b)), reconstruction_max_Eh=max(erra, errb),
               state_max_Eh=float(np.max(np.abs(delta))), gap_max_Eh=float(np.ptp(delta)),
               flipped_orbitals=bin(mask).count('1'),
               original_operator_norm_Eh=float(np.linalg.norm(b-a)),
               aligned_operator_norm_Eh=float(np.linalg.norm(b*signs-a)),
               initial_symmetry_defect_Eh=float(np.linalg.norm(initial*signs-initial)))
    # Hold each density fixed and contract the change in H after alignment.
    for label, density in [('before', da), ('after', db*signs)]:
        residual = delta - np.sum(density*(b*signs-a), axis=1, dtype=np.longdouble)
        out[label+'_density'] = dict(state_remainder_max_Eh=float(np.max(np.abs(residual))),
                                     gap_remainder_max_Eh=float(np.ptp(residual)))
    if all((d / 'solution.bin').is_file() for d in (left, right)):
        out['coefficient_overlap'] = overlaps(left, right, mask)
    return out


if __name__ == '__main__':
    first, second = map(Path, sys.argv[1:])
    if (first/'full.json').read_bytes() != (second/'full.json').read_bytes():
        raise ValueError('Different inputs')

    def final(run):
        ends = re.findall(r'^GUGA_CONVERGED iter=(\d+) ', (run/'job.log').read_text(), re.M)
        if len(ends) != 1:
            raise ValueError('Missing unique endpoint')
        return run / ('macro-'+ends[0])

    initial = packet(first/'macro-0')[0]
    result = dict(same_guess=(first/'macro-0/guess.bin').read_bytes() == (second/'macro-0/guess.bin').read_bytes(),
                  initial=compare(first/'macro-0', second/'macro-0', initial),
                  first_update=compare(first/'macro-1', second/'macro-1', initial),
                  final=compare(final(first), final(second), initial))
    print(json.dumps(result, indent=2, allow_nan=False))
