"""Count structural entries for the half-filled singlet BGCSF01 tables.

Only the Python standard library is used. No excitations, determinants or
Hamiltonians are materialized. Counts assume exact spin coupling. The table
generator additionally drops entries below its numerical zero threshold.
Byte counts describe arrays and the source-code admission test, not peak RSS.
"""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from math import comb
from pathlib import Path
import struct


HEADER = struct.Struct("<8s6Q")
INT_MAX = 2**31 - 1
UINT_MAX = 2**32 - 1
GIB = 2**30


def spins(j, occ):
    """Possible outgoing doubled spins at one spatial orbital."""
    if occ != 1:
        return (j,)
    return (j - 1, j + 1) if j else (1,)


def projection_nnz(n):
    # The Clebsch-Gordan factors in generate_bgcsf.py:26-46 are nonzero
    # exactly when every intermediate spin projection is allowed.
    states = {(0, 0, 0): 1}
    for _ in range(n):
        next_states = defaultdict(int)
        for (electrons, j, m), count in states.items():
            for occ in (0, 1, 2):
                for jj in spins(j, occ):
                    for mm in (m - 1, m + 1) if occ == 1 else (m,):
                        if abs(mm) <= jj:
                            next_states[electrons + occ, jj, mm] += count
        states = next_states
    return states[n, 0, 0]


# An open excitation carries one electron or hole and spin 1/2 across the
# cut. Thus the bra and ket intermediate doubled spins differ by one inside
# its interval and agree outside. A local spin-1/2 recoupling contributes
# one link for each allowed path. Distinct E_pp entries count separately.
BEFORE, AFTER = 0, 2


@lru_cache(None)
def bra_steps(ket_out, occ, bra_in, phase):
    choices = []
    if phase in (BEFORE, AFTER):
        choices.append((ket_out, phase))  # unchanged orbital
        if phase == BEFORE:
            if occ:
                choices.append((ket_out, AFTER))  # E_pp
            for change in (-1, 1):
                if 0 <= occ + change <= 2:
                    for out in spins(bra_in, occ + change):
                        if abs(out - ket_out) == 1:
                            choices.append((out, change))
    else:
        for out in spins(bra_in, occ):
            if abs(out - ket_out) == 1:
                choices.append((out, phase))
        if 0 <= occ - phase <= 2 and ket_out in spins(bra_in, occ - phase):
            choices.append((ket_out, AFTER))
    return tuple(choices)


def excitation_counts(n):
    # Follow two independent excitation paths sharing the same input CSF.
    # Requiring zero, one or both to finish gives sum(1), sum(d), sum(d^2)
    # over all CSFs, where d counts ordered generator links in that row.
    states = {(0, 0, 0, BEFORE, 0, BEFORE): 1}
    for _ in range(n):
        next_states = defaultdict(int)
        for (ne, j, a, phase_a, b, phase_b), count in states.items():
            for occ in (0, 1, 2):
                for jj in spins(j, occ):
                    for aa, pa in bra_steps(jj, occ, a, phase_a):
                        for bb, pb in bra_steps(jj, occ, b, phase_b):
                            next_states[ne + occ, jj, aa, pa, bb, pb] += count
        states = next_states
    rows = states[n, 0, 0, BEFORE, 0, BEFORE]
    degree = states[n, 0, 0, BEFORE, 0, AFTER]
    squared = states[n, 0, 0, AFTER, 0, AFTER]
    return rows, degree, squared + degree  # ci/matrix.cuh:246-253


def estimate(n, roots):
    if n not in (2, 4, 6, 8, 10, 12, 14) or roots < 1:
        raise ValueError("Expected an even half-filled CAS of 2 to 14 orbitals")
    det = comb(n, n // 2) ** 2
    rows, e, paths = excitation_counts(n)
    if rows != det - comb(n, n // 2 - 1) ** 2 or roots > rows:
        raise ValueError("Inconsistent singlet dimension or root count")
    u = projection_nnz(n)
    p = n * (n + 1) // 2
    # BGCSF01 writes U^T and the stacked E_pq. The host also forms U.
    table = 8 * (rows + 1 + n * n * rows + 1) + 12 * (u + e)
    host = table + 8 * (det + 1) + 12 * u
    # csf_sigma.h:228-311 concatenates E_pq and E_qp, retaining all links.
    sym = (4 if e <= UINT_MAX else 8) * (rows * p + 1) + 12 * e
    # ci/ci.cu:596-610. This is the preflight estimate, not an allocation.
    base = 128 * 2**20 + rows * roots * (n * n * 64 + 2048) + det * roots * 16
    budget = base + 24 * e + 16 * (e + 2 * u)
    # ci/sigma.cuh:276-278 and ci/ci.cu:464-477 are device-resident together.
    bw = 8 * rows * roots * (2 * p + 1)
    ordered = 8 * rows * roots * n * n
    sizes = dict(
        bgcsf_file=HEADER.size + table,
        host_u_ut_e=host,
        host_symmetric=sym,
        host_symmetric_build_extra=16 * rows * p + 8,
        host_diagonal_plan=8 * rows * p,
        host_team_one_lane=8 * rows * (p + 2),
        host_rdm_one_root=8 * rows * n * n,
        gpu_ci_floor=base,
        gpu_ci_estimate=budget,
        gpu_sigma_b_w=bw,
        gpu_rdm_ordered=ordered,
        gpu_sigma_b_w_plus_ordered=bw + ordered,
    )
    return dict(
        norb=n,
        nelec=n,
        roots=roots,
        ndet=det,
        ncsf=rows,
        pairs=p,
        u_nnz=u,
        ordered_e_nnz=e,
        symmetric_csr_nnz=e,
        hamiltonian_contributions=paths,
        explicit_h_passes_index_limits=(rows <= 65535 and roots <= 8 and p <= 255 and paths < INT_MAX),
        bytes=sizes,
        GiB={k: round(v / GIB, 6) for k, v in sizes.items()},
    )


def validate_counts():
    # Independent small cases from tools/csf_table/generate_bgcsf.py
    # build_operators(n,n//2,n//2). Reshape diff(E.indptr) by CSF and
    # sum over generators to obtain d. The last field is sum(d*(d+1)).
    measured = {2: (4, 8, 32), 4: (40, 192, 2176), 6: (570, 4018, 103092), 8: (9898, 81680, 4211080)}
    for n, expected in measured.items():
        x = estimate(n, 1)
        if (x['u_nnz'], x['ordered_e_nnz'], x['hamiltonian_contributions']) != expected:
            raise ValueError(f"Generator counts disagree at CAS({n},{n})")
    # CAS(10,10) CUDA_CSF_MATRIX contributions.
    if excitation_counts(10)[2] != 159839936:
        raise ValueError("CAS(10,10) archived Hamiltonian contribution mismatch")
    return dict(generator_orbitals=list(measured), archived_cas10_contributions=159839936)


def verify_table(path):
    """Optionally verify an existing file's dimensions, CSR counts and size."""
    with path.open('rb') as f:
        magic, n, na, nb, det, rows, e = HEADER.unpack(f.read(HEADER.size))
        x = estimate(n, 1)
        if (magic, na, nb, det, rows, e) != (
            b'BGCSF01\n',
            n // 2,
            n // 2,
            x['ndet'],
            x['ncsf'],
            x['ordered_e_nnz'],
        ):
            raise ValueError(f"Unexpected table header in {path}")
        f.seek(HEADER.size + 8 * rows)
        (u,) = struct.unpack('<Q', f.read(8))
        if u != x['u_nnz'] or path.stat().st_size != x['bytes']['bgcsf_file']:
            raise ValueError(f"Unexpected transform size or file length in {path}")
        f.seek(12 * u + 8 * n * n * rows, 1)
        if struct.unpack('<Q', f.read(8))[0] != e:
            raise ValueError(f"Unexpected excitation row pointer in {path}")
    return dict(file=path.name, norb=n, u_nnz=u, ordered_e_nnz=e)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--table',
        type=Path,
        action='append',
        default=[],
        help='check the metadata of an existing half-filled BGCSF01 file',
    )
    args = parser.parse_args()
    print(
        json.dumps(
            dict(
                checks=validate_counts(),
                tables=[verify_table(f) for f in args.table],
                naphthalene=estimate(10, 13),
                stilbene=estimate(14, 3),
            ),
            indent=2,
        )
    )
