"""Preflight native singlet XMS CI storage without loading the excitation table.

Sizes are per allocation group, in bytes. Groups have different lifetimes and
some are alternatives. Passing a size or index check cannot predict peak RSS,
allocator overhead, other solver workspaces or successful device dispatch.
"""
import argparse
import json
from pathlib import Path
import struct


HEADER = struct.Struct('<8s6Q')
INT_MAX = 2**31 - 1
MAX_WORDS = (2**(8*struct.calcsize("P"))-1)//8
DEFAULT_CHUNK = 317520001  # SmithInfo::cimaxchunk


def row_plan(det, rows, p, states, words):
    """Mirror the single-rank, LP64 native plan before any allocations."""
    pairs, rhs = p*(p+1)//2, states*(p+1)
    dense = rows*(rhs+2*p+2*states+1)
    base = rows*(3*states+4)+p*p
    inner = pairs+2*p
    streamed = base+inner+rhs+p+1
    minimum = min(dense+pairs, streamed)
    extents = max(rows, pairs, rhs) <= INT_MAX
    report = dict(cimaxchunk=words, min_words=minimum, dense_min_words=dense+pairs,
                  row_min_words=streamed, fits_chunk=minimum <= words,
                  dense_fits_signed_int=dense+pairs <= INT_MAX,
                  blas_extents_fit=extents, mode="unavailable")
    if not extents or words < minimum:
        return report
    passes = max(1 if det < 1000 else (det*p*p-1)//words+1, (det-1)//INT_MAX+1)
    limit = min(rows, (det-1)//passes+1)
    if words >= dense+pairs:
        slab = min(limit, (words-dense)//pairs)
        report.update(mode="full", outer=rows, slab=slab, planned_words=dense+slab*pairs)
    else:
        room = words-base
        slab = min(limit, 2048, max(1, room//4//(inner+rhs)))
        left = room-slab*inner
        outer = min(rows, max(slab, left//2//rhs))
        cache = min(rows, (left-outer*rhs)//(p+1))
        report.update(mode="streamed", outer=outer, slab=slab, singles=cache,
                      planned_words=base+inner*slab+outer*rhs+cache*(p+1))
    return report


def projected_bytes(rows, p, csr, row_csr, plan, rdm_tile):
    """Model check_ci_stream's fixed-input shapes, before device budgeting."""
    def prefix(width):
        total = 0
        for start in range(0, p, width):
            end = min(start+width, p)
            total += (end-start)*end*(end+1)//2
        return total

    pairs = p*(p+1)//2
    result = {}
    if plan['mode'] == 'streamed' and p <= 16**2 and rows*p <= INT_MAX:
        # First uncached column pair plus direct4. A second pass adds
        # the Fock correction to column 0, overwriting the singles.
        width = p if p <= 8 else 5
        weights = 2*(1+p+pairs)+4*prefix(width)+pairs
        outputs = 2*rows+p
        fixed = weights+outputs+rows*(1+p)+p*p+rows+p
        cols = 3*p+2
        outer = min(plan['outer'], INT_MAX//cols)
        slab = min(plan['slab'], INT_MAX//pairs)
        result['ci_rows_two_rhs_fock_direct4'] = row_csr+8*(fixed+slab*pairs+outer*cols+pairs*cols)
    if rdm_tile is not None:
        if p > 40**2:
            raise ValueError('Unsupported CUDA RDM dimensions')
        if not 0 < rdm_tile <= rows:
            raise ValueError('RDM tile must fit the CSF rows')
        # One diagonal D/F plus a transition D, complete excitation CSR.
        result['rdm_streamed_three_panels'] = csr+8*(rows*p+3*prefix(10)+rdm_tile*(pairs+3*p))
    return result


def estimate(table, states, cimaxchunk=DEFAULT_CHUNK, rdm_tile=None):
    with table.open('rb') as stream:
        header = stream.read(HEADER.size)
        if len(header) != HEADER.size:
            raise ValueError('Incomplete BGCSF01 header')
        magic, n, na, nb, det, rows, edges = HEADER.unpack(header)
        if (magic != b'BGCSF01\n' or not n or na != nb or na > n or not edges
                or not 0 < states <= rows <= det <= 2**32 or not 0 < cimaxchunk <= MAX_WORDS):
            raise ValueError('Invalid singlet CSF table, state count or cimaxchunk')
        p, q = n*n, n*(n+1)//2
        pairs = p*(p+1)//2
        # csf_rdm4::Table holds both the CSF transform and its transpose.
        csr = 8*(rows*p+1) + 12*edges
        # Only the streamed projection narrows the device offsets.
        row_csr = csr-8*((rows*p+1)//2) if edges < 2**32 else csr
        stream.seek(HEADER.size+8*rows)
        end = stream.read(8)
        if len(end) != 8:
            raise ValueError('Missing transform row pointers')
        entries, = struct.unpack('<Q', end)
        transform = 8*(rows+1)+12*entries
        if not entries or table.stat().st_size != HEADER.size+transform+csr:
            raise ValueError('Inconsistent BGCSF01 layout')
    workspace = row_plan(det, rows, p, states, cimaxchunk)
    m = rows*states
    singles = 8*rows*p
    # csf_sigma::Operator combines both orders of each off-diagonal pair
    # without coalescing any entries. Offsets are compact when nnz allows.
    symmetric = (4 if edges < 2**32 else 8)*(rows*q+1)+12*edges
    # No coefficient dictionary is read. Use the graph builder's maximum.
    graph = 8*((4*(rows*q+1)+5*edges+7)//8+65536)
    resident = graph+8*5*m
    trial = 8*(rows*(p+q+1)+states*p*(q+1)+q*(q+1)+rows*(q+1)//16)
    final = 8*(2*rows*p+states*p*(p+1))
    staging = 8*min(rows+1, 2**20)+12*min(edges, 2**23)
    return dict(
        dimensions=dict(nact=n, states=states, determinants=det, csf=rows, excitations=edges),
        ci_workspace=workspace,
        projection_examples_bytes=projected_bytes(rows, p, csr, row_csr, workspace, rdm_tile),
        host_bytes=dict(table=csr+transform+8*(det+1)+12*entries,
                        state_rdm_cache=8*m*(1+2*p), one_excitation_panel=singles,
                        # C-only roots stay live. The largest job holds local
                        # C columns, D_bra/F_bra, and at most one D_ket.
                        state_rdm_roots=8*m,
                        state_rdm_window=8*rows*(min(states, 2)*(1+p)+p),
                        state_rdm_bra_transpose=singles,
                        ci_min_budget=8*workspace['min_words'], z_pairs=8*m*q,
                        z_symmetric_csr=symmetric, optional_diagonal_plan=8*rows*q,
                        z_unfused_team=8*rows*(p+2*q),
                        z_final_ordered_ref_per_team=singles),
        # cuda/rdm.cu excludes output Grams and the row tile here. The two
        # response gates below mirror ci_projection.cuh and z_ci.cuh.
        device_bytes=dict(excitation_csr=csr, rdm_cached_fixed=csr+(2*states+1)*singles,
                          rdm_one_rhs_fixed=csr+2*singles,
                          rdm_streamed_fixed=csr+singles, rdm_sliced_fixed=singles,
                          ci_projection_min=csr+8*(rows*(6*p+8)+(4*p+5)*pairs),
                          ci_rows_fixed=row_csr+8*rows*(p+3),
                          z_streamed_resident_bound=resident, z_streamed_trial=trial,
                          z_streamed_final=final,
                          z_streamed_budget=max(3*resident, resident+max(trial,final,staging)),
                          z_resident=csr+8*m*(q+1+2*(q+2)),
                          z_scratch=8*(m*(p+q)+states*p*(q+1)+q*(q+1))),
        device_index_checks=dict(ci_projection=rows*(4*p+8) <= INT_MAX,
                                 z_trial=m*(p+q+2) <= INT_MAX),
        streamed_dimension_checks=dict(ci_rows=n <= 16 and rows*p <= INT_MAX and states <= 64,
                                       z_graph=2 <= n <= 14 and 2*na <= 14 and rows <= 2**22
                                       and states <= 3 and edges < 2**32))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('table', type=Path)
    parser.add_argument('--states', type=int, required=True)
    parser.add_argument('--cimaxchunk', type=int, default=DEFAULT_CHUNK)
    parser.add_argument('--rdm-tile', type=int, help='CSF rows per tile for the three-panel RDM example')
    args = parser.parse_args()
    print(json.dumps(estimate(**vars(args)), indent=2))
