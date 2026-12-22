"""Half-filled singlet sizing. Never build, load or enable a 16-orbital table."""
from math import comb
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / 'exploratory/scale'))
from csf_counts import excitation_counts, projection_nnz, HEADER, validate_counts


def budget(n, roots, tile, space):
    if n not in (8, 10, 12, 14, 16) or roots<1 or tile<1 or not 2<=space<=20:
        raise ValueError("Unsupported dimension")
    m, e, _ = excitation_counts(n)
    d = comb(n,n//2)**2
    if m != d - comb(n,n//2-1)**2 or roots>m:
        raise ValueError("Inconsistent singlet dimensions")
    u = projection_nnz(n)
    p = n*(n+1)//2
    table = 8*((1+n*n)*m+2)+12*(u+e)
    # Columns in the original CPU and GPU sparse layouts are indexed
    # differently from the proposed spin templates. These are separate
    # array sizes and mutually exclusive scenarios, never a total peak.
    sizes = dict(
        bgcsf_file=HEADER.size+table,
        bgcsf_host_both_orientations=table+8*(d+1)+12*u,
        old_graph_edge_payload_only=5*e,
        full_sigma_one_state=8*m*(2*p+1),
        ordered_one_state=8*m*n*n,
        default_basis_images=8*m*2*roots*21,
        one_vector=8*m,
        roots=8*m*roots,
        tiled_sigma_and_ordered_shared=8*min(m,tile)*(2*p+1),
        short_basis_images=8*m*2*roots*(space+1),
        short_davidson_large_buffers=8*m*(2*roots*(space+1)+2*roots+1),
    )
    return dict(orbitals=n, states=roots, rows=m, pairs=p, ordered_links=e,
                projection_nnz=u, row_pair_cells=m*p, column_bits=(m-1).bit_length(),
                global_offset_bits=e.bit_length(), tile_rows=tile, subspace=space,
                bytes=sizes, GiB={k: round(v/2**30, 6) for k,v in sizes.items()})


if __name__ == '__main__':
    validate_counts()
    print(json.dumps(budget(16,5,262144,4),indent=2))
