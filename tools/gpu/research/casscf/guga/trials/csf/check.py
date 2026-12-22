"""Compare projection blocks to the actual FP64 matrices without building any E_pq."""
from itertools import combinations
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[5] / 'csf_table'))
from generate_bgcsf import singlet_transform


def compare(check, n, ne):
    masks = sorted(sum(1 << j for j in occ) for occ in combinations(range(n), ne // 2))
    u = singlet_transform(masks, n)
    with subprocess.Popen([check], stdin=subprocess.PIPE) as child:
        with child.stdin as out:
            out.write(struct.pack('<3I', *u.shape, u.nnz))
            for mat in (u, u.T.tocsr()):
                for data, dtype in ((mat.indptr, '<u8'), (mat.indices, '<u4'), (mat.data, '<f8')):
                    out.write(np.asarray(data, dtype=dtype).tobytes())
        if child.wait():
            raise RuntimeError(f'CSF map check failed for CAS({ne},{n})')


if __name__ == '__main__':
    for n, ne in [(6, 6), (7, 6), (8, 8), (10, 12), (10, 10), (12, 12)]:
        compare(sys.argv[1], n, ne)
