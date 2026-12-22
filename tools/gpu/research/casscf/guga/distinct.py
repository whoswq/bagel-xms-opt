"""Count exact FP64 values on the original ordered excitation table."""
import struct
import sys
from pathlib import Path

import numpy as np


def count(path):
    with path.open('rb') as f:
        magic, n, a, b, _, m, nz = struct.unpack('<8s6Q', f.read(56))
        if magic != b'BGCSF01\n' or a != b or a > 6 or not 2 <= n <= 12 or a > n:
            raise ValueError('Expected a singlet table up to CAS(12,12)')
        f.seek(8*m, 1)
        u, = struct.unpack('<Q', f.read(8))
        f.seek(12*u + 8*(n*n*m+1) + 4*nz, 1)
        unique = set()
        for i in range(0, nz, 1 << 20):
            size = min(1 << 20, nz-i)
            x = np.fromfile(f, dtype='<f8', count=size)
            if x.size != size or not np.isfinite(x).all():
                raise ValueError('Bad excitation table')
            unique.update(np.unique(x).tolist())
    print(2*a, n, m, nz, len(unique), (len(unique)-1).bit_length())


if __name__ == '__main__':
    print('nelec norb ncsf nnz distinct bits')
    for arg in sys.argv[1:]:
        count(Path(arg))
