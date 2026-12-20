"""Extract a fixed real SA3-CAS(10,10) trial and reference orbitals."""
import sys
from pathlib import Path

import numpy as np


def extract(src, out):
    data = np.load(src)
    n, nc, no = 778, 83, 93
    c, i, j = (data[key] for key in ('coeff', 'p', 'q'))
    group = np.repeat([0, 1, 2], [nc, no-nc, n-no])
    p, q = np.where(group[:, None] > group[None, :])
    if c.shape != (n, n) or not np.array_equal(i, p) or not np.array_equal(j, q):
        raise ValueError("Expected the TPE SA3-CAS(10,10) occupied and virtual frame")
    if not np.isfinite(c).all():
        raise ValueError("Nonfinite MO coefficients")
    c.T.astype('<f8').tofile(out/'coeff.bin')
    for key in ('mode', 'gradient'):
        v = data[key]
        length = np.linalg.norm(v)
        if not np.isfinite(length) or length == 0. or (key == 'mode' and abs(length-1) > 1e-10):
            raise ValueError("Invalid trial")
        x = np.zeros((n, n))
        x[p, q] = v/length
        trial = c @ (x-x.T)[:, :no]
        trial.T.astype('<f8').tofile(out/(key+'.bin'))


if __name__ == '__main__':
    extract(Path(sys.argv[1]), Path(sys.argv[2]))
