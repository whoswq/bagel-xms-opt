"""Phase-aligned S0/S1 overlaps and finite differences for the physical CSF graph."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import numpy as np

from .transport import overlap


def read_wave(path):
    with np.load(path, allow_pickle=False) as data:
        columns = tuple(data[key] for key in ("zero", "one", "two"))
        gram = sum(x.reshape(-1, 2).T @ x.reshape(-1, 2) for x in columns)
        if not np.allclose(gram, np.eye(2), rtol=0.0, atol=1.0e-9):
            raise ValueError("non-orthonormal wavefunction")
        return columns, data["mo"], int(data["a"]), int(data["ne"])


def aligned(matrix):
    """Fix only signs. Reject root changes or large geometry steps."""
    matrix = np.asarray(matrix)
    if matrix.shape != (2, 2) or not np.isfinite(matrix).all() or np.min(abs(matrix.diagonal())) < 0.99:
        raise ValueError("unresolved S0/S1 root correspondence")
    return matrix * np.sign(matrix.diagonal())


def central(minus, plus, step):
    """Return <0|d1> and the symmetric residual of the overlap derivative."""
    if not 0 < step < np.inf:
        raise ValueError("positive displacement in bohr required")
    tangent = (aligned(plus) - aligned(minus)) / (2 * step)
    return (tangent[0, 1] - tangent[1, 0]) / 2, np.linalg.norm(tangent + tangent.T)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("library", "bra_input", "bra_wave", "ket_input", "ket_wave"):
        p.add_argument(arg, type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    left, c, a, ne = read_wave(args.bra_wave)
    right, d, b, n = read_wave(args.ket_wave)
    if c.shape != d.shape or (a, ne) != (b, n):
        raise ValueError("incompatible molecular orbital spaces")
    fn = ct.CDLL(str(args.library.resolve()), mode=ct.RTLD_GLOBAL).native_mixed
    fn.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_int, ct.c_void_p]
    fn.restype = ct.c_int
    ao = np.empty((len(c), len(c)), order="F")
    if fn(bytes(args.bra_input), bytes(args.ket_input), len(c), ao.ctypes.data):
        raise RuntimeError("cross-geometry AO overlap failed")
    if args.device == "cuda":
        import cupy as xp
    else:
        xp = np
    value = overlap(left, right, c.T @ ao @ d, a, ne, xp=xp)
    aligned(value)
    with Path("overlap.json").open("x") as out:
        json.dump(value.tolist(), out, allow_nan=False)


if __name__ == "__main__":
    main()
