"""Spin-free generators between singlet CSF spaces with fixed external slots.

The active orbitals precede the external slots. With no external slots the
rows have exactly the BGCSF01 order. The stack index is i*a+j for E_ij.
"""
import ctypes as ct
from dataclasses import dataclass, field
from functools import lru_cache
import operator
import os
from pathlib import Path
import shlex
import subprocess
from tempfile import TemporaryDirectory
import weakref

import numpy as np
from scipy.sparse import csr_matrix


@lru_cache(maxsize=1)
def _library():
    # A prebuilt library avoids including compilation in independent timings.
    path = os.environ.get("BAGEL_GUGA_LIBRARY")
    if path:
        lib = ct.CDLL(str(Path(path).resolve(strict=True)))
    else:
        source = Path(__file__).resolve().with_suffix(".cc")
        compiler = shlex.split(os.environ.get("CXX", "c++"))
        with TemporaryDirectory() as folder:
            dest = Path(folder) / "graph.so"
            subprocess.run(
                [
                    *compiler,
                    "-O3",
                    "-std=c++17",
                    "-shared",
                    "-fPIC",
                    "-I",
                    source.parents[6],
                    source,
                    "-o",
                    dest,
                ],
                check=True,
            )
            lib = ct.CDLL(str(dest))
    ptr = ct.c_void_p
    lib.guga_space.argtypes = [ct.c_int] * 3 + [ptr, ptr]
    lib.guga_space.restype = ptr
    lib.guga_free.argtypes = [ptr]
    lib.guga_free.restype = None
    lib.guga_rows.argtypes = [ptr, ptr, ct.c_int, ptr, ptr, ptr, ptr, ct.c_int]
    lib.guga_rows.restype = ct.c_int
    return lib


@dataclass(frozen=True)
class Space:
    """Fixed active electron count ne and ordered external occupations tail.

    The generator templates cover 14 spatial sites including the tail.
    The limit is on sites, not on electrons or singly occupied sites alone.
    """

    a: int
    ne: int
    tail: tuple = ()
    _ptr: int = field(init=False, repr=False, compare=False)
    _rows: int = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        for name in ("a", "ne"):
            object.__setattr__(self, name, operator.index(getattr(self, name)))
        object.__setattr__(self, "tail", tuple(map(operator.index, self.tail)))
        if not 1 <= self.a <= 12 or not 0 <= self.ne <= 2 * self.a:
            raise ValueError("require 1..12 active orbitals and a valid active electron count")
        if len(self.tail) > 3 or any(x not in (0, 1, 2) for x in self.tail):
            raise ValueError("expected up to three external occupations of 0, 1 or 2")
        if self.a + len(self.tail) > 14:
            raise ValueError("GUGA templates support up to 14 sites including external slots")
        if (self.ne + sum(self.tail)) % 2:
            raise ValueError("a singlet requires an even total electron count")
        tail = np.asarray(self.tail, dtype=np.int32)
        n = ct.c_int()
        lib = _library()
        ptr = lib.guga_space(self.a, self.ne, len(tail), tail.ctypes.data, ct.byref(n))
        if not ptr:
            raise MemoryError("cannot construct GUGA space")
        weakref.finalize(self, lib.guga_free, ptr)
        object.__setattr__(self, "_ptr", ptr)
        object.__setattr__(self, "_rows", n.value)

    def __len__(self):
        return self._rows

    def __reduce__(self):
        return Space, (self.a, self.ne, self.tail)


def generators(dst, src, pairs):
    """Stack the requested spatial E_ij vertically, in caller-supplied order."""
    if dst.a != src.a or len(dst.tail) != len(src.tail):
        raise ValueError("inconsistent active or external extents")
    pairs = [(operator.index(i), operator.index(j)) for i, j in pairs]
    n = dst.a + len(dst.tail)
    if any(min(i, j) < 0 or max(i, j) >= n for i, j in pairs):
        raise IndexError("generator orbital out of range")
    rows = len(dst) * len(pairs)
    if rows > np.iinfo(np.int32).max:
        raise OverflowError("too many GUGA rows, split generator list")
    indices = np.asarray(pairs, dtype=np.int32)
    ip = np.empty(rows + 1, dtype=np.int32)
    call = _library().guga_rows
    args = (dst._ptr, src._ptr, len(pairs), indices.ctypes.data, ip.ctypes.data)
    nnz = call(*args, None, None, 0)
    if nnz == -2:
        raise OverflowError("too many GUGA edges, split generator list")
    if nnz < 0:
        raise RuntimeError("GUGA template lookup failed")
    col = np.empty(nnz, dtype=np.int32)
    val = np.empty(nnz, dtype=np.float64)
    if nnz and call(*args, col.ctypes.data, val.ctypes.data, nnz) != nnz:
        raise RuntimeError("inconsistent GUGA graph size")
    return csr_matrix((val, col, ip), shape=(rows, len(src)))


def generator(dst, src, i, j):
    """Matrix of the spin-summed excitation from spatial orbital j to i."""
    return generators(dst, src, [(i, j)])


def stack(space):
    """All active-space generators, stacked by creation then annihilation."""
    return generators(space, space, ((i, j) for i in range(space.a) for j in range(space.a)))
