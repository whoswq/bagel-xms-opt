# SPDX-License-Identifier: GPL-3.0-or-later
"""Repeated products of a fixed real matrix with narrow column panels."""
from functools import lru_cache
from pathlib import Path
import numpy as np


@lru_cache(16)
def _kernels(xp, width):
    source = Path(__file__).with_suffix(".cu").read_text()
    module = xp.RawModule(code=source, options=(f"-DPANEL_WIDTH={width}",))
    return tuple(module.get_function(name) for name in ("project", "expand"))


class PanelProducts:
    """Choose between library GEMM and a split contraction by shape and device.

    A is either C contiguous or its transpose. Only a few partial output
    vectors and a transposed RHS are temporary. Cache decisions for this
    solve, without retaining the operands or any physical system labels.
    """
    def __init__(self, xp, *, scratch=32 << 20):
        self.xp, self.scratch = xp, scratch
        self.choices = {}

    def _apply(self, a, x, trans, parts):
        xp = self.xp
        rows, cols = a.shape
        width = x.shape[1]
        kernel = _kernels(xp, width)[int(trans)]
        shape = (width, cols) if trans else (rows, width)
        z = xp.empty((parts,)+shape)
        grid = (cols+127)//128 if trans else rows
        kernel((grid, parts), (128 if trans else 256,),
               (np.int32(rows), np.int32(cols), a, xp.ascontiguousarray(x.T), z))
        y = z[0] if parts == 1 else z.sum(axis=0)
        return y.T if trans else y

    def __call__(self, a, x):
        xp = self.xp
        if (xp is np or x.ndim != 2 or a.ndim != 2 or not 1 < x.shape[1] <= 16 or
                x.dtype != np.float64 or a.dtype != x.dtype or a.size < 1 << 20 or
                a.shape[1] != x.shape[0] or max(a.shape) >= 2**31 or
                not (a.flags.c_contiguous or a.flags.f_contiguous)):
            return a @ x
        trans = not a.flags.c_contiguous
        base = a.T if trans else a
        key = a.shape, x.shape[1], trans
        if key not in self.choices:
            blocks = (a.shape[0]+127)//128 if trans else a.shape[0]
            sm = xp.cuda.Device().attributes["MultiProcessorCount"]
            splits = min(32, (a.shape[1]+255)//256,
                         max(1, (sm*12+blocks-1)//blocks),
                         (self.scratch//(8*x.shape[1])-len(x))//a.shape[0])
            if splits < 1:
                self.choices[key] = 0
                return a @ x
            try:
                _kernels(xp, x.shape[1])
            except xp.cuda.compiler.CompileException:
                self.choices[key] = 0
                return a @ x
            events = [xp.cuda.Event() for _ in range(3)]
            events[0].record()
            plain = a @ x
            events[1].record()
            trial = self._apply(base, x, trans, splits)
            events[2].record()
            events[2].synchronize()
            fast = (xp.cuda.get_elapsed_time(events[1], events[2]) <
                    xp.cuda.get_elapsed_time(events[0], events[1]))
            if fast:
                fast = bool(xp.allclose(plain, trial, atol=1.e-11, rtol=1.e-12))
            self.choices[key] = splits if fast else 0
            return plain
        splits = self.choices[key]
        return self._apply(base, x, trans, splits) if splits else a @ x
