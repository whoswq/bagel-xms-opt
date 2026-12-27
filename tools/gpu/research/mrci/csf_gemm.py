# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional CuPy adapter for the XMS Ozaki II route.

Build the shared library outside the Python package, for example from the
repository root with CUDA and GEMMul8 configured for the target device:

    nvcc -std=c++20 -arch=native -O3 -shared -Xcompiler -fPIC -DBAGEL_GEMMUL8 \
      -I. -I"$GEMMUL8_ROOT/include" tools/gpu/research/mrci/csf_gemm.cu \
      "$GEMMUL8_ROOT/lib/libgemmul8.a" -lcublas -lcublasLt -o "$BUILD_DIR/libcsfgemm.so"

Use one Gemm per device, thread and stream. Inputs stay on the device.
"""
import ctypes as ct
from operator import index
from pathlib import Path
from threading import get_ident

import numpy as np


def _load(path):
    lib = ct.CDLL(str(Path(path).resolve()))
    i, p, z = ct.c_int, ct.c_void_p, ct.c_size_t

    def signature(name, result, *args):
        func = getattr(lib, "csf_gemm_"+name)
        func.argtypes, func.restype = args, result

    signature("error", ct.c_char_p)
    signature("create", i, ct.POINTER(p), i, i, z, p)
    signature("destroy", None, p)
    signature("bytes", i, i, i, i, i, ct.POINTER(z))
    signature("apply", i, p, i, i, i, i, i, p, p, p, i, z)
    signature("stats", None, p, ct.POINTER(z), ct.POINTER(ct.c_double))
    if hasattr(lib, "csf_gemm_snapshot"):
        signature("snapshot", i, p, p, p, z, i)
        signature("unpack", i, p, p, p, i, i, i)
    return lib


class Gemm:
    """Callable equivalent to a @ b on CuPy arrays.

    XMS validates a new shape against native DGEMM before accepting it.
    adaptive=False disables the small-product and timing gates only. The
    persistent XMS allocation is bounded by workspace_bytes. A separate
    pack_bytes limit bounds temporary transposes for split or broadcast
    products. Optional scratch is an exclusive, contiguous CuPy workspace
    for this packing, disjoint from operands. Neither limit includes the
    output or the cuBLAS handle. Pass scratch only if it is free on entry.

    tune=True broadens eligibility to narrower products. When adaptive,
    measure complete repeated products after priming, including packing.
    quick_tune=True keeps the tuned size gates and panel validation but
    omits a second, full native product solely for timing. Each instance
    owns an independent XMS route even if the moduli differ.
    cache_bytes optionally reserves one FP64 snapshot to protect reuse
    of the encoded operand across calls. XMS owns the encoded bytes.
    """

    _snapshot = None
    tune = False
    quick_tune = False

    def __init__(self, path, *, moduli=18, workspace_bytes=512 << 20, adaptive=True,
                 pack_bytes=256 << 20, scratch=None, tune=False, cache_bytes=0, quick_tune=False):
        self.moduli, self.workspace_bytes = index(moduli), index(workspace_bytes)
        self.pack_bytes, self.adaptive = index(pack_bytes), bool(adaptive)
        self.tune, cache_bytes = bool(tune), index(cache_bytes)
        self.quick_tune = bool(quick_tune)
        if self.quick_tune and not self.tune:
            raise ValueError("Quick panel tuning requires tune=True")
        if self.moduli not in (18, 20) or min(self.workspace_bytes, self.pack_bytes, cache_bytes) < 0:
            raise ValueError("Expected 18 or 20 moduli and nonnegative workspace limits")
        import cupy as cp
        self.cp, self.device = cp, cp.cuda.Device()
        self.stream, self.thread = cp.cuda.get_current_stream(), get_ident()
        self.scratch = None
        if scratch is not None:
            if (not isinstance(scratch, cp.ndarray) or not scratch.flags.c_contiguous
                    or scratch.device.id != self.device.id or scratch.data.ptr % 8):
                raise ValueError("Expected aligned contiguous device scratch")
            raw = scratch.reshape(-1).view(cp.uint8)
            self.pack_bytes = min(self.pack_bytes, raw.size)
            self.scratch = raw[:self.pack_bytes//8*8].view(cp.float64)
        self.lib = _load(path)
        self._source = None
        if cache_bytes:
            if not hasattr(self.lib, "csf_gemm_snapshot"):
                raise RuntimeError("Rebuild libcsfgemm for cache support")
            try:
                self._snapshot = cp.empty(cache_bytes//8, dtype=cp.float64)
            except cp.cuda.memory.OutOfMemoryError:
                self._snapshot = None
        self.plan = ct.c_void_p()
        # Tuned mode owns the size and optional timing gates. Route still
        # validates every new panel shape and screens operands on reuse.
        gate = self.adaptive and not self.tune
        self._check(self.lib.csf_gemm_create(ct.byref(self.plan), self.moduli, gate,
                                             self.workspace_bytes, self.stream.ptr))
        self._plans = {}
        self._timed = set()
        self.cache_checks = self.cache_changes = self.timing_bypasses = 0
        self.bypassed = self.pack_peak = 0

    def _check(self, code):
        if code < 0:
            raise RuntimeError(self.lib.csf_gemm_error().decode())
        return code

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if getattr(self, "plan", None):
            with self.device:
                self.lib.csf_gemm_destroy(self.plan)
            self.plan = None
            self._snapshot = None

    def __del__(self):
        self.close()

    def stats(self):
        if not self.plan:
            raise RuntimeError("Closed GEMM adapter")
        counts, metrics = (ct.c_size_t*8)(), (ct.c_double*2)()
        self.lib.csf_gemm_stats(self.plan, counts, metrics)
        names = ("ozaki_calls", "fp64_calls", "ozaki_probes", "ozaki_rejected", "ozaki_reuse",
                 "ozaki_abs_fallback", "work_bytes", "cublas_version")
        result = dict(zip(names, counts), ozaki_error=metrics[0], ozaki_ratio=metrics[1],
                      moduli=self.moduli, bypassed=self.bypassed, pack_peak=self.pack_peak)
        if self.tune or self._snapshot is not None:
            result.update(timed=len(self._timed), timing_bypasses=self.timing_bypasses,
                          cache_bytes=0 if self._snapshot is None else self._snapshot.nbytes,
                          cache_checks=self.cache_checks, cache_changes=self.cache_changes)
        if self.quick_tune:
            result["quick_tune"] = True
        return result

    def _stationary(self, m, k):
        # Transposing GEMM changes which output dimension is padded by
        # GEMMul8. Avoid an expensive padded output to save a small encode.
        return (self._snapshot is not None and (1 << 20) <= m*k < self._snapshot.size
                and ((m+255)//256)*256 <= 1.125*m)

    def _match(self, panel):
        key = panel.data.ptr, panel.shape, panel.strides
        check = self._source == key
        self._source = None
        same = self._check(self.lib.csf_gemm_snapshot(
            self.plan, panel.data.ptr, self._snapshot.data.ptr, panel.size, check))
        self.cache_checks += int(check)
        self.cache_changes += int(check and not same)
        self._next_source = key
        return bool(same)

    def _choose(self, m, n, k, batches, fortran):
        # 2-D products split the longer free axis. A broadcast product
        # combines whole batch members into one wide matrix.
        if k > 65536 or not self.workspace_bytes:
            return None
        columns = batches > 1 or n > m
        transpose = batches > 1 and self._stationary(m, k)
        count = batches if batches > 1 else (n if columns else m)
        limit = 65535//n if batches > 1 else 65535

        def trial(width):
            rows = m if columns else width
            cols = (n*width if batches > 1 else width) if columns else n
            if max(rows, cols) > 65535:
                return None
            pack = 0
            if batches > 1 or (columns and width < count):
                pack = cols*(m+k)
            elif width < count and fortran:
                pack = rows*k
            if 8*pack > self.pack_bytes:
                return None
            if transpose:
                rows, cols = cols, rows
            need = ct.c_size_t()
            self._check(self.lib.csf_gemm_bytes(rows, cols, k, self.moduli, ct.byref(need)))
            if need.value <= self.workspace_bytes:
                return columns, width, pack, need.value
            return None

        if count <= limit:
            full = trial(count)
            if full is not None:
                return full
        lo, hi = 0, min(limit, count-1)
        while lo < hi:
            mid = (lo+hi+1)//2
            if trial(mid) is None:
                hi = mid-1
            else:
                lo = mid
        if not lo:
            return None
        if self.tune and batches > 1:
            # Avoid a short final GEMM and preserve more consecutive equal shapes.
            pieces = (count+lo-1)//lo
            width = (count+pieces-1)//pieces
            if self.quick_tune and count % width:
                # Each distinct shape needs its own native validation.
                # Prefer a nearby divisor so one trial covers every panel.
                # Otherwise keep a small remainder if that avoids a second
                # nearly full-size trial without sacrificing a wide GEMM.
                for w in range(width-1, (3*width-1)//4, -1):
                    if count % w == 0:
                        return trial(w)
                q, r = divmod(count, pieces)
                if q >= 4 and 4*r <= q and n*r >= 128:
                    return trial(q)
            return trial(width)
        return trial(lo//128*128 if lo >= 512 and batches == 1 else lo)

    def _product(self, a, b, c, reuse, need):
        return self._check(self.lib.csf_gemm_apply(
            self.plan, len(a), b.shape[1], len(b), not a.flags.c_contiguous,
            not b.flags.c_contiguous, a.data.ptr, b.data.ptr, c.data.ptr, reuse, need))

    def _run(self, a, b, out, choice):
        columns, width, pack, need = choice
        m, k = a.shape
        n = b.shape[-1]
        transpose = b.ndim == 3 and self._stationary(m, k)
        reuse = False
        if transpose:
            reuse = self._match(a)
        elif b.ndim == 2 and not columns and self._snapshot is not None and (
                1 << 18) <= b.size < self._snapshot.size:
            reuse = self._match(b)
        else:
            self._source = None
        if not pack and width == (n if columns else m):
            return self._product(a, b, out, reuse, need)
        buf = self.scratch
        if pack:
            self.pack_peak = max(self.pack_peak, pack*8)
            if buf is None:
                buf = self.cp.empty(pack, dtype=self.cp.float64)
        used = 0
        if b.ndim == 3:
            for j in range(0, len(b), width):
                tile = b[j:j+width]
                w = len(tile)*n
                x = buf[:k*w].reshape(k, w)
                y = buf[k*w:(k+m)*w].reshape(m, w)
                x.reshape(k, -1, n)[:] = tile.transpose(1, 0, 2)
                if transpose:
                    # x.T @ a.T puts a on the cuBLAS left. Only a is fixed
                    # as the input panel and output are overwritten in place.
                    used += self._product(x.T, a.T, y.reshape(w, m), reuse or j != 0, need)
                    self._check(self.lib.csf_gemm_unpack(
                        self.plan, y.data.ptr, out[j:].data.ptr, len(tile), m, n))
                else:
                    used += self._product(a, x, y, False, need)
                    out[j:j+width] = y.reshape(m, -1, n).transpose(1, 0, 2)
        elif columns:
            for j in range(0, n, width):
                w = min(width, n-j)
                x = buf[:k*w].reshape(k, w)
                y = buf[k*w:(k+m)*w].reshape(m, w)
                x[:] = b[:, j:j+w]
                used += self._product(a, x, y, False, need)
                out[:, j:j+w] = y
        else:
            # Only here is B (the left operand in column-major order)
            # guaranteed unchanged across consecutive calls to Route.
            for i in range(0, m, width):
                x = a[i:i+width]
                if pack:
                    z = buf[:x.size].reshape(x.shape)
                    z[:] = x
                    x = z
                used += self._product(x, b, out[i:i+width], reuse or i != 0, need)
        return used

    def __call__(self, a, b):
        cp = self.cp
        if (not self.plan or get_ident() != self.thread or cp.cuda.Device().id != self.device.id
                or cp.cuda.get_current_stream().ptr != self.stream.ptr):
            raise RuntimeError("Use an open GEMM adapter on its original thread, device and stream")
        if any(not isinstance(x, cp.ndarray) or x.device.id != self.device.id for x in (a, b)):
            raise ValueError("Expected CuPy matrices on the configured device")
        if (a.dtype != np.float64 or b.dtype != np.float64 or not a.size or not b.size
                or a.ndim not in (2, 3) or b.ndim not in (2, 3) or a.shape[-1] != b.shape[-2]
                or (a.ndim == 3 and b.ndim == 3)):
            self.bypassed += 1
            return a @ b
        if b.ndim == 3 and len(b) == 1:
            return self(a, b[0])[None]

        # A batch on the right is explicitly packed even for strided input.
        # Flatten a batch on the left only after budgeting any needed copy.
        copy_a = not (a.flags.c_contiguous or (a.ndim == 2 and a.flags.f_contiguous))
        copy_b = not (b.flags.c_contiguous or b.flags.f_contiguous)
        if not self.tune and (copy_a or copy_b):
            self.bypassed += 1
            return a @ b
        copy_b = copy_b and b.ndim == 2
        extra = int(copy_a)*a.nbytes+int(copy_b)*b.nbytes
        k, n = a.shape[-1], b.shape[-1]
        m, batches = a.size//k, len(b) if b.ndim == 3 else 1
        fortran = not (a.flags.c_contiguous or copy_a)
        key = (m, n, k, batches, fortran, not b.flags.c_contiguous, extra)
        fresh = key not in self._plans
        if fresh:
            if self.tune:
                # Very small K with a narrow result spends more time encoding
                # than multiplying. Longer dots can pay off even at low M.
                small = (min(m, n*batches) < 32 or k < 64 or
                         (k < 128 and min(m, n*batches) < 512) or m*n*batches*k < 150000000)
            else:
                small = min(m, n*batches) < 128 or k < 512 or m*n*batches*k < 500000000
            choice = None if self.adaptive and small else self._choose(*key[:5])
            if choice is not None and extra+8*choice[2] > self.pack_bytes:
                choice = None
            self._plans[key] = choice
        choice = self._plans[key]
        if choice is None:
            self.bypassed += 1
            return a @ b

        out = x = y = None
        timed = (self.tune and self.adaptive and not self.quick_tune
                 and not fresh and key not in self._timed)
        try:
            if timed:
                # Reuse the output. The priming call included JIT and full
                # validation, so compare steady products on the next call.
                start, middle, end = (cp.cuda.Event() for _ in range(3))
                start.record()
                # CuPy's generalized ufunc with out= may materialize the
                # broadcast static matrix for every batch. The ndarray
                # operator uses the same strided path as the regular action.
                out = cp.ascontiguousarray(a @ b)
                middle.record()
            else:
                out = cp.empty((*b.shape[:-2], *a.shape[:-1], n), dtype=cp.float64)
            x = cp.ascontiguousarray(a) if copy_a else a
            y = cp.ascontiguousarray(b) if copy_b else b
            self.pack_peak = max(self.pack_peak, extra+8*choice[2])
            self._next_source = None
            used = self._run(x.reshape(m, k), y, out.reshape(*b.shape[:-2], m, n), choice)
            self._source = self._next_source if used else None
            if timed:
                end.record()
                end.synchronize()
                native = cp.cuda.get_elapsed_time(start, middle)
                candidate = cp.cuda.get_elapsed_time(middle, end)
                self._timed.add(key)
                if not 0 < candidate < native:
                    self._plans[key] = None
                    self.timing_bypasses += 1
        except cp.cuda.memory.OutOfMemoryError:
            self._source = None
            self._plans[key] = None
            self.bypassed += 1
        else:
            if self.adaptive and not used:
                self._plans[key] = None
            return out
        # Let the exception release any temporary packing buffers first.
        del out, x, y
        return a @ b
