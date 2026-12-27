# SPDX-License-Identifier: GPL-3.0-or-later
"""Short-recurrence correction of coarse or refreshed singlet CSF Ritz vectors.

Only the small displacement is solved for in FP32. The *whole* refreshed
space is projected out, including both members of any degenerate pair.
A failed solve leaves both FP64 Ritz panels intact for ordinary Davidson.
"""
from contextlib import nullcontext
from time import perf_counter

import numpy as np

from .csf_solve import available, sync


class InvalidProjection(ArithmeticError):
    """The optional physical multiply did not give a usable projected block."""


class _Reject(Exception):
    pass


_DOTS = r"""
extern "C" __global__
void dots(long long n, const float *x, const float *y, double *partial) {
  x += n*blockIdx.y;
  double s = 0.;
  for (long long i = (long long)blockIdx.x*blockDim.x+threadIdx.x;
       i < n; i += (long long)gridDim.x*blockDim.x)
    s += (double)x[i]*(double)y[i];
  __shared__ double block[8];
  const int lane = threadIdx.x & 31;
  for (int offset=16; offset; offset/=2)
    s += __shfl_down_sync(0xffffffff, s, offset);
  if (!lane) block[threadIdx.x>>5] = s;
  __syncthreads();
  if (threadIdx.x < 32) {
    s = lane < 8 ? block[lane] : 0.;
    for (int offset=16; offset; offset/=2)
      s += __shfl_down_sync(0xffffffff, s, offset);
    if (!lane) partial[blockIdx.y*gridDim.x+blockIdx.x] = s;
  }
}
"""


class _Algebra:
    """Every full vector stays on the operator's device during a root solve."""

    def __init__(self, xp, q):
        self.xp, self.q = xp, q
        if xp is np:
            return
        nr, n = q.shape
        blocks = min(8192, (n+255)//256)
        self.partial = xp.empty((nr, blocks), dtype=np.float64)
        self.reduce = xp.RawKernel(_DOTS, "dots")
        self.remove = xp.ElementwiseKernel(
            "raw float32 q, raw float64 c, int64 n, int32 m", "float32 x",
            "double t=x; for (int j=0;j<m;++j) t-=c[j]*q[j*n+i]; x=t;",
            "csf_remove_projector")
        self.linear = xp.ElementwiseKernel(
            "float64 a, float32 x, float64 b, float32 y", "float32 z",
            "z=a*x+b*y;", "csf_axpby")
        self.scale = xp.ElementwiseKernel(
            "float32 r, float32 d, float64 w, bool inverse", "float32 z",
            "double g=fmax(0.07,(double)d-w); z=inverse?r/g:r*g;", "csf_precond")

    def dots(self, x, y):
        if self.xp is np:
            return np.einsum("ij,j->i", x, y, dtype=np.float64)
        tmp = self.partial[:len(x)]
        self.reduce((tmp.shape[1], len(x)), (256,), (np.int64(y.size), x, y, tmp))
        return tmp.sum(axis=1)

    def dot(self, x, y):
        return float(self.dots(x[None], y)[0])

    def project(self, x):
        c = self.dots(self.q, x)
        if self.xp is np:
            x -= c@self.q
        else:
            self.remove(self.q, c, np.int64(x.size), np.int32(len(c)), x)

    def combine(self, z, a, x, b, y):
        if self.xp is np:
            z[:] = a*x.astype(float)+b*y.astype(float)
        else:
            self.linear(a, x, b, y, z)

    def diagonal(self, z, r, d, w, inverse=True):
        if self.xp is np:
            den = np.maximum(d.astype(float)-w, 0.07)
            z[:] = r/den if inverse else r*den
        else:
            self.scale(r, d, w, inverse, z)


class _Preconditioner:
    """SPD block inverse with both directions of the CAS coupling.

    For D=max(H_qq-E,0.07), B=H_QP and S=max(H_PP-mu,0.07) in its
    eigenbasis, use diag(0,D^-1)+[I;-D^-1 B] S^-1 [I,-B^T D^-1].
    Couplings are read only from the existing CAS boundary contractions.
    """

    def __init__(self, op, alg, diag):
        self.op, self.alg, self.diag = op, alg, diag
        self.k = int(op.cas)
        self.coupled = bool(getattr(op, "to_cas", None) and getattr(op, "seeds", None))
        self.e, self.u = np.linalg.eigh(op.hpp)

    def prepare(self, energy, c):
        mu = energy
        if self.coupled:
            weight = float(c@c)
            if not np.isfinite(weight) or weight < 1.e-7:
                raise _Reject("lost_cas_weight")
            mu = (c@self.op.hpp@c)/weight
        self.inv = self.op.xp.asarray((self.u/np.maximum(self.e-mu, 0.07))@self.u.T)

    def apply(self, r, w, z):
        a, d, op, k = self.alg, self.diag, self.op, self.k
        a.diagonal(z, r, d, w)
        if self.coupled:
            xp = op.xp
            t = xp.zeros(k, dtype=np.float32)
            b = xp.zeros_like(r)
            pool = getattr(op, "scratch_pool", None)
            with nullcontext() if pool is None else xp.cuda.using_allocator(pool.malloc):
                # to_cas reads only Q. seeds reads only the CAS prefix.
                for block in op.to_cas:
                    block.apply(z, t)
                dz = (self.inv@(r[:k]-t)).astype(np.float32)
                for block in op.seeds:
                    block.apply(dz, b)
            xp.subtract(r[k:], b[k:], out=z[k:])
            a.diagonal(z[k:], z[k:], d[k:], w)
            z[:k] = dz
        else:
            z[:k] = self.inv@r[:k]
        a.project(z)


def _pcg(op, alg, pre, r, delta, p, z, w, shift, target, steps, action, stats,
         root, emit):
    """Solve P(H-E)P delta = P(E-H)x, with explicit rejection of bad curvature."""
    alg.project(r)
    delta.fill(0.)
    initial = best = np.sqrt(alg.dot(r, r))
    if not np.isfinite(initial):
        raise _Reject("nonfinite_rhs")
    if initial <= target:
        return 0, initial
    pre.apply(r, w, z)
    p[:] = z
    rho = alg.dot(r, z)
    stale = 0
    for it in range(1, steps+1):
        if not np.isfinite(rho) or rho <= 0.:
            raise _Reject("preconditioner")
        emit("inner_begin", root=root, inner=it)
        t = perf_counter()
        y = op.apply_reduced(p)
        sync(op.xp)
        dt = perf_counter()-t
        if y.dtype != np.float32 or y.shape != p.shape or not y.flags.c_contiguous:
            raise ValueError("Expected a contiguous FP32 action for refinement")
        action.seconds += dt
        action.calls += 1
        action.approx_calls += 1
        stats["vectors"] += 1
        stats["action_seconds"] += dt
        alg.combine(y, 1., y, op.constant-shift-w, p)
        alg.project(y)
        den = alg.dot(p, y)
        if not np.isfinite(den) or den <= 0.:
            raise _Reject("curvature")
        alpha = rho/den
        alg.combine(delta, 1., delta, alpha, p)
        alg.combine(r, 1., r, -alpha, y)
        del y
        norm = np.sqrt(alg.dot(r, r))
        if not np.isfinite(norm) or norm > 100*initial:
            raise _Reject("divergence")
        emit("inner_done", root=root, inner=it, residual=float(norm))
        if norm <= target:
            alg.project(delta)
            return it, norm
        if norm < 0.85*best:
            stale, best = 0, norm
        else:
            stale += 1
            if stale >= 10:
                raise _Reject("stagnation")
        pre.apply(r, w, z)
        new = alg.dot(r, z)
        alg.combine(p, 1., z, new/rho, p)
        rho = new
    raise _Reject("inner_limit")

def _run(action, v, trial, rot, w, shift, diag, tol, steps, tile, stats, emit, host_free, coarse):
    op, xp = action.op, action.xp
    nr, n = v.shape
    device = xp is not np
    # input is a reserved FP64 column. Reuse its two halves for r and delta.
    # Allow space for diagonal, p, z, the larger of H p and the feedback,
    # small Gram reductions and variation in the operator's own temporaries.
    scratch = 4*n*(nr+4) + 16*op.cas**2 + 8*nr*8192
    if not device:
        # CPU simulation also needs r, delta and NumPy FP64 expressions.
        scratch += 8*n*(nr+7)
        if scratch > host_free or scratch > available(np)*0.9:
            raise _Reject("host_memory")
    stats["extra_bytes"] = scratch
    if device:
        pool = xp.get_default_memory_pool()
        pool.free_all_blocks()
        if scratch > available(xp)*0.94:
            raise _Reject("device_memory")
    q = xp.empty((nr, n), dtype=np.float32)
    d = xp.empty(n, dtype=np.float32)
    t = perf_counter()
    if device:
        # Form a small-origin diagonal *before* rounding to float.
        action._copy(action.input, np.ascontiguousarray(diag), True)
        stats["h2d_bytes"] += n*8
        xp.subtract(action.input, shift, out=d)
        for i in range(nr):
            action._copy(q[i], v[i], True)
            stats["h2d_bytes"] += n*4
        r, delta = action.input.view(np.float32).reshape(2, n)
        sync(xp)
    else:
        q[:] = v
        d[:] = diag-shift
        r, delta = np.empty((2, n), dtype=np.float32)
    stats["h2d_seconds"] += perf_counter()-t if device else 0.
    alg = _Algebra(xp, q)
    pre = _Preconditioner(op, alg, d)
    stats["feedback"] = pre.coupled
    p, z = xp.empty_like(r), xp.empty_like(r)
    # Store the displacement in the first half of each dead trial row. Avoid
    # modifying V/HV until *all* roots succeeded and all CUDA work completed.
    updates = trial.view(np.float32)[:, :n]
    for i in range(nr):
        t = perf_counter()
        if device:
            action._copy(r, trial[i], True)
            stats["h2d_bytes"] += n*4
            stats["h2d_seconds"] += perf_counter()-t
        else:
            r[:] = trial[i]
        # Recover (E-H)x from the diagonal proposal without subtracting
        # nearly equal FP32 energies. Ritz energies w use the shifted origin.
        alg.diagonal(r, r, d, w[i], False)
        pre.prepare(shift+w[i], rot[i]@v[:, :op.cas])
        it, norm = _pcg(op, alg, pre, r, delta, p, z, w[i], shift, 0.5*tol,
                        steps, action, stats, i, emit)
        stats["inner_iterations"].append(it)
        stats["linear_residual"].append(float(norm))
        t = perf_counter()
        if device:
            action._copy(delta, updates[i], False)
            stats["d2h_bytes"] += n*4
            stats["d2h_seconds"] += perf_counter()-t
        else:
            updates[i] = delta
    sync(xp)
    # Commit only small, finite corrections; a poorly isolated subspace
    # should instead be treated by the outer Davidson method.
    from .csf_offload import _tiles
    delta2 = np.zeros(nr)
    for sl in _tiles(n, tile):
        a = updates[:, sl]
        delta2 += np.einsum("ij,ij->i", a, a, dtype=np.float64)
    if not np.all(delta2 < (0.04 if coarse else 0.01)**2):
        raise _Reject("large_displacement")
    stats["displacement"] = np.sqrt(delta2).tolist()
    return updates


def refine(action, v, trial, rot, w, shift, diag, tol, steps, tile, emit, host_free,
           *, host=None, coarse=False):
    """Try one projected correction, falling back before modifying V on rejection.

    Trial is scratch even on failure. Rebuild it in Davidson before using it.
    Only the small-signal solve is approximate; the physical check is mandatory.
    """
    t = perf_counter()
    stats = dict(vectors=0, action_seconds=0., h2d_seconds=0., d2h_seconds=0., h2d_bytes=0, d2h_bytes=0,
                 inner_iterations=[], linear_residual=[], rejected=None,
                 device=action.xp is not np)
    if coarse:
        action.coarse_inner = stats
    else:
        action.inner = stats
    try:
        updates = _run(action, v, trial, rot, w, shift, diag, tol, steps, tile, stats,
                       emit, host_free, coarse)
    except _Reject as exc:
        stats["rejected"] = str(exc)
    except MemoryError:
        # The mandatory CPU panels were preallocated. Failure to reserve
        # device vectors or optional workspace leaves those panels intact.
        stats["rejected"] = "memory"
    if action.xp is not np:
        action.xp.get_default_memory_pool().free_all_blocks()
    if stats["rejected"] is None:
        # Do not try to resume Davidson on partially committed panels.
        if host is not None:
            host.rotate(v, rot, tile, updates)
        else:
            from .csf_offload import _tiles
            for sl in _tiles(v.shape[1], tile):
                v[:, sl] = rot@v[:, sl] + updates[:, sl]
    stats["transfer_seconds"] = stats["h2d_seconds"]+stats["d2h_seconds"]
    stats["seconds"] = perf_counter()-t
    emit("inner_finish", details=stats)
    return stats["rejected"] is None


def verify_block(x, images, apply, emit, tile, shift, previous=None, *, host=None):
    """One physical application per root. Rotate X and HX by the same small Ritz solve."""
    from scipy.linalg import eigh
    from .csf_offload import _tiles
    nroot, n = x.shape
    for i in range(nroot):
        apply(x[i], images[i], "validation", i)
    if host is not None:
        s, h = host.verify_project(x, images, shift, tile)
    else:
        s = np.zeros((nroot, nroot))
        h = np.zeros_like(s)
        for sl in _tiles(n, tile):
            col, y = x[:, sl], images[:, sl]
            y -= shift*col
            s += col@col.T
            h += col@y.T
    if not np.isfinite(s).all() or np.max(abs(s-np.eye(nroot))) > 1.e-3:
        raise ArithmeticError("Invalid corrected CSF metric")
    if not np.isfinite(h).all() or np.max(abs(h-h.T)) > 1.e-9:
        raise InvalidProjection("Non-Hermitian or nonfinite physical projection")
    if previous is not None:
        # A common scalar error in the checked H shifts all Rayleigh
        # quotients without changing their residuals or Hermiticity. For
        # Y=X+d, d solving the projected correction, d^T(H-w)d = -d^T r
        # up to the linear residual. Check the Rayleigh change before rotation.
        w, err, length, linear = previous
        bound = (err+np.asarray(linear))*np.asarray(length)+1.e-9
        if np.any(abs(h.diagonal()-w*s.diagonal()) > bound):
            raise InvalidProjection("Inconsistent physical energy after projected correction")
    e, c = eigh((h+h.T)*0.5, (s+s.T)*0.5)
    if host is not None:
        norms, metric = host.verify_rotate(x, images, c.T, e, tile)
    else:
        norms = np.zeros(len(e))
        metric = np.zeros_like(s)
        for sl in _tiles(n, tile):
            z = c.T@x[:, sl]
            r = c.T@images[:, sl] - e[:, None]*z
            norms += np.einsum("ij,ij->i", r, r)
            metric += z@z.T
            x[:, sl] = z
    err = np.sqrt(norms)
    ortho = float(np.max(abs(metric-np.eye(nroot))))
    if not (np.isfinite(err).all() and ortho < 1.e-9):
        raise InvalidProjection(f"Final physical residuals {err}, orthogonality {ortho}")
    for i in range(nroot):
        emit("validation", root=i, energy_Eh=float(e[i]+shift), residual=float(err[i]))
    return e+shift, err, ortho
