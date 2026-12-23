"""Multistate spin-scalar Dyall PT2 in singlet GUGA spaces.

The ordered external slots are represented by singly occupied spectator
orbitals. The first spatial slot is a column label, with its spin retained
in the CSF coupling tree. Exterior indices never enlarge the active graph.
"""
from math import comb, sqrt
from time import perf_counter

import numpy as np

from . import graph, integrals, response
from .sigma import Hamiltonian, Map


def _host(xp, x):
    return x if xp is np else xp.asnumpy(x)


def _sync(xp):
    if xp is not np:
        xp.cuda.get_current_stream().synchronize()


def _moments(source, op, k, center, xp, powers=None):
    """Two neighboring moments per Hamiltonian action, centered before powers."""
    x = source.pop()
    out = xp.empty((2 * k, x.shape[1], x.shape[1]))
    for j in range(k):
        if powers is not None:
            powers.append(x)
        out[2 * j] = x.T @ x
        y = op(x, center)
        out[2 * j + 1] = x.T @ y
        x = y
    return out


def _shift(moments, delta, xp):
    m = len(delta)
    shift = xp.tile(delta, moments.shape[1] // m)
    # Descending updates preserve each original lower moment.
    for j in reversed(range(1, len(moments))):
        power = shift
        for i in reversed(range(j)):
            moments[j] += moments[i] * (comb(j, i) * power)
            if i:
                power = power * shift
    return moments


def _contract(out, active, v, delta, m, xp):
    """Convolve retained orbital shifts and active moments, with one free index.

    v is (retained orbital, free orbital, operator). For triples, contracting
    the small operator pair first avoids large tensors with two root indices.
    """
    nr, nf, no = v.shape
    nt = len(active)
    if no < nt * m * m and nf * no < 4096:
        left = v.reshape(nr, nf * no)
        right = left
        blocks = active.reshape(nt, no, m, no, m).transpose(1, 3, 0, 2, 4).reshape(no * no, -1)
        for j in range(nt):
            if j:
                right = right * delta[:, None]
            gram = (left.T @ right).reshape(nf, no, nf, no).transpose(0, 2, 1, 3)
            z = (gram.reshape(nf * nf, -1) @ blocks[:, : (nt - j) * m * m]).reshape(nf, nf, nt - j, m, m)
            weights = xp.asarray([comb(j + t, j) for t in range(nt - j)])
            out[j:] += z.transpose(2, 0, 3, 1, 4).reshape(nt - j, nf * m, nf * m) * weights[:, None, None]
    else:
        left = v.transpose(1, 0, 2).reshape(nf, -1)
        for i, gram in enumerate(active):
            z = (v.reshape(-1, no) @ gram.reshape(no, -1)).reshape(nr, nf, m, no, m)
            z = z.transpose(0, 3, 4, 1, 2).reshape(nr * no, -1)
            w = left
            for j in range(nt - i):
                if j:
                    w = (w.reshape(nf, nr, no) * delta[None, :, None]).reshape(nf, -1)
                out[i + j] += comb(i + j, j) * (w @ z).reshape(nf * m, nf * m)
            del z


class Problem:
    def __init__(self, h, eri, nclosed, a, ne, enuc, ci, frozen, xp, max_mib):
        self.xp, self.a, self.ne = xp, a, ne
        self.p = p = nclosed - frozen
        self.o = p + a
        self.cap = int(max_mib * 2**20)
        self.max_mib = max_mib
        if ne % 2 or not 0 < ne < 2 * a:
            raise ValueError("expected a nontrivial singlet active space")
        self.ref = graph.Space(a, ne)
        if (
            ci.ndim != 2
            or not np.isrealobj(ci)
            or len(ci) != len(self.ref)
            or ci.shape[1] < 1
            or not np.isfinite(ci).all()
            or np.linalg.norm(ci.T @ ci - np.eye(ci.shape[1])) >= 1.0e-10
        ):
            raise ValueError("expected orthonormal real CSF columns in BGCSF01 order")
        self.m = m = ci.shape[1]
        c = xp.asarray(ci, dtype=xp.float64, order="C")
        op = Hamiltonian(self.ref, xp, self.cap // 2)
        images = op.op(c).reshape(a * a, -1)
        dm = _host(xp, (images @ c.ravel()).reshape(a, a) / m)
        if abs(np.trace(dm) - ne) > 1.0e-9:
            raise ValueError("invalid CSF occupation")
        self.integral_profile = {}
        self.fc, self.g, eps, self.ecore, self.rotation = integrals.prepare(
            h, eri, nclosed, a, enuc, frozen, dm, xp, max_mib, profile=self.integral_profile
        )
        self.eps = xp.asarray(eps)
        self.ha = self.fc[p : p + a, p : p + a]
        self.ga = integrals.active(self.g, p, a)
        hc = op.bind(self.ha, self.ga)(c)
        model = _host(xp, c.T @ hc)
        self.residual = float(xp.linalg.norm(hc - c @ xp.asarray(model)))
        if not np.isfinite(self.residual) or self.residual >= 1.0e-7:
            raise ValueError(f"CAS model is not a spectral subspace: {self.residual:.5g}")
        e, self.u = np.linalg.eigh((model + model.T) * 0.5)
        self.e = xp.asarray(e)
        self.origin = float(e.mean())
        self.c = c @ xp.asarray(self.u)
        self.images = (images.reshape(-1, m) @ xp.asarray(self.u)).reshape(a * a, -1)
        self.occ = xp.arange(p)
        self.vir = xp.arange(self.o, len(eps))
        self.act = xp.arange(p, p + a)

    def _map(self, dst, src, pairs):
        return Map(graph.generators(dst, src, pairs), self.xp)

    def _single(self, hole, full):
        """One open slot. Apply the a^3 integral combinations before E_ai / E_iu."""
        a, xp, u, m = self.a, self.xp, self.act, self.m
        src = graph.Space(a, self.ne, (2 if hole else 0,))
        target = graph.Space(a, self.ne + (1 if hole else -1), (1,))
        pairs = [(i, a) if hole else (a, i) for i in range(a)]
        if not full:
            labels = self._map(target, src, pairs)(self.c)
            return target, labels.reshape(a, len(target), m).transpose(1, 0, 2).reshape(len(target), -1)
        free = self.occ if hole else self.vir
        cols = len(free) * m
        if 8 * cols * (len(self.ref) + 2 * len(target)) > self.cap:
            raise MemoryError("one-slot source exceeds available workspace")
        b = xp.zeros((len(target), cols))
        for t, pair in enumerate(pairs):
            f = free[:, None, None]
            l, r = (u[t], f) if hole else (f, u[t])
            coef = self.g[l, r, u[None, :, None], u[None, None, :]].reshape(len(free), a * a)
            scalar = self.fc[u[t], free] if hole else self.fc[free, u[t]]
            if not hole:
                # E_at E_uv - delta_tu E_av in the normal ordered two-body term.
                scalar = scalar - self.g[free[:, None], u[None, :], u[None, :], u[t]].sum(axis=1)
            x = (coef @ self.images).reshape(len(free), len(src), m)
            x += scalar[:, None, None] * self.c
            b += self._map(target, src, [pair])(x.transpose(1, 0, 2).reshape(len(src), cols))
            del x
        return target, b

    def _double(self, h, v):
        """Two spins recoupled to a total singlet with the active space."""
        a, ne, m = self.a, self.ne, self.m
        src = graph.Space(a, ne, (2,) * h + (0,) * v)
        dst = graph.Space(a, ne + h - v, (1, 1))
        mid = graph.Space(a, ne + (1 if h == 2 else -1), (2 if h else 0, 1))
        second = [(u, a + 1) if h == 2 else (a + 1, u) for u in range(a)]
        tmp = self._map(mid, src, second)(self.c).reshape(a, len(mid), m)
        first = [(u, a) if h else (a, u) for u in range(a)]
        x = self._map(dst, mid, first)(tmp.transpose(1, 0, 2).reshape(len(mid), -1))
        x = x.reshape(a, len(dst), a, m).transpose(1, 0, 2, 3).reshape(len(dst), -1)
        if h == v:
            # Direct terms E_vi and E_vi E_uw. Exchange E_ui E_vw is already
            # normal ordered because the closed and virtual slots are distinct.
            y = self._map(dst, src, [(a + 1, a)])
            z = self.images.reshape(a * a, len(src), m).transpose(1, 0, 2).reshape(len(src), -1)
            x = self.xp.concatenate((y(self.c), y(z), x), axis=1)
        return dst, x

    def _tiles(self, h, v, terms):
        xp, u, g = self.xp, self.act, self.g
        free = self.occ if h else self.vir
        rest = [self.occ] * max(0, h - 1) + [self.vir] * (v if h else v - 1)
        size = int(np.prod([len(x) for x in rest]))
        # Bound retained-label tiles independently of the number of states.
        step = max(1, min(size, self.cap // (8 * len(free) * terms * (12 + 3 * self.m**2))))
        l = free[None, :, None]
        t = u[None, None, :]
        for start in range(0, size, step):
            r = xp.arange(start, min(size, start + step))
            j = rest[0][r // len(rest[1]) if len(rest) == 2 else r]
            delta = self.eps[j] * (-1 if h == 2 else 1)
            j = j[:, None, None]
            if h + v == 3:
                b = rest[1][r % len(rest[1])]
                delta += self.eps[b]
                b = b[:, None, None]
                if h == 1:
                    d, e = g[j, l, b, t], g[j, t, b, l]
                else:
                    d, e = g[b, l, t, j], g[b, j, t, l]
                # Singlet and vector channels. E acting on a singlet already
                # includes both spin components of the one-open-slot image.
                yield (d + e) * 0.5, delta
                yield (d - e) * (sqrt(3.0) * 0.5), delta
                continue
            i = u.repeat(self.a)[None, None, :]
            z = xp.tile(u, self.a)[None, None, :]
            if h == 0:
                coef = g[l, i, j, z] / sqrt(2.0)
            elif v == 0:
                coef = g[i, l, z, j] / sqrt(2.0)
            else:
                coef = xp.concatenate((self.fc[j, l], g[j, l, i, z], g[j, z, i, l]), axis=2)
            yield coef, delta

    def _explicit(self, h, v, x, op, k):
        """Same augmented QR, with all retained labels and both spin channels."""
        xp, m = self.xp, self.m
        d = len(x)
        nf = self.p if h else len(self.vir)
        nr = self.p ** max(h - 1, 0) * len(self.vir) ** (v if h else v - 1)
        if h + v == 3:
            nr *= 2
        width = nf * m
        if 8 * d * nr * width * (3 * k + 2) > self.cap:
            raise MemoryError("ill-conditioned moments require a larger CSF QR workspace")
        b = xp.empty((nr, d, width))
        shifts = xp.empty(nr)
        offset = 0
        data = x.reshape(d, -1, m).transpose(1, 0, 2).reshape(-1, d * m)
        for coef, delta in self._tiles(h, v, x.shape[1] // m):
            r = len(delta)
            part = slice(offset, offset + r)
            b[part] = (coef @ data).reshape(r, nf, d, m).transpose(0, 2, 1, 3).reshape(r, d, width)
            shifts[part] = delta
            offset += r
        if offset != nr:
            raise RuntimeError("incomplete CSF external space")

        def action(y):
            t = y.reshape(nr, d, -1).transpose(1, 0, 2).reshape(d, -1)
            z = op(t).reshape(d, nr, -1).transpose(1, 0, 2)
            return (z + shifts[:, None, None] * y.reshape(nr, d, -1)).reshape(y.shape)

        return b.reshape(nr * d, width), action

    def sector(self, h, v, k, eta, s, wave=None):
        xp, m = self.xp, self.m
        free = self.occ if h else self.vir
        offset = self.eps[free] * (-1 if h else 1)
        direct = h + v == 1

        def source():
            return self._double(h, v) if h + v == 2 else self._single(h > v, direct)

        dst, x = source()
        terms = x.shape[1] // m
        op = Hamiltonian(dst, xp, self.cap // 2).bind(self.ha, self.ga)
        if 8 * (2 * x.size + 2 * k * (x.shape[1] ** 2 + (len(free) * m) ** 2)) > self.cap:
            raise MemoryError("active CSF columns and moments exceed workspace")
        # Retain small sources for a possible QR retry. Large ones can
        # be reconstructed exactly instead of keeping a third CSF panel.
        holder = [x]
        if x.nbytes > self.cap // 16:
            x = None
        powers = [] if wave is not None else None
        active = _moments(holder, op, k, self.origin, xp, powers)
        if direct:
            values = active
        else:
            values = xp.zeros((2 * k, len(free) * m, len(free) * m))
            for coef, delta in self._tiles(h, v, terms):
                _contract(values, active, coef, delta, m, xp)
            del active
        moments = _shift(values, self.origin - self.e, xp)
        profile = dict(rows=len(dst), terms=terms, depth=k, panels=op.calls, packed=op.packed)
        try:
            corr, stats, cond = response.pencil(
                moments, self.e, offset, k, eta, s, xp=xp, max_mib=self.max_mib
            )
            profile.update(rcond=cond, projection="moments")
            if wave is not None:
                from .wave import lift

                lifted = response.pencil_amplitudes(
                    moments, self.e, offset, k, eta, s, xp=xp, max_mib=self.max_mib
                )
                if float(xp.linalg.norm(lifted["correction"] - corr)) > 1.0e-10:
                    raise ValueError("inconsistent physical amplitude solve")
                amp = lift(self, dst, powers, lifted["coefficients"], v)
        except np.linalg.LinAlgError:
            if x is None:
                _, x = source()
            b, action = (x, op) if direct else self._explicit(h, v, x, op, k)
            result = response.project(b, action, self.e, offset, k, eta, s, xp=xp, max_mib=self.max_mib)
            corr, stats = result["correction"], result["diagnostics"]
            profile.update(projection="augmented_qr")
            if wave is not None:
                amp = result["amplitudes"]
        if wave is not None:
            from .wave import project

            wave[v] = project(amp, dst, v, xp, self.max_mib)
        return _host(xp, corr), _host(xp, stats), profile


def solve(
    h,
    eri,
    nclosed,
    nact,
    nelec,
    enuc,
    ci,
    *,
    frozen=0,
    device="cpu",
    max_mib=2048,
    order="balanced",
    eta=1.0e-6,
    s=100.0,
    profile=False,
    wave=None,
):
    """Second order only. nelec is the total active electron count."""
    started = perf_counter()
    if device not in ("cpu", "cuda") or not all(0 < x < np.inf for x in (max_mib, eta, s)):
        raise ValueError("invalid backend or numerical settings")
    if device == "cuda":
        import cupy as xp

        if xp.cuda.runtime.getDeviceCount() != 1:
            raise ValueError("expose one CUDA device")
    else:
        xp = np
    problem = Problem(h, eri, nclosed, nact, nelec, enuc, ci, frozen, xp, max_mib)
    if wave is not None and (problem.p or problem.m < 2 or not len(problem.vir)):
        raise ValueError("wave export requires at least two roots, virtuals and all closed shells frozen")
    blocks = {} if wave is not None else None
    _sync(xp)
    prep = perf_counter() - started
    sectors, diagnostics, timings = {}, {}, {}
    u = problem.u
    for nh, nv in ((0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)):
        if (nh and not problem.p) or (nv and not len(problem.vir)) or not 0 <= nelec + nh - nv <= 2 * nact:
            continue
        label = f"{nh}h{nv}p"
        tick = perf_counter()
        if profile:
            print("CSF_BEGIN", label, flush=True)
        if nh == nv == 2:
            info = dict(projection="scalar")
            c, d = integrals.pair(
                problem.g, _host(xp, problem.eps), problem.p, nact, problem.m, s, xp, max_mib, profile=info
            )
        else:
            c, d, info = problem.sector(nh, nv, response.orders(order, nh, nv), eta, s, blocks)
        sectors[label] = u @ c @ u.T
        diagnostics[label] = d
        timings[label] = dict(**info, seconds=perf_counter() - tick)
        if profile:
            print("CSF_SECTOR", label, timings[label], flush=True)
    h0 = (u * _host(xp, problem.e)) @ u.T + np.eye(problem.m) * problem.ecore
    heff = h0 + sum(sectors.values(), np.zeros_like(h0))
    energies, vectors = np.linalg.eigh(heff)
    if not np.isfinite(energies).all() or not all(np.isfinite(d).all() for d in diagnostics.values()):
        raise ValueError("invalid second-order correction")
    if wave is not None:
        from .wave import normalize

        wave.update(normalize(problem, blocks, vectors))
    return dict(
        energies=energies,
        h0=h0,
        heff=heff,
        vectors=vectors,
        sectors=sectors,
        diagnostics=diagnostics,
        residual=problem.residual,
        seconds=perf_counter() - started,
        prepare_s=prep,
        profile=timings,
        order=order,
        s=s,
        eta=eta,
        device=device,
        frozen=frozen,
        rows=len(problem.ref),
        integrals=problem.integral_profile,
    )
