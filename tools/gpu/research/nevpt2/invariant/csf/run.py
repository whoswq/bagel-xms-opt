"""Read audited CSF roots, transform AO factors and time spin-scalar PT2."""
import argparse
import ctypes as ct
import json
from pathlib import Path
from time import perf_counter
import traceback

import numpy as np

from .solver import solve, _sync


def read_roots(path):
    with Path(path).open("rb") as f:
        if f.read(8) != b"BGROOT1\n":
            raise ValueError("not a native CSF reference")
        n, b, p, a, ne, d, m = map(int, np.fromfile(f, dtype=np.int64, count=7))
        if not 0 < b <= n or min(p, d, m) < 0 or not 0 < m <= d or not p + a <= b or not 0 < ne < 2 * a:
            raise ValueError("invalid CSF dimensions")
        if Path(path).stat().st_size != 64 + 8 * (m + n * b + d * m):
            raise ValueError("incomplete CSF reference")
        energies = np.fromfile(f, count=m)
        c = np.fromfile(f, count=n * b).reshape(n, b, order="F")
        roots = np.fromfile(f, count=d * m).reshape(d, m, order="F")
        if not np.isfinite(energies).all() or not np.isfinite(c).all():
            raise ValueError("invalid CSF reference")
    return p, a, ne, c, roots, energies


def transform(ao, metric, coeff, xp, max_mib):
    """Whiten contiguous AO pairs and apply C on both sides in Q panels."""
    q, n, _ = ao.shape
    m = coeff.shape[1]
    cap = int(max_mib * 2**20)
    r, c = xp.asarray(metric), xp.asarray(coeff)
    if 8 * (q * q + 4 * q * n * n) <= cap:
        raw = xp.asarray(ao.reshape(q, -1, order="F"))
        white = (r @ raw).reshape(q, n, n).swapaxes(1, 2)
        return xp.ascontiguousarray(c.T @ white @ c)
    # The auxiliary metric mixes all Q. Store the whitened panels in a
    # contiguous host array before tiling the two orbital transformations.
    width = min(n * n, (cap // 8 - q * q) // (4 * q))
    if width < 1 or 32 * n * n > cap:
        raise MemoryError("insufficient space for AO transformation")
    raw = ao.reshape(q, -1, order="F")
    white = np.empty(raw.shape)
    for j in range(0, n * n, width):
        t = r @ xp.asarray(raw[:, j : j + width])
        white[:, j : j + width] = t if xp is np else xp.asnumpy(t)
    white = white.reshape(q, n, n)
    result = white if n == m else np.empty((q, m, m))
    width = max(1, cap // (32 * n * n))
    for j in range(0, q, width):
        block = slice(j, min(j + width, q))
        z = c.T @ xp.asarray(white[block]).swapaxes(1, 2) @ c
        result[block] = z if xp is np else xp.asnumpy(z)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--frozen", type=int, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--max-mib", type=int, default=16384)
    parser.add_argument(
        "--wave", action="store_true", help="save normalized S0 and S1 for all-frozen closed shells"
    )
    args = parser.parse_args()
    p, a, ne, c, roots, e = read_roots(args.reference / "roots.bin")
    P = ct.POINTER(ct.c_double)
    callback = ct.CFUNCTYPE(ct.c_int, ct.c_int, ct.c_int, ct.c_double, P, P, P)
    output = {}

    @callback
    def evaluate(n, q, nuc, one, three, two):
        try:
            if n != len(c):
                raise ValueError("archive / AO dimension mismatch")

            def array(ptr, shape):
                return np.ctypeslib.as_array(ptr, shape=(int(np.prod(shape)),)).reshape(shape, order="F")

            h, df, metric = array(one, (n, n)), array(three, (q, n, n)), array(two, (q, q))
            if args.device == "cuda":
                import cupy as xp
            else:
                xp = np
            t = perf_counter()
            cap = args.max_mib
            if xp is not np:
                cap = min(cap, int(0.7 * xp.cuda.runtime.memGetInfo()[0] / 2**20))
            mo = transform(df, metric, c, xp, cap)
            if xp is not np:
                xp.get_default_memory_pool().free_all_blocks()
            # Near-linear AO dependencies amplify roundoff in the congruence.
            # Only symmetrize the product after checking the input operator.
            if not np.allclose(h, h.T, rtol=0.0, atol=1.0e-12):
                raise ValueError("non-Hermitian AO core Hamiltonian")
            core = c.T @ h @ c
            skew = float(np.max(np.abs(core - core.T)))
            bound = 4 * len(h) * np.finfo(float).eps * np.linalg.norm(h) * np.linalg.norm(c) ** 2
            if not np.isfinite(skew) or skew > min(1.0e-7, bound):
                raise ValueError(f"unstable core transformation: {skew}")
            core = (core + core.T) * 0.5
            _sync(xp)
            elapsed = perf_counter() - t
            print("CSF_TRANSFORM", elapsed, flush=True)
            wave = {} if args.wave else None
            result = solve(
                core,
                mo,
                p,
                a,
                ne,
                nuc,
                roots,
                frozen=args.frozen,
                device=args.device,
                max_mib=cap,
                profile=True,
                wave=wave,
            )
            _sync(xp)
            wall = perf_counter() - t
            diff = np.linalg.eigvalsh(result["h0"]) - e
            output.update(
                result=result,
                archived=e,
                reference_difference=diff,
                transform_s=elapsed,
                post_s=wall,
                core_skew=skew,
                backend=args.device,
                max_mib=cap,
            )
            print("CSF_COMPARE_REFERENCE", diff, flush=True)
            print("CSF_ENERGY", result["energies"], "seconds", wall, flush=True)
            if not np.isfinite(diff).all() or max(abs(diff)) >= 1.0e-6:
                raise ValueError("unexpected reference difference")
            if wave is not None:
                mo = c[:, args.frozen :] @ wave.pop("rotation")
                with Path("wave.npz").open("xb") as out:
                    np.savez(out, **wave, mo=mo, a=a, ne=ne)
            return 0
        except BaseException:
            traceback.print_exc()
            return 1

    func = ct.CDLL(str(args.library.resolve()), mode=ct.RTLD_GLOBAL).native_ao
    func.argtypes = [ct.c_char_p, callback]
    func.restype = ct.c_int
    code = func(bytes(args.reference / "input.json"), evaluate)
    with Path("post.json").open("x") as f:
        json.dump(output, f, allow_nan=False, indent=2, default=lambda x: x.tolist())
    return code


if __name__ == "__main__":
    raise SystemExit(main())
