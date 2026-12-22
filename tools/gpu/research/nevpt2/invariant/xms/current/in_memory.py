"""One fresh SA2 process using either SMITH or the in-memory Dyall callback."""
from time import perf_counter
start = perf_counter()
import ctypes as ct
import json
from pathlib import Path
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import accelerated

imports = perf_counter()
P = ct.POINTER(ct.c_double)
Consumer = ct.CFUNCTYPE(ct.c_int, *([ct.c_int]*7 + [ct.c_double]*3 + [P]*4))
device = 'cpu'
report = {}


@Consumer
def consume(n, p, a, na, nb, ndet, nq, enuc, e0, e1, h_ptr, g_ptr, root0, root1):
    try:
        begin = perf_counter()
        # The spatial tensors are column-major. The spin strings are colex,
        # beta changing fastest both in BAGEL and the research implementation.
        array = np.ctypeslib.as_array
        h = array(h_ptr, shape=(n*n,)).reshape((n, n), order='F')
        shape = (nq, n, n) if nq else (n,)*4
        eri = array(g_ptr, shape=(int(np.prod(shape)),)).reshape(shape, order='F')
        t = perf_counter()
        ci = np.column_stack([array(ptr, shape=(ndet,)) for ptr in (root0, root1)])
        size = int(round(np.sqrt(ndet)))
        transpose = ci.reshape(size, size, -1).swapaxes(0, 1).reshape(ndet, -1)
        skew = float(np.linalg.norm(ci-transpose))
        if method in ('dyall', 'df') and na == nb and skew < 1.e-10:
            # Restore exact singlet exchange parity lost to solver roundoff.
            # The parity check in accelerated.solve then avoids duplicate work.
            ci = (ci+transpose)*.5
        data = dict(h=h, eri=eri, nclosed=p, nact=a, nelec=(na, nb), enuc=enuc, ci=ci)
        ready = perf_counter()
        result = accelerated.solve(**data, max_dim=5000, order='balanced', eta=1.e-6, device=device)
        err = float(max(abs(np.linalg.eigvalsh(result['h0'])-[e0, e1])))
        if err > 1.e-9 or result['residual'] >= 1.e-7:
            raise ValueError(f'CAS energy or state mismatch {err}, {result["residual"]}')
        report.update(energies_Eh=result['energies'].tolist(), cas_error_Eh=err,
                      nmo=n, naux=nq, two_electron_bytes=eri.nbytes,
                      input_skew=skew, spin_pair=bool(result['spin_pair']),
                      residual_Eh=float(result['residual']), damped_fraction=float(result['damped_fraction']),
                      amplitudes=float(result['amplitude_norm']), view_s=t-begin, ci_columns_s=ready-t,
                      solve_s=result['seconds'], preparation_s=result['prepare_s'],
                      fallback={k: v['fallback'] for k, v in result['profile'].items() if 'fallback' in v})
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    library, job, method = sys.argv[1:]
    if method not in ('xms', 'dyall', 'raw', 'df'):
        raise ValueError(method)
    bridge = ct.CDLL(library, mode=ct.RTLD_GLOBAL)
    bridge.run_sa2.argtypes = [ct.c_char_p, Consumer, ct.c_int]
    bridge.run_sa2.restype = ct.c_int
    loaded = perf_counter()
    status = bridge.run_sa2(job.encode(), Consumer() if method == 'xms' else consume, int(method=='df'))
    if status:
        raise RuntimeError('in-memory reference calculation failed')
    report.update(imports_s=imports-start, load_s=loaded-imports)
    print('PY_RESULT', json.dumps(report, allow_nan=False), flush=True)
