"""Alternate the two post-CASSCF calculations on one CPU core and one archive."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import platform
import re
import sys
import traceback
from time import perf_counter

BASE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(BASE), str(BASE / 'torsion')]
from compare_ci import MODELS, c, np, read_xyz, ref
from seam import geometry
from verify import require, state_check

P = ct.POINTER(ct.c_double)
Consumer = ct.CFUNCTYPE(ct.c_int, *([ct.c_int] * 8 + [ct.c_double, P, P, P, ct.POINTER(P)]))


def worker(lib, samples, compact):
    """Do not include logging or data validation across samples in the timers."""
    rows = []
    meta = {}

    @Consumer
    def consume(n, p, a, na, nb, d, q, m, nuc, energies, one, factors, columns):
        try:
            vec = np.ctypeslib.as_array
            h = vec(one, shape=(n*n,)).reshape((n, n), order='F')
            g = vec(factors, shape=(q*n*n,)).reshape((q, n, n), order='F')
            ci = np.column_stack([vec(columns[r], shape=(d,)) for r in range(m)])
            # Restore singlet parity only for roundoff-sized skew, as in in_memory.py.
            size = int(round(d**0.5))
            trans = ci.reshape(size, size, m).swapaxes(0, 1).reshape(d, m)
            err = float(np.linalg.norm(ci - trans))
            require(na == nb and err < 1.e-10, 'expected singlets')
            result = c.accelerated.solve(h, g, p, a, (na, nb), nuc, (ci+trans)*0.5,
                                         max_dim=5000, device='cpu', order='balanced',
                                         s=100., eta=1.e-6, compact=compact)
            rows.append(dict(energies_Eh=result['energies'], reference_Eh=np.linalg.eigvalsh(result['h0']),
                             residual=result['residual'], solve_s=result['seconds'],
                             preparation_s=result['prepare_s'], profile=result['profile']))
            if not meta:
                meta.update(n=n, closed=p, active=a, virtual=n-p-a, electrons=na+nb,
                            determinants=d, aux=q, roots=m, singlet_skew=err,
                            archived_Eh=vec(energies, shape=(m,)).copy())
            return 0
        except Exception:
            traceback.print_exc()
            return 1

    replay = ct.CDLL(str(lib), mode=ct.RTLD_GLOBAL).replay
    replay.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_int, Consumer]
    replay.restype = ct.c_int
    require(not replay(b'ref', b'smith.json', samples, consume), 'failed replay')
    print('OBSERVATIONS', json.dumps([meta, rows], default=lambda x: x.tolist(), allow_nan=False))


def trial(lib, folder, samples, compact):
    job = json.loads((folder / 'reference.json').read_text())
    require(json.loads((folder / 'smith.json').read_text()) == c.smith(), 'unexpected XMS settings')
    roots = job['bagel'][2]['nstate']
    projected = job['bagel'][1]['title'] == 'load_ref'
    check = c.casscf_convergence if projected else c.convergence
    convergence = check(c.read_log(folder, 'reference'), roots)
    label = 'compact' if compact else 'original'
    text = c.execute(folder, label, sys.executable, '-B', Path(__file__).resolve(),
                     str(lib), str(folder), '--samples', str(samples), '--worker',
                     *([] if compact else ['--original']))
    meta, dyall = json.loads(re.search(r'^OBSERVATIONS (.*)$', text, re.M)[1])
    meta.update(convergence=convergence, basis=job['bagel'][0]['basis'])
    require(meta['roots'] == roots and len(dyall) == samples+1, 'missing samples')
    pieces = re.findall(r'^BEGIN_REPLAY (\d+) (\w+)\n(.*?)^END_REPLAY (\S+) (\S+)$', text, re.M | re.S)
    codegen = 'AUTO_CODEGEN_V2 active: CASPT2_sourceq'
    require(codegen in text and len(pieces) == 2*(samples+1), 'incomplete solver log')
    rows = [dict() for _ in dyall]
    for i, (index, solver, body, wall, transform) in enumerate(pieces):
        r = int(index)
        require(r == i//2 and solver == ('xms', 'dyall')[(r+i)%2], 'bad execution order')
        if solver == 'xms':
            e, stats = c.xms(body, roots, process_log=text)
            record = dict(energies_Eh=e.tolist(), **stats)
        else:
            record = dyall[r]
            record['transform_s'] = float(transform)
            require(0 < record['solve_s'] < float(wall)-float(transform), 'timer mismatch')
            state_check(np.array(record['reference_Eh']), meta['archived_Eh'])
        record['post_s'] = float(wall)
        rows[r][solver] = record
    return dict(meta=meta, rows=rows)


def jobs():
    for b in ('sto-3g', '6-31g', 'cc-pvdz', 'aug-cc-pvdz', 'cc-pvtz'):
        job = ref.job(0, MODELS['43'])
        mol = job['bagel'][0]
        mol.update(basis=b, geometry=read_xyz(BASE / 'torsion/ci/fci.xyz'))
        yield b, job
    for a in (2, 4, 6, 8):
        job = ref.job(0, MODELS['43'])
        p = 8 - a//2
        job['bagel'][0].update(basis='cc-pvdz', geometry=read_xyz(BASE / 'torsion/ci/fci.xyz'))
        job['bagel'][2].update(nclosed=p, nact=a, active=list(range(p+1,p+a+1)),
                               maxiter=500 if a == 8 else 200)
        yield f'cas{a}', job
    line = json.loads((BASE / 'torsion/ccpvdz/line43.json').read_text())
    for label, entry in line['methods'].items():
        job = ref.job(0, MODELS['43'])
        xyz = geometry(entry['theta_deg'])
        job['bagel'][0].update(basis='cc-pvdz', geometry=[
            dict(atom=k, xyz=x.tolist()) for k, x in zip('CCHHHH', xyz)])
        job['bagel'][1] = dict(title='load_ref', file='../cc-pvdz/ref', continue_geom=False)
        del job['bagel'][2]['active']
        yield 'ci-' + label, job


def suite(args):
    args.folder.mkdir()
    settings = dict(python=platform.python_version(), numpy=np.__version__, pyscf=c.pyscf.__version__,
                    cores=sorted(os.sched_getaffinity(0)), samples=args.samples,
                    cpu=next(s.split(':')[-1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
                             if s.startswith('model name')),
                    threads={k: os.environ[k] for k in ('MKL_NUM_THREADS', 'OMP_NUM_THREADS',
                                                        'OPENBLAS_NUM_THREADS', 'BAGEL_NUM_THREADS')})
    require(len(settings['cores']) == 1, 'pin the benchmark to a single core')
    c.save(args.folder / 'settings.json', settings)
    for i, (name, job) in enumerate(jobs()):
        folder = args.folder / name
        folder.mkdir()
        c.save(folder / 'reference.json', job)
        c.save(folder / 'smith.json', c.smith())
        t = perf_counter()
        c.execute(folder, 'reference', args.build / 'BAGEL', 'reference.json')
        setup_s = perf_counter() - t
        results = dict(reference_process_s=setup_s)
        for compact in (bool(i%2), not bool(i%2)):
            row = trial(args.lib, folder, args.samples, compact)
            require(results.setdefault('meta', row['meta']) == row['meta'], 'changed reference')
            results['compact' if compact else 'original'] = row['rows']
        c.save(folder / 'times.json', results)
        print(name, {k: np.median([r[k]['post_s'] for r in results['compact'][1:]])
                     for k in ['dyall','xms']}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lib', type=lambda s: Path(s).resolve())
    parser.add_argument('folder', type=lambda s: Path(s).resolve())
    parser.add_argument('--samples', type=int, default=5)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--original', action='store_true')
    parser.add_argument('--build', type=lambda s: Path(s).resolve())
    args = parser.parse_args()
    if args.worker:
        worker(args.lib, args.samples, not args.original)
    else:
        require(args.build and not args.original, 'provide --build to run both variants')
        suite(args)
