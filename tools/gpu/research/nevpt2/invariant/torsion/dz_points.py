"""Same-reference DF cc-pVDZ energies, projected from one converged active space."""
import argparse
import json
from pathlib import Path
import resource
from time import perf_counter
from compare_ci import c, ref, MODELS, expansion, np, read_xyz
from seam import geometry
from cubic import Cubic
from verify import state_check

HERE = Path(__file__).resolve().parent


def dump(path, obj):
    with path.open('x') as f:
        print(json.dumps(obj, indent=2, default=lambda x: x.tolist(), allow_nan=False), file=f)


def read(path):
    return json.loads(path.read_text())


def resume(folder, label, *cmd):
    if (folder / (label + '.log')).is_file():
        return c.read_log(folder, label)
    return c.execute(folder, label, *cmd)


def config(folder, name, value):
    p = folder / name
    if p.exists():
        c.require(read(p) == value, 'different checkpoint inputs')
    else:
        c.save(p, value)


class Scan:
    def __init__(self, a):
        self.a = a
        self.model = a.model
        self.root = a.work / self.model
        self.anchor = self.root / 'ref'
        self.dir = a.work / (self.model + '-path')
        self.dir.mkdir(parents=True, exist_ok=True)
        self.plan = None
        self.points = {}
        self.setup = ref.job(0, MODELS[self.model])
        self.setup['bagel'][0].update(basis='cc-pvdz', geometry=read_xyz(HERE / 'ci/fci.xyz'))
        self.root.mkdir(exist_ok=True)
        config(self.root, 'reference.json', self.setup)
        config(self.root, 'smith.json', c.smith())
        a0 = resume(self.root, 'reference', a.build / 'BAGEL', 'reference.json')
        self.initial = c.convergence(a0, 3)
        self.seed, self.cas, self.checks = self.extract(self.root)
        x = resume(self.root, 'xms', a.probe, 'ref', 'smith.json')
        self.initial_e = c.xms(x, 3)[0]
        self.integrated(self.root, self.setup, self.initial_e)
        if not (self.root / 'input.npz').exists():
            np.savez(self.root / 'input.npz', **self.seed)
        self.setup['bagel'][1] = dict(title='load_ref', file=f'../../{self.model}/ref', continue_geom=False)
        del self.setup['bagel'][2]['active']

    def integrated(self, folder, job, energies):
        config(folder, 'integrated.json', dict(bagel=job['bagel'][:3] + [c.smith()['smith']]))
        direct = resume(folder, 'integrated', self.a.build / 'BAGEL', 'integrated.json')
        c.casscf_convergence(direct, 3)
        check = c.xms(direct, 3)[0]
        state_check(energies, check)
        return check

    def extract(self, folder):
        resume(folder, 'export', self.a.probe, 'ref', 'export')
        cas = self.setup['bagel'][2]
        if self.model == '43':
            return expansion.reconstruct(folder, cas, expected_mos=48)
        return c.reconstruct(folder, cas)

    def dyall(self, data):
        options = dict(plan=self.plan) if self.plan else dict(sparse_library=self.a.library)
        model = Cubic(data, max_mib=self.a.max_mib, **options)
        self.plan = model.plan
        return dict(second=np.linalg.eigvalsh(model.second), cubic=model.energies), dict(
            timings=model.timings,
            external=len(model.x),
            residual=model.residual,
            peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        )

    def point(self, q, t=0.0):
        tag = f'{q:.12f}_{t:+.12f}'
        folder = self.dir / tag
        folder.mkdir(exist_ok=True)
        self.setup['bagel'][0]['geometry'] = [
            dict(atom=k, xyz=x.tolist()) for k, x in zip('CCHHHH', geometry(q, t))
        ]
        config(folder, 'reference.json', self.setup)
        config(folder, 'smith.json', c.smith())
        cached = folder / 'both.json'
        if cached.exists():
            r = read(cached)
        else:
            start = perf_counter()
            a = self.a
            out = resume(folder, 'reference', a.build / 'BAGEL', 'reference.json')
            d = c.casscf_convergence(out, 3)
            data, e, checks = self.extract(folder)
            resume(folder, 'overlap', a.build / 'overlap', self.anchor, 'ref')
            s = np.fromfile(folder / 'cross.bin').reshape(48, 48, order='F')
            link = ref.overlap(s, self.seed['ci'], data)
            mins = [float(min(link[k + '_singular_values'])) for k in ['active', 'cas']]
            c.require(min(mins) > 0.8, f'possible branch switch at {q}, {t}: {mins}')
            text = resume(folder, 'xms', a.probe, 'ref', 'smith.json')
            x, d['xms'] = c.xms(text, 3)
            d['xms_s'] = float(c.field(text, 'XMS_TIME')[0])
            values = dict(casscf=e, xms=x)
            r = dict(
                theta_deg=q,
                twist_deg=t,
                overlap=mins,
                diagnostics=d,
                energies_Eh=values,
                tests=checks,
                reference_export_overlap_xms_s=perf_counter() - start,
            )
            r['integrated_Eh'] = self.integrated(folder, self.setup, x)
            other, d['dyall'] = self.dyall(data)
            values.update(other)
            c.require(
                all(v[2] - v[1] > 0.025 and v[1] >= v[0] for v in values.values()), 'third root or ordering'
            )
            r['gaps_Eh'] = {k: float(v[1] - v[0]) for k, v in values.items()}
            dump(cached, r)
        c.require(abs(r['theta_deg'] - q) < 1.0e-11 and abs(r['twist_deg'] - t) < 1.0e-11, 'point mismatch')
        self.points[tag] = r
        print('POINT', tag, r['overlap'], r['gaps_Eh'], flush=True)
        return r


def options():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ['work', 'build', 'probe', 'library']:
        p.add_argument('--' + k, type=lambda x: Path(x).resolve(), required=True)
    p.add_argument('--max-mib', type=int, default=21504)
    p.add_argument('--model', choices=['43', '22'], default='43')
    return p


if __name__ == '__main__':
    p = options()
    p.add_argument('angles', type=float, nargs='+')
    args = p.parse_args()
    s = Scan(args)
    for q in args.angles:
        s.point(q)
