"""Verify the reference branch, repeat a cached solve and undo the contraction at both crossings."""
from pathlib import Path
import numpy as np
from dz_points import Scan, options, c, read, dump, config, resume, MODELS, ref, state_check, Cubic
from seam import geometry
from expansion import reconstruct as ref_cas43


def cold(s, q):
    # Diagnose selecting consecutive frontier orbitals independently at each geometry.
    a = s.a
    folder = a.work / ('coarse' + a.model) / str(q)
    folder.mkdir(exist_ok=True, parents=True)
    setup = ref.job(0, MODELS[a.model])
    setup['bagel'][0].update(
        geometry=[dict(atom=k, xyz=x.tolist()) for k, x in zip('CCHHHH', geometry(q))], basis='cc-pvdz'
    )
    config(folder, 'reference.json', setup)
    config(folder, 'smith.json', c.smith())
    d = c.convergence(resume(folder, 'reference', a.build / 'BAGEL', 'reference.json'), 3)
    x, d['xms'] = c.xms(resume(folder, 'xms', a.probe, 'ref', 'smith.json'), 3)
    resume(folder, 'overlap', a.build / 'overlap', s.anchor, 'ref')
    b = np.fromfile(folder / 'cross.bin').reshape(48, 48, order='F')
    data, e, checks = s.extract(folder)
    return dict(
        theta_deg=q,
        diagnostics=d,
        energies_Eh=dict(xms=x, casscf=e),
        tests=checks,
        overlaps=ref.overlap(b, s.seed['ci'], data),
    )


def initial(s):
    data = s.seed
    values, d = s.dyall(data)
    repeat, d2 = s.dyall(data)
    ctrl = c.accelerated.solve(**data, order='balanced', eta=1.0e-6, device='cpu', s=100.0)
    return dict(
        casscf=s.cas,
        xms=s.initial_e,
        **values,
        diagnostics=s.initial,
        tests=s.checks,
        first=d,
        cached=d2,
        plan_GiB=s.plan.workspace / 2**30,
        xms_s=float(c.field(c.read_log(s.root, 'xms'), 'XMS_TIME')[0]),
        pt2_check=state_check(values['second'], ctrl['energies']),
        cubic_check=state_check(values['cubic'], repeat['cubic']),
    )


def at_root(s, key, q):
    xyz = np.loadtxt(s.a.data / f'{key}{s.model}.xyz', skiprows=2, usecols=(1, 2, 3))
    folder = s.dir / f'{q:.12f}_+0.000000000000'
    r = read(folder / 'both.json')
    c.require(
        r['theta_deg'] == q
        and r['twist_deg'] == 0
        and r['gaps_Eh'][key] < 1.0e-9
        and np.linalg.norm(geometry(q) - xyz) < 1.0e-12,
        'wrong crossing',
    )
    return r, folder


def variants(s, methods):
    """Change just one XMS setting on the original converged orbitals."""
    rows = []
    for key, record in methods.items():
        q = record['theta_deg']
        _, folder = at_root(s, key, q)
        for tag, shift, sssr in [('shift0', 0.0, True), ('shift1', 0.1, True), ('msmr', 0.2, False)]:
            job = c.smith()
            job['smith'].update(shift=shift, sssr=sssr)
            config(folder, tag + '.json', job)
            e, d = c.xms(resume(folder, tag, s.a.probe, 'ref', tag + '.json'), 3, sssr=sssr)
            rows.append(dict(root=key, theta_deg=q, shift_Eh=shift, sssr=sssr, energies_Eh=e, **d))
    return rows


def common_references(a):
    """Compare the singlet subspaces of the two SA3 models at identical geometries."""
    rows = []
    for q in range(81, 90):
        tag = f'{q:.12f}_+0.000000000000'
        left, right = [a.work / (m + '-path') / tag for m in ['22', '43']]
        folder = a.work / 'pairs' / tag
        folder.mkdir(parents=True, exist_ok=True)
        resume(folder, 'overlap', a.build / 'overlap', left / 'ref', right / 'ref')
        u = np.fromfile(folder / 'cross.bin').reshape(48, 48, order='F')
        norm = np.linalg.norm(u.T @ u - np.eye(48))
        c.require(norm < 1.0e-12 * np.sqrt(48), 'different AO spaces')
        x = c.reconstruct(left, ref.job(0, MODELS['22'])['bagel'][2])[0]
        y = ref_cas43(right, ref.job(0, MODELS['43'])['bagel'][2], expected_mos=48)[0]

        def occupations(data):
            p = data['nclosed']
            active = c.fci.cistring.gen_occslst(range(p, p + data['nact']), data['nelec'][0])
            return np.array([list(range(p)) + list(ids) for ids in active])

        i, j = occupations(x), occupations(y)
        w = np.linalg.det(u[i[:, None, :, None], j[None, :, None, :]])
        ov = x['ci'].T @ np.kron(w, w) @ y['ci']
        singular = np.linalg.svd(ov, compute_uv=False)
        c.require(max(singular) < 1.0 + 1.0e-9, 'invalid cross-model overlap')
        rows.append(
            dict(
                theta_deg=q,
                orthogonality=norm,
                reference_overlap=ov,
                all_weights=singular**2,
                low_pair_weights=np.linalg.svd(ov[:2, :2], compute_uv=False) ** 2,
            )
        )
    return rows


def compare(s, key, q):
    r, folder = at_root(s, key, q)
    data, _, _ = s.extract(folder)
    full = Cubic(data, plan=s.plan, max_mib=s.a.max_mib, order=0)
    expected = np.asarray(r['energies_Eh']['cubic'])
    check = state_check(s.dyall(data)[0]['cubic'], expected)
    return dict(
        theta_deg=r['theta_deg'],
        full_cubic_Eh=full.energies,
        full_second_Eh=np.linalg.eigvalsh(full.second),
        cached_check=check,
        cubic_gap_change_mEh=float(1000 * (np.diff(full.energies)[0] - np.diff(expected)[0])),
    )


if __name__ == '__main__':
    p = options()
    p.add_argument('--data', type=lambda s: Path(s).resolve(), required=True)
    a = p.parse_args()
    s = Scan(a)
    methods = read(a.data / f'line{s.model}.json')['methods']
    dump(a.data / f'variants{s.model}.json', variants(s, methods))
    result = dict(anchor=initial(s))
    if s.model == '43':
        result['cold'] = [cold(s, q) for q in [95, 90, 85]]
        dump(a.data / 'pairs.json', common_references(a))
    for k in ['xms', 'cubic']:
        result[k] = compare(s, k, methods[k]['theta_deg'])
        print(k, result[k], flush=True)
    dump(a.data / f'controls{s.model}.json', result)
