"""Reoptimize LiH or H4, XMS gradients and NAC at each geometry/displacement."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare import (
    build_info,
    execute,
    input_job,
    parse_smith,
    plan,
    reference_check,
    integrals,
    require,
    save,
    smith,
    np,
)
from experiment import B2A, energies, field
import derivatives as xms

STEPS = (0.001, 0.0005)


def derivative_job(species, r, step=None):
    job = xms.job(step)
    job['bagel'][0] = input_job(species, r)['bagel'][0]
    return job


def vectors(log, count, species):
    if species == 'LiH':
        return xms.vectors(log, count)
    blocks = log.split('* Nuclear energy gradient')[1:]
    require(len(blocks) == count and species == 'H4', 'wrong derivative vector count')
    rows = [re.findall(r'^\s+[xyz]\s+([-+.0-9eE]+)\s*$', block, re.M)[:12] for block in blocks]
    vec = np.array(rows, dtype=float).reshape(count, 4, 3)
    require(np.isfinite(vec).all(), 'non-finite derivative')
    return vec


def analytical(build, folder, species, r):
    save(folder / 'analytic.json', derivative_job(species, r))
    log, _ = execute(folder, 'analytic', build / 'BAGEL', 'analytic.json')
    require(
        'The gradients will be computed analytically.' in log
        and 'Second-order optimization converged.' in log
        and 'NACME convention: <target|d/dR target2> (nacmtype full)' in log
        and 'XMS-CASPT2 rotation matrix' in log
        and 'SS-SR internal contraction' in log,
        'wrong derivative mode',
    )
    stop = re.findall(
        r'^Z_STOP threshold=(\S+) orbital_rms=(\S+) scaled_ci_rms=(\S+) iterations=(\d+)', log, re.M
    )
    require(
        len(stop) == 4 and all(max(float(o), float(c)) < float(t) <= 1.0e-10 for t, o, c, i in stop),
        'unconverged Z equations',
    )
    z = [dict(iterations=int(i), orbital_rms=float(o), scaled_ci_rms=float(c)) for t, o, c, i in stop]
    v = vectors(log, 4, species)
    require(
        max(np.max(abs(v[:2].sum(axis=1))), np.max(abs(v[2] + v[3]))) < 1.0e-7,
        'gradient translation or NAC antisymmetry',
    )
    return dict(
        energies_Eh=energies(log).tolist(),
        gradients=v[:2].tolist(),
        d01=v[2].tolist(),
        d10=v[3].tolist(),
        z=z,
    )


def numerical(build, folder, species, r, step):
    folder.mkdir()
    save(folder / 'numerical.json', derivative_job(species, r, step))
    log, _ = execute(folder, 'numerical', build / 'BAGEL', 'numerical.json')
    count = 6 if species == 'LiH' else 12
    require(
        'NACME calculated with finite difference' in log
        and log.count('Finite difference evaluation') == count,
        'numerical NAC',
    )
    detail = (folder / 'finite.log').read_text()
    require(
        detail.count('Second-order optimization converged.') == 2 * count
        and 'Convergence not reached' not in detail,
        'displaced reference',
    )
    return vectors(log, 1, species)[0].tolist()


def cross(folder, build, center, species):
    if species == 'LiH':
        return xms.cross(folder, build, center)
    matrices = []
    for name, a, b in [('overlap', center, folder), ('transpose', folder, center)]:
        log, _ = execute(folder, name, build / 'overlap', a / 'ref', b / 'ref')
        require(list(map(int, field(log, 'MO_OVERLAP'))) == [20, 20], 'H4 MO count')
        matrices.append(
            np.fromfile(folder / 'cross.bin', dtype=np.float64).reshape((20, 20), order='F')
        )
    s, t = matrices
    sv = np.linalg.svd(s, compute_uv=False)
    err = float(np.linalg.norm(s - t.T))
    require(err < 1.0e-11 and sv.min() > 0.99 and sv.max() <= 1.0 + 1.0e-11, 'MO overlap')
    np.save(folder / 'mo_overlap.npy', s, allow_pickle=False)
    return dict(transpose_error=err, minimum_singular_value=float(sv.min()))


def displaced(build, center, folder, species, r, delta):
    folder.mkdir()
    job = input_job(species, r)
    job['bagel'][0]['geometry'][-1]['xyz'][2] += B2A * delta
    save(folder / 'reference.json', job)
    save(folder / 'smith.json', smith())
    log, _ = execute(folder, 'reference', build / 'BAGEL', 'reference.json')
    cas = job['bagel'][2]
    ref = reference_check(log, cas)
    exp, _ = execute(folder, 'export', build / 'xms_probe', 'ref', 'export')
    ref.update(integrals(folder, exp, cas))
    probe, _ = execute(folder, 'xms', build / 'xms_probe', 'ref', 'smith.json')
    result = parse_smith(probe)
    result.pop('seconds')
    return dict(
        delta_bohr=delta, reference=ref, xms=result, cross=cross(folder, build, center, species)
    )


def point(args):
    build, cases, out, key, species, r = args
    center = cases / key
    folder = out / key
    folder.mkdir()
    data = dict(
        key=key, length_A=r, analytical=analytical(build, folder, species, r), points={}, finite_nac=[]
    )
    for i, step in enumerate(STEPS):
        data['finite_nac'].append(
            dict(step_bohr=step, d01=numerical(build, folder / f'nac{i}', species, r, step))
        )
        for sign in (+1, -1):
            label = ('plus' if sign == 1 else 'minus') + str(int(step * 1.0e6))
            data['points'][label] = displaced(build, center, folder / label, species, r, sign * step)
    save(folder / 'record.json', data)
    print(key, 'complete', flush=True)


def run(build, cases, out, workers, species='LiH'):
    out.mkdir()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(
            pool.map(point, [(build, cases, out, key, sp, r) for key, sp, r in plan() if sp == species])
        )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', type=Path, required=True)
    p.add_argument('--cases', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--species', choices=('LiH', 'H4'), default='LiH')
    args = p.parse_args()
    build = args.build.resolve(strict=True)
    build_info(build)
    run(build, args.cases.resolve(strict=True), args.out.resolve(), args.workers, args.species)
