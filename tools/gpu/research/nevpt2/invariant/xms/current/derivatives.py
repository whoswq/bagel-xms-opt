"""LiH SA2 XMS-CASPT2 gradients, full NAC, and independent H-z displacements."""
import argparse
import json
import os
from pathlib import Path
import re
from statistics import median

from experiment import (B2A, ROOT, build_info, check_spectrum, energies, execute, field,
                        parse_smith, prepare, reference, require, save, smith)
import numpy as np

STEPS = (.001, .0005)


def job(step=None):
    molecule, hf, cas = reference('lih')['bagel'][:3]
    options = smith()['smith']
    method = dict(cas, title='caspt2', zthresh=1.e-10,
                  smith_opt=options['smith_opt'], smith=options)
    if step is None:
        grads = [dict(title='force', target=i, ciderivative=True, maxziter=400) for i in (0, 1)]
        grads += [dict(title='nacme', target=i, target2=1-i, nacmtype='full',
                       ciderivative=True, maxziter=400) for i in (0, 1)]
        call = dict(title='forces', grads=grads, export=True, method=[method])
    else:
        call = dict(title='nacme', target=0, target2=1, nacmtype='full', numerical=True,
                    dx=step, nproc=1, method=[method])
    return dict(bagel=[molecule, hf, call])


def vectors(log, count):
    blocks = log.split('* Nuclear energy gradient')[1:]
    require(len(blocks) == count, 'wrong number of derivative vectors')
    rows = [re.findall(r'^\s+[xyz]\s+([-+.0-9eE]+)\s*$', block, re.M)[:6] for block in blocks]
    vec = np.array(rows, dtype=float).reshape(count, 2, 3)
    require(np.isfinite(vec).all(), 'non-finite derivative')
    return vec


def cross(folder, build, center):
    """Return <MO(center)|MO(point)> and verify the transpose independently."""
    def compute(label, left, right):
        log, _ = execute(folder, label, build / 'overlap', left, right)
        shape = tuple(map(int, field(log, 'MO_OVERLAP')))
        return np.fromfile(folder / 'cross.bin', dtype=np.float64).reshape(shape, order='F')

    s = compute('overlap', center / 'ref', folder / 'ref')
    t = compute('transpose', folder / 'ref', center / 'ref')
    err = float(np.linalg.norm(s-t.T))
    sv = np.linalg.svd(s, compute_uv=False)
    require(s.shape == (19, 19) and err < 1.e-11 and sv.max() <= 1.+1.e-11 and sv.min() > .99,
            'bad cross-geometry overlaps')
    np.save(folder / 'mo_overlap.npy', s, allow_pickle=False)
    return dict(transpose_error=err, minimum_singular_value=float(sv.min()))


def field_gradient(out, build, center):
    """Change one Cartesian coordinate only. Reoptimize SA-CASSCF at every point."""
    series = []
    for step in STEPS:
        values = []
        for sign in (1, -1):
            label = ('plus' if sign > 0 else 'minus')+str(int(step*1.e6))
            folder = out / label
            meta = prepare(folder, build, 'lih', sign*step)
            probe, _ = execute(folder, 'xms', build / 'xms_probe', 'ref', 'smith.json')
            pt = parse_smith(probe)
            values.append(dict(label=label, displacement_bohr=sign*step, cas_Eh=meta['cas_Eh'],
                               overlap=cross(folder, build, center),
                               xms_Eh=pt['energies_Eh'], xms_residuals=pt['residuals']))
        fd = (np.array(values[0]['xms_Eh'])-values[1]['xms_Eh'])/(2*step)
        series.append(dict(step_bohr=step, points=values, H_z_gradient_Eh_per_bohr=fd.tolist()))
    save(out / 'field.json', series)
    return series


def analytical(folder, build, expected, repeat):
    folder.mkdir()
    save(folder / 'job.json', job())
    durations, spectra, derivatives = [], [expected], []
    audits = []
    for k in range(repeat):
        log, wall = execute(folder, f'analytical.{k}', build / 'BAGEL', 'job.json')
        require('The gradients will be computed analytically.' in log
                and 'Second-order optimization converged.' in log
                and 'NACME convention: <target|d/dR target2> (nacmtype full)' in log
                and 'XMS-CASPT2 rotation matrix' in log and 'SS-SR internal contraction' in log,
                'wrong derivative mode')
        spectra.append(energies(log))
        stop = re.findall(r'^Z_STOP threshold=(\S+) orbital_rms=(\S+) scaled_ci_rms=(\S+) iterations=(\d+)', log, re.M)
        require(len(stop) == 4 and all(max(float(orb), float(ci)) < float(t) <= 1.e-10
                                       for t, orb, ci, it in stop), 'unconverged Z equation')
        audits.append([dict(iterations=int(it), orbital_rms=float(orb), scaled_ci_rms=float(ci))
                       for t, orb, ci, it in stop])
        derivatives.append(vectors(log, 4))
        durations.append(wall)
    vec = derivatives[0]
    spread = float(np.ptp(derivatives, axis=0).max())
    require(spread < 1.e-8, 'derivatives changed across repetitions')
    anti = float(np.max(abs(vec[2]+vec[3])))
    translation = float(np.max(abs(vec[:2].sum(axis=1))))
    require(max(anti, translation) < 1.e-7, 'gradient translation or NAC antisymmetry failed')
    return dict(input=job(), energies_Eh=spectra[1].tolist(), gradient_Eh_per_bohr=vec[:2].tolist(),
                d01_per_bohr=vec[2].tolist(), d10_per_bohr=vec[3].tolist(),
                wall_s=durations, median_wall_s=median(durations), z_stops=audits,
                max_energy_or_gap_difference_Eh=check_spectrum(spectra), max_vector_spread=spread,
                NAC_antisymmetry_per_bohr=anti, gradient_translation_Eh_per_bohr=translation)


def coupling(folder, build, step, reference_vec):
    folder.mkdir()
    save(folder / 'job.json', job(step))
    # The numerical driver reserves finite.log for its own displaced geometries.
    log, wall = execute(folder, 'driver', build / 'BAGEL', 'job.json')
    require('NACME calculated with finite difference' in log and
            log.count('Finite difference evaluation') == 6, 'failed numerical NACME')
    detail = (folder / 'finite.log').read_text()
    require(detail.count('Second-order optimization converged.') == 12 and
            'Convergence not reached' not in detail, 'displaced CASSCF convergence failure')
    finite = vectors(log, 1)[0]
    phase = 1 if np.vdot(finite, reference_vec) >= 0. else -1
    return dict(step_bohr=step, wall_s=wall, d01_per_bohr=finite.tolist(), phase=phase,
                max_abs_difference_per_bohr=float(abs(phase*finite-reference_vec).max()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--lih', type=Path, required=True, help='LiH summary from experiment.py')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--repeat', type=int, default=3)
    args = parser.parse_args()
    require(args.repeat > 0 and len(os.sched_getaffinity(0)) == 1, 'pin a CPU core and repeat at least once')
    os.environ['BAGEL_SHARE'] = str(ROOT / 'src/basis')
    build, out = args.build.resolve(strict=True), args.out.resolve()
    meta = build_info(build)
    prior = json.loads(args.lih.read_text())
    require(prior['case'] == 'lih' and prior['input']['bagel'][0] == job()['bagel'][0], 'wrong input')
    out.mkdir()
    fd = field_gradient(out, build, args.lih.resolve().parent)
    ana = analytical(out / 'analytical', build, prior['samples'][0]['xms']['energies_Eh'], args.repeat)
    for row in fd:
        row['abs_errors_Eh_per_bohr'] = abs(np.array(ana['gradient_Eh_per_bohr'])[:, 1, 2] -
                                             row['H_z_gradient_Eh_per_bohr']).tolist()
    save(out / 'analytic.json', ana)
    numeric = [coupling(out / f'finite{k}', build, step, np.asarray(ana['d01_per_bohr']))
               for k, step in enumerate(STEPS)]
    save(out / 'derivatives.json', dict(build=meta, analytical=ana, finite_Hz=fd,
                                       finite_NAC=numeric, bohr_to_angstrom=B2A))
