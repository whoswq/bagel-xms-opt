"""Read converged endpoints and independent solver evidence."""
from collections import Counter
import json
import math
import re
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

from ..cases import CASES, DPP
from ..timings import records, require


def scf(text, result, hf):
    label = 'ROHF' if hf['title'] == 'rohf' else 'RHF'
    record, = records(text, label + '_RESULT')
    require(math.isfinite(record['energy']), f'Invalid {label} energy')
    tol = hf.get('thresh_scf', hf.get('thresh'))
    limits = result['effective_thresholds'][label + '_THRESH']
    if limits:
        effective, = limits
        require(tol is None or effective['scf'] <= tol, f'Unexpected {label} threshold')
        tol = effective['scf']
    if label == 'ROHF':
        ne = CASES[result['case']]['electrons']
        require(record['nalpha'] + record['nbeta'] == ne and record['nalpha'] - record['nbeta'] == hf['nopen']
                and math.isfinite(record['s2']), 'Invalid ROHF occupations or spin')
        require(record['converged'] == 1, 'ROHF convergence')
        result['coverage'].pop('rhf', None)
        result['coverage']['rohf'] = record['backend']
    result['energies'][label.lower()] = [record['energy']]
    result['work']['scf'] = record
    require(0 <= record['residual'] and (tol is None or record['residual'] < tol)
            and 0 < record['iterations'] <= hf['maxiter'], f'{label} convergence')
    total = result['stages_s'].get('METHOD: ' + hf['title'].upper())
    if total:
        result['stages_s'][label + '.wall_per_iteration'] = [total[0] / record['iterations']]
    return record['energy']


def read_guess(path, name, guess, energy):
    """Validate the reference space against the model and expose selected orbital sources."""
    info = json.loads(path.read_text())
    ne = CASES[name]['electrons']
    spin = CASES[name].get('nspin', 0)
    field = 'rohf_energy' if spin else 'rhf_energy'
    closed = (ne - guess['nelec']) // 2
    require(info[field] == energy and info.get('nopen', 0) == spin and info['nelec'] == guess['nelec']
            and info['nclosed'] == closed and info['nact'] == guess['nact']
            and info['threshold'] == guess['threshold'] and info['active_occupied'] == (info['nelec'] + spin) // 2
            and info['active_virtual'] == info['nact'] - info['active_occupied'], 'Wrong initial reference')
    orbitals = info.pop('orbitals')
    occupations = [2] * (ne // 2) + [1] * spin + [0] * (len(orbitals) - (ne + spin) // 2)
    require(len(orbitals) == closed + info['nact'] + info['external'] and info['external'] >= 0
            and all(o['mo'] == i+1 and o['occupation'] == occupations[i]
                    and math.isfinite(o['energy']) and math.isfinite(o['weight'])
                    for i, o in enumerate(orbitals)), 'Invalid MO diagnostics')
    require(all(0 <= info[k] < math.inf for k in ('orthogonality_error', 'density_error', 'rotation_error', 'seconds')),
            'Invalid orbital rotation diagnostics')
    info['sources'] = [o['source'] for o in orbitals[closed:closed+info['nact']]]
    if spin:
        require(info['sources'][info['active_occupied'] - 1] == 'singly_occupied',
                'Missing singly occupied ROHF orbital')
    if 'active_sources' in CASES[name]:
        require(Counter(info['sources']) == CASES[name]['active_sources'], 'Unexpected active orbital sources')
    return info


def parse(text, result, cas, blocks):
    roots = cas['nstate']
    result['coverage'].update(casscf='cuda' if 'CUDA_CASSCF ' in text else 'cpu',
                              ci='cuda' if 'CUDA_CI rows=' in text else 'cpu')
    require('Second-order optimization converged.' in text, 'CASSCF did not converge')
    spectra = re.findall(r'^[ \t]*CAS_RESULT (.+)$', text, re.M)
    if not spectra:
        # Older derivative logs repeated the same spectrum at the CI and reference boundaries.
        spectra = list(dict.fromkeys(re.findall(
            r'^(?:CAS_FINAL \d+ \S+|CAS_REFERENCE|[ \t]*CUDA_CASSCF energies) (.+)$', text, re.M)))
    require(len(spectra) == 1, 'Missing or duplicate full-precision CASSCF energies')
    energies = list(map(float, spectra[0].split()))
    require(len(energies) == roots and all(map(math.isfinite, energies)), 'Invalid CASSCF roots')
    result['energies']['casscf'] = energies
    limits = result['effective_thresholds']['CAS_THRESH']
    if limits:
        final, = limits
        require(0 <= final['orbital_rms'] <= final['orbital'] <= cas['thresh'], 'Orbital gradient')
        result['work']['orbital_rms'] = final['orbital_rms']
    ci = records(text, 'NATIVE_CSF_FCI_DONE')
    result['work'].update(ci_iterations=sum(r['iterations'] for r in ci), ci_solves=len(ci),
                          ci_final=ci[-1] if ci else None)
    result['effective_thresholds']['ci'] = sorted({r['threshold'] for r in ci})
    require(ci and all(r['roots'] == roots and 0 <= r['true_max_rms'] <= r['threshold']
                       and 0 <= r['iterations'] <= cas['maxiter_fci'] for r in ci), 'CI residuals')
    require(ci[-1]['threshold'] <= cas['thresh_fci'], 'Final CI threshold')
    require(0 < result['work']['macros'] <= cas['maxiter'], 'CASSCF macro steps')


def response(text, result, cas, blocks):
    grads = blocks[-1]['grads']
    atoms = len(blocks[0]['geometry'])
    z = records(text, 'Z_NATIVE_RESIDUAL')
    stops = records(text, 'Z_STOP')
    exact = records(text, 'Z_TRUE_RESIDUAL')
    if stops or exact:
        # The determinant solver emits a recurrence stop followed by an
        # independent b+A*z audit, before exporting each derivative.
        sequence = re.findall(r'^[ \t]*(CAS_RESPONSE_Z|Z_STOP|Z_TRUE_RESIDUAL|CAS_DERIVATIVE) ', text, re.M)
        require(not z and sequence == ['CAS_RESPONSE_Z', 'Z_STOP', 'Z_TRUE_RESIDUAL', 'CAS_DERIVATIVE'] * len(grads),
                'Incomplete or duplicate Z residuals')
        targets = result['effective_thresholds']['CAS_RESPONSE_Z']
        result['work']['z_stops'] = stops
        for task, target, stop, audit in zip(grads, targets, stops, exact, strict=True):
            require(0 < audit['threshold'] == stop['threshold'] == target['threshold'] <= cas['zthresh']
                    and target['maxiter'] == task['maxziter'], 'Wrong Z threshold or iteration limit')
            require(min(stop['orbital_rms'], stop['scaled_ci_rms']) >= 0
                    and stop['orbital_rms'] + stop['scaled_ci_rms'] == audit['iteration_sum'] < stop['threshold'],
                    'Inconsistent Z stopping residual')
            require(0 <= stop['iterations'] <= target['maxiter'] and
                    min(audit['orbital_rms'], audit['scaled_ci_rms']) >= 0 and
                    audit['orbital_rms'] + audit['scaled_ci_rms'] <= audit['threshold'], 'Z true residuals')
            z.append(dict(audit, iterations=stop['iterations'], source='Z_TRUE_RESIDUAL', converged=1))
    result['work']['z'] = z
    require(len(z) == len(grads) and all(
        r['converged'] == 1 and min(r['orbital_rms'], r['scaled_ci_rms']) >= 0
        and r['orbital_rms'] + r['scaled_ci_rms'] <= r['threshold'] <= cas['zthresh']
        and 0 <= r['iterations'] <= task['maxziter'] for task, r in zip(grads, z)), 'Z residuals')
    output = re.findall(r'^CAS_DERIVATIVE (\w+) (\d+) (\d+) (.+)$', text, re.M)
    require(len(output) == len(grads), 'Missing derivative target')
    for task, (label, i, j, raw) in zip(grads, output):
        require((label, int(i), int(j)) == (task['title'], task['target'], task.get('target2', task['target'])),
                'Wrong derivative target')
        data = list(map(float, raw.split()))
        require(len(data) == 3 * atoms and all(map(math.isfinite, data)), 'Incomplete or invalid derivative')
        result['vectors']['gradient' if label == 'force' else 'nac'] = data
    spectra = re.findall(r'^CAS_SPECTRUM (.+)$', text, re.M)
    require(len(spectra) == len(grads) and all(list(map(float, s.split())) ==
            result['energies'].get('xms', result['energies']['casscf']) for s in spectra), 'Inconsistent spectra')


def guga(folder, spec, result):
    """Use the research driver's integrity checks without requiring an archived run."""
    sys.path.insert(0, str(DPP))
    try:
        from analyze_full import collect, trajectory
    finally:
        sys.path.pop(0)
    with TemporaryDirectory() as tmp:
        collect(folder, Path(tmp))
        run = trajectory(Path(tmp))
    require(run['converged'], 'Incomplete GUGA trajectory')
    states = run['steps'][-1]['ci']['energies_Eh']
    require(len(states) == spec['bagel'][-1]['nstate'], 'Missing GUGA states')
    result['energies'].update(casscf=states)
    result['coverage'].update(casscf='cuda', ci='guga-resident')
    result['work'].update(ci_iterations=run['iterations'], macros=run['solves'], micros=run['micro'],
                          rejected=run['rejected'], rdm_checks=run['rdm_checks'])
    result['wall_s'] = run['wall_s']
    result['stages_s']['CASSCF.total'] = [run['casscf_s']]
