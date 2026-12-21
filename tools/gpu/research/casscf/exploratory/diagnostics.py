"""Read the fixed-orbital diagnostic snapshots and prepare the memory probe."""
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from full_summary import profile_fields


def write(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False, ensure_ascii=False)
        f.write('\n')


def environment(device):
    threads = len(os.sched_getaffinity(0))
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(('BAGEL_CAS_', 'BAGEL_CUDA_SIGMA_', 'BAGEL_PROBE_'))
    }
    env.update(
        CUDA_VISIBLE_DEVICES=device,
        OMP_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads),
        OMP_PLACES='cores',
        OMP_PROC_BIND='close',
        OMP_DYNAMIC='FALSE',
        MKL_DYNAMIC='FALSE',
        OMP_STACKSIZE='1G',
        OMP_MAX_ACTIVE_LEVELS='2',
        OMP_WAIT_POLICY='PASSIVE',
        KMP_BLOCKTIME='0',
        I_MPI_FABRICS='shm',
    )
    return env


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def fields(log, name):
    lines = re.findall(r'^ *' + re.escape(name) + r' (.*)$', log, re.M)
    if not lines:
        return {}
    require(len(lines) == 1, f'multiple {name} lines')

    def numeric(v):
        try:
            return int(v) if v.isdigit() else float(v)
        except ValueError:
            return v

    return {k: numeric(v) for k, v in re.findall(r'(\w+)=(\S+)', lines[0])}


def one(pattern, log):
    rows = re.findall(pattern, log, re.M)
    require(len(rows) == 1, f'Expected one {pattern}, got {len(rows)}')
    return rows[0]


def portable(data):
    """Only the actual location of a verified CSF table may vary."""
    job = []
    for b in data['bagel']:
        block = dict(b)
        if 'csf_table' in block:
            block['csf_table'] = Path(block['csf_table']).name
        job.append(block)
    return dict(bagel=job)


def energy_vector(text, n):
    values = list(map(float, text.split()))
    require(len(values) == n and all(map(math.isfinite, values)), 'Invalid root energies')
    return values


def launch(exe, inputs, folder, env, lock):
    """Repeat one converged job to export the orbital coefficients."""
    folder.mkdir()
    write(folder / 'input.json', inputs)
    with lock.open('a') as handle, (folder / 'run.log').open('wb') as log:
        fcntl.flock(handle, fcntl.LOCK_EX)
        write(folder / 'launch.json', dict(program=exe.name, inputs=inputs))
        result = subprocess.run([str(exe), 'input.json'], cwd=folder, stdout=log, stderr=subprocess.STDOUT, env=env)
        (folder / 'exit.txt').write_text(str(result.returncode) + '\n')
        result.check_returncode()


def read_log(folder, gpu=True):
    """Check the original diagnostic input, backend, convergence and root counts."""
    inp = folder / 'input.json'
    require((folder / 'exit.txt').read_text().strip() == '0', 'Failed process')
    record = folder / 'launch.json'
    if record.exists():
        require(json.loads(record.read_text())['inputs'] == json.loads(inp.read_text()), 'Changed input')
    log = (folder / 'run.log').read_text()
    job = json.loads(inp.read_text())
    mol, hf, cas = job['bagel']
    require([b['title'] for b in (mol, hf, cas)] == ['molecule', 'hf', 'casscf'], 'Wrong job')
    n = cas['nstate']
    require(
        'EXCEPTION' not in log
        and 'Convergence not reached' not in log
        and ' match=0' not in log
        and 'SCF iteration converged.' in log
        and 'Second-order optimization converged.' in log,
        'BAGEL failed or convergence not documented',
    )
    require(
        ('CUDA DF-RHF device=' in log) == gpu == ('CUDA_CASSCF energies' in log)
        and bool(mol.get('gpu', {}).get('enabled')) == gpu,
        'Wrong backend',
    )
    rhf = fields(log, 'RHF_RESULT')
    require(
        math.isfinite(rhf['energy'])
        and 0 <= rhf['residual'] < hf['thresh']
        and 0 < rhf['iterations'] <= hf.get('maxiter', 100),
        'Invalid RHF',
    )
    p = profile_fields(log)
    macros, micros = int(p.pop('macros')), int(p.pop('micros'))
    i, rms, values = one(r'^CAS_FINAL (\d+) (\S+) (.*)$', log)
    energies = energy_vector(values, n)
    require(
        0 < macros == int(i) + 1 <= cas['maxiter'] and micros > 0 and 0 <= float(rms) < cas['thresh'],
        'Invalid orbital convergence',
    )
    ci = re.findall(
        r'NATIVE_CSF_FCI_DONE roots=(\d+) iterations=\d+ true_max_rms=(\S+) threshold=(\S+)', log
    )
    require(
        len(ci) >= macros and all(int(r) == n and 0 <= float(x) <= float(y) < math.inf for r, x, y in ci),
        'Missing or unconverged CI solve',
    )
    steps = re.findall(r'^STEP_RESULT (\d+) (.*)$', log, re.M)
    frames = {k: energy_vector(v, n) for k, v in steps}
    rejected = log.count('CASOPT trust-region rejected step')
    require(
        list(frames) == sorted(frames, key=int)
        and '0' in frames
        and len(frames) == len(steps) == macros - rejected
        and i in frames
        and frames[i] == energies
        and all(0 <= int(k) < macros for k in frames),
        'Missing or duplicate macro steps',
    )
    grad, ci_rms = map(float, one(rf'^STEP_RMS {i} (\S+) (\S+)$', log))
    ci_limit = cas.get('thresh_fci', cas['thresh'])
    require(
        grad == float(rms) and 0 <= ci_rms <= ci_limit and float(ci[-1][1]) <= ci_limit,
        'CI or orbital residual fails the input limit',
    )
    if gpu:
        require(
            energy_vector(one(r'CUDA_CASSCF energies (.*)$', log), n) == energies, 'Different GPU roots'
        )
        device = fields(log, 'CUDA_CI')
        eri = fields(log, 'CUDA_CAS_ERI')
        require(
            device['states'] == n and device['rdm'] >= macros - rejected and device['solves'] > 0
            and fields(log, 'CUDA_CAS_HESSIAN')['steps'] == micros,
            'Missing device CI or Hessian',
        )
        require(
            eri['failed'] == 0 and eri['checked'] == cas['nact'] ** 4 and 0 <= eri['norm_error'] <= 1e-12,
            'Missing or failed active ERI check',
        )
        require(
            'CUDA_RESIDENT_SCF' in log
            and mol['gpu'].get('metric_inverse') == 'spectral'
            and mol['gpu']['adaptive_precision'] is False
            and mol['gpu']['ozaki2_exchange_moduli'] == mol['gpu']['ozaki2_metric_moduli'] == 20
            and ' moduli=20/20/20' in log
            and 'CUDA_CASSCF FP64' in log
            and fields(log, 'CUDA_METRIC')['method'] == 'spectral',
            'Different spectral control',
        )
    return job, dict(states_Eh=energies, rhf_Eh=rhf['energy'])
