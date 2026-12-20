"""Benchmark GPU4PySCF 1.9.4 in a fresh process against a BAGEL TPE input."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import os
from time import perf_counter

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('input', type=Path)
parser.add_argument('--basis-dir', type=Path, default=Path(__file__).resolve().parents[4]/'src/basis')
parser.add_argument('--native', action='store_true', help='Default GPU4PySCF metric and stopping criterion')
parser.add_argument('--budget', type=int, help='Pool budget in bytes (also cap DF planning queries)')
parser.add_argument('--save-occ', type=Path, help='Optional post-timing occupied orbitals in PySCF AO order')
parser.add_argument('--save-metric', type=Path, help='Capture the metric and full eigensystem for diagnostics')
args = parser.parse_args()
if args.native and args.save_metric:
    parser.error("--save-metric requires matched metric mode")
assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
import cupy as cp
from pyscf import gto, lib
from gpu4pyscf.scf import hf
from gpu4pyscf.df import df, df_jk

mol_in, scf = json.loads(args.input.read_text())['bagel']
assert mol_in['angstrom'] and scf['diis_size'] == 5 and scf['thresh'] == 1e-12
assert cp.cuda.runtime.getDeviceCount() == 1 and lib.num_threads() == 12
assert version('gpu4pyscf-cuda12x') == '1.9.4'
packages = ['gpu4pyscf-cuda12x', 'pyscf', 'cupy-cuda12x', 'cutensor-cu12', 'numpy', 'scipy']
report = dict(packages={k: version(k) for k in packages}, threads=lib.num_threads(),
              native=args.native, budget=args.budget)
if args.budget is not None:
    pool = cp.get_default_memory_pool()
    pool.set_limit(size=args.budget)
    free = df.get_avail_mem

    def limited_free(exclude_memory_pool=False):
        # GPU4PySCF 1.9.4 otherwise sizes DF panels by global driver memory.
        allocated = pool.total_bytes() if exclude_memory_pool else pool.used_bytes()
        return min(free(exclude_memory_pool), max(0, pool.get_limit() - allocated))

    df.get_avail_mem = df_jk.get_avail_mem = limited_free


def basis(name):
    payload = (args.basis_dir/(name + '.json')).read_bytes()
    report[name] = sha256(payload).hexdigest()
    raw = json.loads(payload)
    return {atom: [['spdfghi'.index(sh['angular']), *map(list, zip(sh['prim'], *sh['cont'], strict=True))]
                   for sh in raw[atom]] for atom in ('C', 'H')}


class ResidualConverged(Exception):
    pass


def observe(state):
    global final_orbitals, warm_start
    # GPU4PySCF 1.9.4 invokes callback after the unextrapolated Fock
    # build and energy, before its own stopping test.
    fds = state['fock'] @ state['dm'] @ state['s1e']
    rms = float(cp.linalg.norm(fds-fds.T))/mol.nao
    now = perf_counter()  # scalar read above synchronizes the SCF stream
    if state['cycle'] == 1:
        warm_start = now
    elif state['cycle'] > 1:
        report['warm_scf_step_s'] = (now-warm_start)/(state['cycle']-1)
    report.update(residual=rms, energy=float(state['e_tot']), iterations=state['cycle']+1,
                  ao_rank=state['x_orth'].shape[1],
                  norm_gorb=float(state['norm_gorb']))
    print('RMS', state['cycle']+1, rms, report['energy'], flush=True)
    if not args.native and rms < scf['thresh']:
        if args.save_occ:
            final_orbitals = (state['mo_coeff'], state['mo_occ'])
        raise ResidualConverged


def force_ed(*args, **kwargs):
    # Select the library's own spectral fallback, even for positive definite metrics.
    raise RuntimeError('use eigenvalue cutoff')


decompose = df._decompose_j2c
metric = {}


def capture_eigh(matrix):
    assert matrix.shape == (2876, 2876)
    cp.cuda.runtime.deviceSynchronize()
    before = perf_counter()
    metric['j2c'] = cp.asnumpy(matrix)
    copy_time = perf_counter()-before
    w, v = eigh(matrix)
    cp.cuda.runtime.deviceSynchronize()
    before = perf_counter()
    metric['w'], metric['v'] = cp.asnumpy(w), cp.asnumpy(v)
    report['metric_copy_s'] = copy_time + perf_counter()-before
    return w, v


def record_rank(*params, **kwargs):
    if args.save_metric:
        # Isolate the hook to the single-rank DF metric calculation.
        from unittest.mock import patch
        with patch.object(cp.linalg, 'eigh', capture_eigh):
            coeff, tag = decompose(*params, **kwargs)
    else:
        coeff, tag = decompose(*params, **kwargs)
    report.update(metric=tag, aux_rank=coeff.shape[1])
    print('Metric', tag, coeff.shape, flush=True)
    return coeff, tag


eigh = cp.linalg.eigh
df._decompose_j2c = record_rank
if not args.native:
    df.cholesky = force_ed
    df.LINEAR_DEP_THR = 1.e-8
    hf.overlap_zero_eigenvalue_threshold = 1.e-8

start = perf_counter()
coords = [(a['atom'], [x/(5.2917721067e-11*1e10) for x in a['xyz']]) for a in mol_in['geometry']]
mol = gto.M(atom=coords, unit='Bohr', basis=basis(mol_in['basis']), cart=False, symmetry=False, verbose=4)
assert mol.nao == 778 and mol.nelectron == 176 and abs(mol.energy_nuc()-2147.3214636975) < 1.e-8
mf = hf.RHF(mol).density_fit(auxbasis=basis(mol_in['df_basis']))
mf.diis_space, mf.conv_tol, mf.max_cycle = scf['diis_size'], scf['thresh'], scf['maxiter']
mf.chkfile = None
mf.callback = observe
if not args.native:
    mf.conv_tol_grad = 0.0  # disable early exit through native energy + gradient gate
cp.cuda.runtime.deviceSynchronize()
t0 = perf_counter()
try:
    mf.kernel()
    converged = bool(mf.converged)
except ResidualConverged:
    converged = True
cp.cuda.runtime.deviceSynchronize()
end = perf_counter()
if args.save_occ and converged:
    import numpy as np
    c, occ = (mf.mo_coeff, mf.mo_occ) if args.native else final_orbitals
    np.save(args.save_occ, cp.asnumpy(c[:, occ > 0]))
    report['save_occ_s'] = perf_counter()-end
if args.save_metric:
    import numpy as np
    assert len(metric) == 3
    before = perf_counter()
    args.save_metric.mkdir(parents=True, exist_ok=True)
    for name, value in metric.items():
        np.save(args.save_metric / (name + '.npy'), value)
    report['metric_write_s'] = perf_counter()-before
report.update(converged=converged, kernel_s=end-t0, molecule_and_kernel_s=end-start,
              nao=mol.nao, electrons=mol.nelectron, nuclear=float(mol.energy_nuc()),
              naux=mf.with_df.auxmol.nao, init_guess=mf.init_guess, diis_space=mf.diis_space,
              cderi_device=isinstance(mf.with_df._cderi[0], cp.ndarray),
              energy_terms={k: float(mf.scf_summary[k]) for k in ('e1', 'e2', 'coul', 'exc', 'nuc')},
              cderi_bytes=mf.with_df._cderi[0].nbytes)
print('GPU4_RESULT', json.dumps(report), flush=True)
assert converged and report['naux'] == 2876
if not args.native:
    assert report['ao_rank'] == 778 and report['aux_rank'] == 2874 and report['residual'] < scf['thresh']
