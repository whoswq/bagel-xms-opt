#!/usr/bin/env python3
"""Prepare canonical, pre-set_active FP64 RHF coefficients for paired CAS jobs."""
import argparse
import json
from math import isqrt
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from metric_reference import replace, source
sys.path.insert(0, str(HERE.parents[3]))
from tools.gpu.benchmark import gpu_options


def capture():
    """Emit a diagnostic RHF object for ordinary and spectral CPU/GPU jobs."""
    marker = 'void RHF::report_convergence(double residual, int iterations) const {'
    return '#include <fstream>\n' + replace(source(), marker, marker + r'''
  if (mpi__->size() != 1 || !coeff_ || !std::isfinite(residual) ||
      !std::isfinite(energy_) || !(residual < thresh_scf_))
    throw runtime_error("Invalid RHF orbital export");
  ofstream out;
  out.exceptions(ios::failbit | ios::badbit);
  out.open("rhf.bin", ios::binary);
  out.write(reinterpret_cast<const char*>(coeff_->data()), coeff_->size()*sizeof(double));
  out.close();
  cout << "RHF_EXPORT rows=" << coeff_->ndim() << " cols=" << coeff_->mdim()
       << " nocc=" << nocc_ << " layout=column-major" << endl;''')


def inputs(folder):
    """Write the four two-block inputs, keeping the archived molecule and SCF settings."""
    folder.mkdir(parents=True, exist_ok=False)
    for name in ('cpu-fp64', 'cpu-high', 'gpu-fp64', 'gpu-high'):
        mol, hf = json.loads((HERE/'diagnostic_inputs.json').read_text())['ta']['input'][:2]
        if name.startswith('cpu'):
            mol.pop('gpu')
            if name == 'cpu-high':
                hf['compensated_df'] = True
        elif name == 'gpu-fp64':
            mol['gpu'] = gpu_options(dict(device=0, memory_fraction=.95), 'resident-fp64', False)
        else:
            mol['gpu'].update(metric_inverse='spectral', reference_metric=False, ozaki2_metric_moduli=18)
        (folder/(name+'.json')).write_text(json.dumps({'bagel': [mol, hf]}, indent=2))


def canonical(initial, cas):
    """Invert Reference::set_active for the square, closed-shell RHF case."""
    n = isqrt(len(initial)//8)
    active = sorted(i-1 for i in cas['active'])
    nocc = cas['nclosed'] + cas['nact']//2
    if (n*n*8 != len(initial) or not 0 < nocc <= n or cas['nact'] % 2
            or len(active) != cas['nact'] or len(set(active)) != len(active)
            or any(i < 0 or i >= n for i in active)
            or sum(i < nocc for i in active) != cas['nact']//2):
        raise ValueError('Invalid closed-shell coefficients or active orbital list')
    order = ([i for i in range(nocc) if i not in active] + active +
             [i for i in range(nocc, n) if i not in active])
    columns = [None]*n
    for j, i in enumerate(order):
        columns[i] = initial[j*n*8:(j+1)*n*8]
    return b''.join(columns)


def restore(folder, output):
    """Restore the canonical MO matrix only if it appears in the RHF archive."""
    case = json.loads((HERE/'diagnostic_inputs.json').read_text())['ta']
    mol = json.loads((folder/'input.json').read_text())['bagel'][0]
    if any(mol[k] != case['input'][0][k] for k in ('basis','df_basis','geometry')):
        raise ValueError('Unexpected reference geometry or basis')
    initial = (folder/'initial.bin').read_bytes()
    mo = canonical(initial, case['input'][-1])
    archive = (folder/'start.archive').read_bytes()
    offset = archive.find(mo)
    if offset < 0:
        raise ValueError('Failed to match all canonical columns in the RHF archive')
    for suffix, name in [('.json', 'input.json'), ('.log', 'run.log')]:
        output.with_suffix(suffix).write_bytes((folder/name).read_bytes())
    output.with_suffix('.bin').write_bytes(mo)
    print(f'archive_offset={offset} bytes={len(mo)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--restore', nargs=2, type=Path, metavar=('TA_CPU_DIR', 'PREFIX'),
                        help='recover the original CPU orbitals instead of emitting C++')
    action.add_argument('--inputs', type=Path, help='generate independent RHF inputs in a new directory')
    args = parser.parse_args()
    if args.restore:
        restore(*args.restore)
    elif args.inputs:
        inputs(args.inputs)
    else:
        print(capture())
