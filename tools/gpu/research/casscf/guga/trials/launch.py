"""Single-GPU trial driver. Reuse stable run metadata and device lock."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'stable'))
import run
import settings


def job(name, gpu, tables, extrapolate=False):
    if extrapolate or not gpu:
        raise ValueError('GPU only, orbital extrapolation is disabled')
    spec = settings.job(name, gpu, tables)
    if mode == 'adaptive':
        spec['bagel'][-1]['casscf_opt']['adaptive_fci_thresh'] = True
    return spec


if __name__ == '__main__':
    mode = sys.argv.pop(1)
    if mode not in ('strict', 'adaptive'):
        raise ValueError('Choose strict or adaptive CI')
    run.job = job
    sys.exit(run.main())
