"""Compose private diagnostics in a single cuda_ci object."""
from pathlib import Path
from runpy import run_path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from overlay import generate


def emit(variants):
    base, *stages = variants.split('+')
    if 'csf' in stages and 'recycle' in stages and stages.index('csf') < stages.index('recycle'):
        raise ValueError('Project the recycled directions before installing shared maps')
    if base == 'wide':
        src = run_path(str(HERE.parent / 'wide/overlay.py'))['streamed']()
    else:
        src = generate(base)
    for name in stages:
        if name == 'group5':
            src = run_path(str(HERE / 'kernels/group.py'))['transform'](src,width=5,grouped=True)
            continue
        if name == 'median':
            continue  # Only the DF translation unit changes.
        if name not in {'df', 'kernels', 'csf', 'recycle'}:
            raise ValueError('Unknown CI transformation')
        src = run_path(str(HERE / name / 'overlay.py'))['transform'](src)
    return src


if __name__ == '__main__':
    print(emit(sys.argv[1]))
