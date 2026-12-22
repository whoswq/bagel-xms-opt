"""Add transported search directions to the private single-operator probe."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CI = HERE.parents[6] / 'src/multi/casscf/cuda/ci'


def once(code, old, new):
    if code.count(old) != 1:
        raise ValueError(f'Expected one insertion site for {old!r}')
    return code.replace(old, new)


def transform(code: str) -> str:
    flag = 'false' if 'dav.recycle=false;' in code else 'per_root'
    return once(code, f'dav.recycle={flag};', 'dav.recycle=true;')


if __name__ == '__main__':
    sys.path.insert(0, str(HERE.parents[1]))
    from overlay import generate
    print(transform(generate(sys.argv[1])))
