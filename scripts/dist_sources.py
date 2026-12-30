"""Add support files omitted by Automake's per-library compilation lists."""
from pathlib import Path
import shutil
import sys


def copy_sources(source, target):
    # Also works in an unpacked tarball. Avoid copying build trees, logs,
    # bytecode and local archives when distributing from a working checkout.
    patterns = {
        'btas': {'.h', '.hpp'},
        'src': {'.h', '.hpp', '.cc', '.cpp', '.cu', '.cuh', '.inc', '.minao'},
        'src/basis': {'.json'},
        'docs/origin': {'.html', '.css', '.js', '.txt', '.png', '.jpg', '.svg', '.ico', '.gif', '.pdf', '.inv'},
        'docs/gpu': {'.md'},
        'docs/xms-opt': {'.md'},
        'examples': {'.json', '.md'},
        'tools/sequant_pass': {'.md', '.py', '.h', '.cc', '.cu', '.cuh', '.sh', '.inc'},
        'tools/sequant_pass/v2': {'.cpp', '.hpp'},
        'tools/active_guess': {'.md', '.py', '.cc'},
        'tools/ccgen': {'.py'},
        'tools/ccbench': {'.py', '.cc', '.h', '.cu'},
        'tools/csf_table': {'.py'},
        'tools/gpu': {'.py', '.sh', '.cc', '.h', '.cu', '.cuh', '.md', '.xyz', '.template', '.in', '.json'},
        'test': {'.json'},
    }
    for directory, suffixes in patterns.items():
        for path in (source / directory).rglob('*'):
            relative = path.relative_to(source)
            if any(p.startswith('.') or p == '__pycache__' for p in relative.parts):
                continue
            if path.suffix not in suffixes or not path.is_file() or path.is_symlink():
                continue
            out = target / relative
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, out)


if __name__ == '__main__':
    copy_sources(Path(sys.argv[1]), Path(sys.argv[2]))
