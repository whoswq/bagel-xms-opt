"""Generate a diagnostic overlay to compare both Hessian actions on each host trial."""
import argparse
import re
import sys
from pathlib import Path

if __package__:
    from ..short_probe import ROOT, replace_once, solver
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from short_probe import ROOT, replace_once, solver


def generate(directory):
    # Retain the original host subspace solver to feed the very same trial
    # into both projections. Both actions use the same GPU DF response.
    source = replace_once(solver(), 'const bool resident_ah=device', 'const bool resident_ah=false && device')
    header = Path('src/casopt/df_projected.h')
    code = (ROOT/header).read_text()
    code = replace_once(code, '    auto sigma = trot->clone();', '''    std::shared_ptr<RotFile> candidate;
    auto sigma = trot->clone();''')
    code = replace_once(code, '        return sigma;', '''        candidate=sigma;
        sigma=trot->clone();''')
    code = replace_once(code, '    sigma->scale(0.5);', r'''    sigma->scale(0.5);
    if (candidate) {
      double scale=std::max(sigma->norm(),candidate->norm());
      candidate->ax_plus_y(-1.,*sigma);
      double err=candidate->norm(),rel=1.e-12*scale;
      bool ok=std::isfinite(err) && std::isfinite(scale) && err<=std::max(1.e-12,rel);
      std::cerr<<"HVP_CHECK error="<<err<<" scale="<<scale<<" failed="<<!ok
               <<" abs_fallback="<<(ok && err>rel)<<std::endl;
    }''')
    (directory/header).parent.mkdir(parents=True, exist_ok=True)
    (directory/header).write_text(code)
    (directory/'solver.cc').write_text(source)


def verify(text):
    count, = re.findall(r'\[CASOPT_PROF\].*?micros=(\d+)', text)
    rows = re.findall(r'^HVP_CHECK error=(\S+) scale=(\S+) failed=([01]) abs_fallback=([01])$', text, re.M)
    if not rows or len(rows) != int(count):
        raise ValueError('incomplete Hessian check')
    return dict(checks=len(rows), max_error=max(float(row[0]) for row in rows),
                failed=sum(int(row[2]) for row in rows), abs_fallback=sum(int(row[3]) for row in rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('--verify', action='store_true', help='check a diagnostic log instead of creating sources')
    args = parser.parse_args()
    if args.verify:
        result = verify(args.path.read_text())
        print(result)
        raise SystemExit(int(bool(result['failed'])))
    generate(args.path)
