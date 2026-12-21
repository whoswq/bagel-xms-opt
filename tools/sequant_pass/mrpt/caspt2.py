"""Lower the archived SMITH3 CASPT2 equations to the spin-free MRPT IR."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from math import prod
from pathlib import Path
import re
import subprocess
import sys
import tempfile

if __package__:
    from .algebra import Tensor, Term
    from .generate import ROOT, access
else:
    from algebra import Tensor, Term
    from generate import ROOT, access

sys.path.insert(0, str(ROOT / 'tools/sequant_pass'))
try:
    from v2 import export_dag_json as smith
    from v2.verify_auto_codegen import topo_tasks
finally:
    sys.path.pop(0)

SPECS = [s for s in smith.QUEUE_SPECS if s[0].startswith('caspt2_')]


def archives(smith_src=None, with_reference=False):
    """Read the upstream queues. Never rewrite the optimized production queues."""
    with tempfile.TemporaryDirectory() as tmp:
        if smith_src is None:
            smith_src = Path(tmp)
            (smith_src / 'caspt2').mkdir()

            def git(*args):
                return subprocess.check_output(['git', *args], cwd=ROOT)

            base = 'src/smith/caspt2'
            rev = '72f14df'
            files = git('ls-tree', '--name-only', '-r', rev, '--', base)
            for filename in files.decode().splitlines():
                path = Path(filename)
                if re.fullmatch(r'CASPT2_(tasks\d+\.(h|cc)|(source|norm|residual)q\.cc)', path.name):
                    (smith_src / 'caspt2' / path.name).write_bytes(git('show', rev + ':' + filename))
        saved = smith.ARCH_SMITH
        try:
            smith.ARCH_SMITH = Path(smith_src)
            queues = [smith.export_queue(*spec) for spec in SPECS]
            if with_reference:
                bodies, _, _ = smith.parse_task_impls(smith.ARCH_SMITH / 'caspt2', 'CASPT2')
                bindings = {}
                for _, files, *_ in SPECS:
                    _, tasks = smith.parse_queue_files([smith.ARCH_SMITH / f for f in files])
                    bindings.update({t['tid']: t['tensors'] for t in tasks})
                return queues, bodies, bindings
            return queues
        finally:
            smith.ARCH_SMITH = saved


def rational(scale):
    return Fraction(scale['num'], scale['den'])


def lift(task):
    """Keep exact weights outside the unscaled, immutable products."""
    if task['kind'] == 'dgemm':
        c = task['contraction']
        factors = tuple(Tensor(c[i], tuple(c[i + '_indices'])) for i in ('in0', 'in1'))
        yield Term(rational(c['scale']), factors, (), c['e0_power'])
    elif task['kind'] == 'sort_copy':
        for s in task['terms']:
            if rational(s['fac_out']) != 1:
                raise ValueError('unsupported overwrite within a sort')
            yield Term(rational(s['scale']), (Tensor(s['in_tensor'], tuple(s['in_indices'])),),
                       (), s['e0_power'])
    else:
        raise ValueError(task['kind'])


def spaces(t):
    return ''.join(x[0] for x in t.axes)


def key(t):
    return t.name + '_' + spaces(t)


def extent(s):
    return ' * '.join('n' + x for x in s)


def signature(output, term, guard):
    """Canonicalize bound labels preserving output layout and orbital types."""
    rename = {}
    for tensor in (output,) + term.factors:
        for axis in tensor.axes:
            rename.setdefault(axis, (axis[0], len(rename)))
    return guard, spaces(output), tuple(f.map(rename) for f in term.factors)


def is_hole_action(output, term):
    if len(term.factors) != 2 or term.factors[0].name != 'Gamma92':
        return False
    metric, rhs = term.factors
    i, j, p, q = output.axes
    _, r, _, s = metric.axes
    if (spaces(output) != 'ccxx' or spaces(metric) != 'xxxx'
            or len({i, j, p, q, r, s}) != 6 or metric.axes != (p, r, q, s)
            or rhs.axes != (i, r, j, s)):
        raise ValueError('unsupported Gamma92 application')
    return True


class ProductCache:
    """Static FP64 storage budget for products retained across multiple uses.

    The support of an interval is the closed range from production through
    last read. Single-use temporaries and solver storage are separate.
    """
    def __init__(self, shape, budget):
        if len(shape) != 3 or min(shape) < 1 or budget < 0:
            raise ValueError("expected positive c/x/a extents and a nonnegative cache size")
        self.dims = dict(zip('cxa', shape))
        self.budget = budget

    def choose(self, rows):
        uses = defaultdict(list)
        for i, (*_, sig) in enumerate(rows):
            if sig is not None:
                uses[sig].append(i)
        candidates = []
        for sig, indices in uses.items():
            if len(indices) < 2:
                continue
            _, _, out, term, _ = rows[indices[0]]
            size = 8 * prod(self.dims[x] for x in spaces(out))
            axes = {x for t in term.factors for x in t.axes}
            # Count dense binary products, before special lowering of Gamma92.
            saved = (len(indices)-1) * prod(self.dims[x[0]] for x in axes)
            candidates.append((Fraction(saved, size), indices, size, saved, sig))
        # Prefer more dense multiply-adds per cached byte. Use original task
        # order for ties, including across the three queues.
        live = [0] * len(rows)
        chosen = set()
        self.saved_macs = 0
        for _, indices, size, saved, sig in sorted(candidates, key=lambda c: -c[0]):
            first, last = indices[0], indices[-1]
            if size + max(live[first:last+1]) > self.budget:
                continue
            for i in range(first, last+1):
                live[i] += size
            chosen.add(sig)
            self.saved_macs += saved
        self.peak = max(live, default=0)
        return chosen


def plan(queues, cache=None):
    """Share only products whose inputs are immutable across this invocation."""
    outputs = {q['outputs'][0] for q in queues}
    writes = {t['output'] for q in queues for t in q['tasks']}
    rows = []
    counts = Counter()
    for q in queues:
        for t in topo_tasks(q['tasks']):
            if t['kind'] == 'reset':
                continue
            if t['guard'] not in ('always', 'diagonal_only'):
                raise ValueError(t['guard'])
            out = Tensor(t['output'], tuple(t['out_indices']))
            for term in lift(t):
                sig = None
                if len(term.factors) == 2 and all(f.name not in writes for f in term.factors):
                    sig = signature(out, term, t['guard'])
                    counts[sig] += 1
                rows.append((t['tid'], t['guard'], out, term, sig))

    keep = cache.choose(rows) if cache else {sig for sig, n in counts.items() if n > 1}
    shared = {}
    ntemps = 0
    operations = []
    for tid, guard, out, term, sig in rows:
        if is_hole_action(out, term) and sig is None:
            raise ValueError('cannot share a mutable Gamma92 input')
        if sig in keep or is_hole_action(out, term):
            if sig not in shared:
                name = 'shared%d' % ntemps
                ntemps += 1
                if sig in keep:
                    shared[sig] = name
                tmp = Tensor(name, out.axes)
                operations.append((tid, guard, tmp, Term(Fraction(1), term.factors)))
            else:
                tmp = Tensor(shared[sig], out.axes)
            term = Term(term.scale, (tmp,), (), term.e0_power)
        operations.append((tid, guard, out, term))
    return outputs, operations, sum(counts[sig] - 1 for sig in keep)


def emit(out, term):
    def size(axis):
        return 'n' + axis[0]

    def ref(t):
        return access(Tensor(key(t), t.axes), size)

    if is_hole_action(out, term):
        return ['bagel::mrpt::gamma92_apply(nx, nc, rdm0_[0], rdm1_xx, rdm2_xxxx, '
                + key(term.factors[1]) + ', ' + key(out) + '.data());']
    labels = dict.fromkeys(out.axes)
    for f in term.factors:
        labels.update(dict.fromkeys(f.axes))
    lines = []
    indent = ''
    for x in reversed(list(labels)):
        lines.append(indent + 'for (std::size_t %s = 0; %s < %s; ++%s)' % (x, x, size(x), x))
        indent += '  '
    factors = ['(%d.0 / %d.0)' % (term.scale.numerator, term.scale.denominator)]
    factors.extend(['e0'] * term.e0_power)
    factors.extend(map(ref, term.factors))
    lines.append(indent + ref(out) + ' += ' + ' * '.join(factors) + ';')
    return lines


def generate(queues, cache=None):
    """Emit one self-contained dense reference kernel and an ordered block ABI."""
    outputs, ops, saved = plan(queues, cache)
    writes = {key(o): spaces(o) for _, _, o, _ in ops}
    result = sorted({key(o) for _, _, o, _ in ops if o.name in outputs})
    reads = {key(f) for _, _, _, t in ops for f in t.factors}
    if 'Gamma92_xxxx' in reads:
        reads.remove('Gamma92_xxxx')
        reads.update(['rdm0_', 'rdm1_xx', 'rdm2_xxxx'])
    inputs = sorted(reads - set(writes))
    lines = ['// Generated dense CASPT2 verification kernel. Column-major sectors.',
             '// Eliminated %d repeated contractions between immutable operands.' % saved,
             '#include <src/pt2/mrpt/generated.h>', '#include <vector>', '',
             'extern "C" void caspt2_dense(std::size_t nc, std::size_t nx, std::size_t na,',
             '    double e0, bool diagonal, bool reset, const double* const* inputs, double** outputs) {']
    for i, name in enumerate(inputs):
        lines.append('  const double* const %s = inputs[%d];' % (name, i))
    for i, name in enumerate(result):
        lines += ['  double* const %s = outputs[%d];' % (name, i),
                  '  if (reset) std::fill_n(%s, %s, 0.0);' % (name, extent(writes[name]))]
    # A dense test kernel can release intermediate storage at its last read.
    last = {key(f): i for i, (_, _, _, t) in enumerate(ops) for f in t.factors}
    declared = set()
    for i, (tid, guard, out, term) in enumerate(ops):
        lines.append('  // Task%d' % tid)
        if key(out) not in declared and key(out) not in result:
            declared.add(key(out))
            lines.append('  std::vector<double> %s(%s);' % (key(out), extent(spaces(out))))
        if guard == 'diagonal_only':
            lines.append('  if (diagonal) {')
        indent = '    ' if guard == 'diagonal_only' else '  '
        lines.extend(indent + line for line in emit(out, term))
        if guard == 'diagonal_only':
            lines.append('  }')
        for name in sorted({key(f) for f in term.factors} & declared):
            if last[name] == i:
                lines.append('  std::vector<double>().swap(%s);' % name)
    lines.append('}')
    return '\n'.join(lines) + '\n', inputs, result, saved


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smith-src', type=Path, help='unmodified src/smith directory')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--shape', nargs=3, type=int, metavar=('C', 'X', 'A'),
                        help='closed, active and virtual block dimensions for the cost model')
    parser.add_argument('--cache-bytes', type=int, help='limit retained products at --shape')
    args = parser.parse_args()
    if (args.shape is None) != (args.cache_bytes is None):
        parser.error('specify --shape and --cache-bytes together')
    cache = ProductCache(args.shape, args.cache_bytes) if args.shape else None
    source, inputs, outputs, saved = generate(archives(args.smith_src), cache)
    args.output.write_text(source)
    print('CASPT2 dense kernel, %d inputs, %d outputs, %d products eliminated' %
          (len(inputs), len(outputs), saved))
    if cache:
        print('retained product peak %d bytes, estimated dense MACs saved %d' %
              (cache.peak, cache.saved_macs))
