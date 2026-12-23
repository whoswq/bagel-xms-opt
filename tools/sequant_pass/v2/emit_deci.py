#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Lower the diagonal V2 deciq and deci2q opaque tasks for a single active tile.

The original subtask's Index equality guards all hold in this layout.
Elementwise deltas survive as repeated coordinates in the address expressions.
One CTA owns a contiguous slice of one output, with traces in source order.
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CAS = ROOT / "src/smith/caspt2"
OUT = CAS / "generated_v2/deci_opaque.cuh"
RANK = (0, 2, 4, 6, 6)  # den4ci contains a Fock contraction.


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def coordinates(expr: str) -> list[str]:
    """Accept only BAGEL column-major addresses, all extents nactive."""
    variables = re.findall(r'ix\d+', expr)
    normalized = re.sub(r'x\d+\.size\(\)', 'n', expr)
    require(normalized == address(variables), f"unexpected index {expr}")
    return variables


def address(variables: list[str]) -> str:
    if not variables:
        return "0"
    if len(variables) == 1:
        return variables[0]
    return f"{variables[0]}+n*({address(variables[1:])})"


def lower(task: int, code: str, nargs: int) -> tuple[str, str]:
    """Compose the initial sort with every output term and remove the buffer."""
    require(not re.search(r'if \((?!x\d+ == x\d+(?: && x\d+ == x\d+)*\))', code),
            "nonlocal guard")
    args = re.findall(r'in\(0\)->get_block\(([^)]*)\)', code)
    require(len(args) == 1 and len(re.findall(r'in\(1\)->get_block', code)) == nargs-1,
            "unexpected input blocks")
    rank = len(re.findall(r'x\d+', args[0]))
    perm = [int(i) for i in re.search(r'sort_indices<([^>]+)>\(i0data, i0data_sorted', code)[1].split(',')]
    require(perm[-4:] == [0, 1, 1, 1] and sorted(perm[:-4]) == list(range(rank)), "input sort")
    inverse = [perm[:-4].index(i) for i in range(rank)]
    blocks = re.findall(r'std::unique_ptr<double\[\]> o(\d)data\(new.*?;\n(.*?)'
                        r'out\(\1\)->add_block\(o\1data([^;]*)\);', code, re.S)
    require(blocks and len(blocks) == code.count('->add_block('), "unparsed output blocks")
    terms = defaultdict(list)
    for index, body, dest in blocks:
        slot = int(index)
        dims = RANK[slot]
        require(len(re.findall(r'x\d+', dest)) == dims, "output rank")
        axes = [f"a{i}" for i in range(dims)]
        loops = re.findall(r'for \(int (ix\d+) = 0; \1 != x\d+\.size\(\); \+\+\1\)', body)
        sort = re.search(r'sort_indices<([^>]+)>\(i0data_sorted, o\ddata', body)
        if sort:
            spec = [int(i) for i in sort[1].split(',')]
            require(not loops and spec[:-4] == list(range(dims)) and dims == rank
                    and spec[-4:] in ([1, 1, 1, 1], [1, 1, -1, 1]), "output sort")
            factor, src, fock, reductions = f"{spec[-2]}.0", axes, [], []
        else:
            expr = re.findall(r'o\ddata\[(.*?)\] \+=\s*(-?\d+\.\d+) \* '
                              r'(?:fdata\[(.*?)\] \* )?i0data_sorted\[(.*?)\];', body)
            require(len(expr) == 1 and body.count('+=') == 1 and len(loops) == body.count("for ("),
                    "unsupported contraction")
            out, factor, f, src = expr[0]
            free, src = coordinates(out), coordinates(src)
            fock = coordinates(f) if f else []
            require(len(src) == rank and len(fock) in (0, 2) and (not fock or nargs == 2),
                    "input ranks")
            require(len(set(free)) == dims == len(free) and set(loops) == set(free + src + fock)
                    and len(loops) == len(set(loops)), "unbound coordinates")
            reductions = [i for i in loops if i not in free]
            names = dict(zip(free, axes))
            src = [names.get(i, i) for i in src]
            fock = [names.get(i, i) for i in fock]
        rhs = f"{factor} * "
        if fock:
            rhs += f"fock[{address(fock)}] * "
        rhs += f"input[{address([src[i] for i in inverse])}]"
        terms[slot].append((reductions, rhs))

    # Put the expensive short traces first and the dense bulk last. No warp
    # switches output or executes multiple ranks. The two rank-six outputs
    # can have very different costs even though their shapes are identical.
    slots = sorted(terms, key=lambda i: (RANK[i], -len(terms[i])))
    sig = "int n, unsigned reciprocal, const double* input, " + ("const double* fock, " if nargs == 2 else "")
    sig += "OpaqueOutputs out"
    lines = [f"__global__ void opaque_{task}({sig}) {{", "  int block=blockIdx.x;"]
    grid = []
    for slot in slots:
        group = terms[slot]
        dims = RANK[slot]
        limit = '*'.join(['n']*dims) or '1'
        grid.append(f"opaque_blocks(n{dims})" if dims else "1")
        last = slot == slots[-1]
        lines += ["  {" if last else f"  if (block<opaque_blocks({limit})) {{",
                  "    const int t=block*opaque_threads+threadIdx.x;",
                  f"    if (t>={limit}) return;"]
        if dims:
            lines.append("    unsigned q=t;")
            for d in range(dims-1):
                lines.append(f"    const int a{d}=opaque_digit(q,n,reciprocal);")
            lines.append(f"    const int a{dims-1}=q;")
        lines.append(f"    double sum=out.data[{slot}][t];")
        for reductions, rhs in group:
            if reductions:
                lines += ["    {", "      double term=0.;"]
                pad = "      "
                for r in reductions:
                    lines.append(f"{pad}for (int {r}=0; {r}<n; ++{r})")
                    pad += "  "
                lines += [f"{pad}term+={rhs};", "      sum+=term;", "    }"]
            else:
                lines.append(f"    sum+={rhs};")
        lines.append(f"    out.data[{slot}][t]=sum;")
        if not last:
            lines += ["    return;", "  }", f"  block-=opaque_blocks({limit});"]
        else:
            lines.append("  }")
    lines += ["}", ""]
    args = "nactive,reciprocal,input," + ("fock," if nargs == 2 else "") + "out"
    launch = f"    case {task}: opaque_{task}<<<{'+'.join(grid)},opaque_threads,0,stream>>>({args}); break;"
    return '\n'.join(lines), launch


def emit() -> str:
    tasks = []
    for queue in ("mscaspt2_deciq", "mscaspt2_deci2q"):
        spec = (CAS / f'generated_v2/auto_v2_{queue}.h').read_text()
        diag = spec.split(f"namespace {queue}_diag {{", 1)[1].split("kOpaques[] = {", 1)[1].split("};", 1)[0]
        matches = re.findall(r'\{ (\d+), 15, -1, ([12]),', diag)
        require(len(matches) == len(diag.strip().splitlines()) and matches, "unexpected opaque descriptors")
        tasks.extend(matches)
    require(len(set(i for i, _ in tasks)) == len(tasks), "duplicate opaque task")
    bodies = {i: body for path in CAS.glob("MSCASPT2_tasks*.cc")
              for i, body in re.findall(r'void Task(\d+)::Task_local::compute\(\) \{(.*?)\n\}',
                                        path.read_text(), re.S)}
    kernels, calls = [], []
    for task, nargs in tasks:
        try:
            kernel, call = lower(int(task), bodies[task], int(nargs))
        except ValueError as exc:
            raise ValueError(f"Task{task}: {exc}") from exc
        kernels.append(kernel)
        calls.append(call)
    return """// SPDX-License-Identifier: GPL-3.0-or-later
// Generated by tools/sequant_pass/v2/emit_deci.py from MSCASPT2_tasks*.cc.
// One active tile. Input and density blocks use original column-major order.
#pragma once
#include <src/util/cuda/runtime.cuh>

namespace bagel { namespace gpu { namespace deci {
namespace {
struct OpaqueOutputs { double* data[5]; };
constexpr int opaque_threads=128;
__host__ __device__ inline int opaque_blocks(int size) { return (size+opaque_threads-1)/opaque_threads; }

// ceil(2^32/n) overestimates the quotient by at most one. The dividend
// never exceeds 35^6-1. At n=1 it is zero and the wrapped reciprocal works.
__device__ inline int opaque_digit(unsigned& q,unsigned n,unsigned reciprocal) {
  unsigned hi=__umulhi(q,reciprocal);
  hi-=hi*n>q;
  const unsigned digit=q-hi*n;
  q=hi;
  return digit;
}

""" + "\n".join(kernels) + """
} // namespace

inline void accumulate_opaque(int task, int nactive, const double* input, const double* fock,
                              double* const outputs[5], cudaStream_t stream) {
  if (nactive<1 || nactive>35) throw std::invalid_argument("opaque active extent");
  const int n2=nactive*nactive, n4=n2*n2, n6=n4*n2;
  const unsigned reciprocal=~0u/unsigned(nactive)+1u;
  const OpaqueOutputs out{{outputs[0],outputs[1],outputs[2],outputs[3],outputs[4]}};
  switch (task) {
""" + "\n".join(calls) + """
    default: throw std::invalid_argument("unsupported opaque CI task");
  }
  check(cudaGetLastError());
}

} } } // bagel::gpu::deci
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare with the distributed CUDA header")
    args = parser.parse_args()
    generated = emit()
    if args.check:
        if OUT.read_text() != generated:
            raise SystemExit("stale deci_opaque.cuh")
    else:
        OUT.write_text(generated)
