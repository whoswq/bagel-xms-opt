# SPDX-License-Identifier: GPL-3.0-or-later
"""Emit the FP64 RCCSD residual for the shared host/device backend.

The input is a spin-adapted factorization of Hirata et al., JCP 120, 2581
(2004), Eqs. 35–45, doi:10.1063/1.1637577. All tensors are real, row-major,
with chemists' ERIs. Jacobi orbital energies have been removed from foo/fvv.
Run python3 tools/ccgen/ccsd.py [--check] at the root of the source tree.
"""

import argparse
from collections import Counter, defaultdict
from itertools import permutations, product
from math import prod
from pathlib import Path


def equations(g):
    # A binary operation adds its result to an existing tensor. The first
    # definition always overwrites. The two "k" batches read ovvv directly.
    add = g.add
    g.note("Bare particle and dressed hole ladders")
    g.pointwise("tau ijab", "t2 ijab", "t1 ia", "t1 jb", value="@0 + @1 * @2")
    g.ladder()
    add("h lkij", "ovoo lcki", "t1 jc")
    add("hole klij", "ovov kcld", "tau ijcd")
    add("hole klij", "oooo kilj")
    add("hole klij", "h lkij")
    add("hole klij", "h klji")
    add("r2 ijab", "hole klij", "tau klab")

    # W_abcd is never formed. Contract (kd|ca) with tau first, then
    # multiply the o^3 v result by the outer t1. S accumulates one half
    # of the diagrams acted on by 1 + P(ij)P(ab).
    g.note("Singles dressing of particle ladder and mixed integrals")
    add("m kjai", "oovv kjac", "t1 ic")
    g.pointwise("r1 ia", "fov ia", "m kiak", value="@0", trace="-@1")
    add("z kjia", "tau jidc", "ovvv kdca", batch="k")
    add("z kjia", "m kjai")
    add("s ijab", "z kjia", "t1 kb", -1)

    # P, Q and D occur in several intermediates. Take traces directly
    # from P and Q instead of a second read/repacking of ovvv.
    g.note("Build both particle-hole interactions and reuse their traces")
    add("p kcai", "ovvv kcad", "t1 id")
    add("q kiac", "t1 id", "ovvv kdac", batch="k")
    g.pointwise("lvv ac", "fvv ac", "q kkac", "p kcak", value="@0", trace="2.0 * @1 - @2")
    add("d kcli", "ovov kcld", "t1 id")
    add("d kcli", "ovoo kcli")
    add("a iakc", "d kcli", "t1 la", -1)
    add("a iakc", "p kcai")
    add("s ijab", "a iajb")
    add("b iakc", "d lcki", "t1 la", -1)
    add("b iakc", "q kiac")
    add("b iakc", "oovv kiac")

    # Particle-hole block in pair order (ia,kc). X, E are exchanged T, V.
    # Let U=2T-X and K=2V-E. With A, B denoting the two full W tensors,
    # A-B/2 receives U K / 4, B receives -X E / 2. The residual then uses
    # (A-B/2) U - (B X)/2 - exchange(B X). Four o^3 v^3 products instead
    # of the eight obtained by expanding A, B and each spin term.
    g.note("Spin-coupled particle-hole products")
    add("a iakc", "ovov iakc")
    add("a iakc", "b iakc", alpha=-0.5)
    add("x iajb", "t2 ijba")
    # Fold the binary scale into the mandatory permutation. Keep all
    # four expensive products at unit alpha, with no extra pass over T2.
    add("e iajb", "ovov ibja", alpha=-0.5)
    add("b iakc", "x iald", "e ldkc")
    add("bx iajb", "b iakc", "x kcjb")
    add("s ijab", "bx iajb", alpha=-0.5)
    add("s ijab", "bx ibja", alpha=-1)
    add("u iajb", "t2 ijab", alpha=2)
    add("u iajb", "x iajb", alpha=-1)
    add("spin iajb", "ovov iajb", alpha=0.5)
    # Reread the exchange term in this fused pass to release E before BX.
    add("spin iajb", "ovov ibja", alpha=-0.25)
    add("a iakc", "u iald", "spin ldkc")
    add("au iajb", "a iakc", "u kcjb")
    add("s ijab", "au iajb")

    g.note("Dressed Fock blocks and singles residual")
    add("f kc", "spin kcld", "t1 ld", 4)
    add("f kc", "fov kc")
    add("lvv ac", "ovov ldkc", "u ldka", -1)
    add("lvv ac", "t1 ka", "f kc", -1)
    add("loo ki", "ovov kcld", "u icld")
    add("loo ki", "foo ki")
    add("loo ki", "ovoo lcki", "t1 lc", 2)
    add("loo ki", "ovoo kcli", "t1 lc", -1)
    add("r1 ia", "ovov iakc", "t1 kc", 2)
    add("r1 ia", "u iakc", "f kc")
    add("r1 ia", "u ickd", "ovvv kdca")
    add("r1 ia", "u lcka", "ovoo lcki", -1)
    add("r1 ia", "t1 ic", "lvv ac")
    add("r1 ia", "loo ki", "t1 ka", -1)
    # The term Fov * t1 in Loo cancels a cubic in the singles equation.
    add("loo ki", "f kc", "t1 ic")

    g.note("Apply the simultaneous occupied/virtual pair interchange once")
    add("s ijab", "t2 ijac", "lvv bc")
    add("s ijab", "loo ki", "t2 kjab", -1)
    add("r2 ijab", "ovov iajb")
    add("r2 ijab", "s ijab")
    add("r2 ijab", "s jiba")


PARAMS = dict(t1="ov", t2="oovv", oooo="oooo", ovoo="ovoo", ovov="ovov", oovv="oovv",
              ovvv="ovvv", fov="ov", foo="oo", fvv="vv", r1="ov", r2="oovv")


def shape(labels):
    return "".join("v" if i < "i" else "o" for i in labels)


def size(labels):
    return "*".join(sorted(shape(labels))) or "1"


def orders(labels):
    for seq in permutations(labels):
        yield "".join(seq)


def equivalent(tensor, labels):
    """Zero-cost relabellings valid for the real RHF blocks."""
    # An EOM directional derivative has the primal's pair symmetry.
    tensor = tensor.removeprefix("dot_")
    yield labels
    if tensor in ("ovov", "oooo", "t2", "tau", "x", "u", "e", "spin"):
        if tensor in ("t2", "tau"):
            yield labels[1] + labels[0] + labels[3] + labels[2]
        else:
            yield labels[2:] + labels[:2]
    if tensor in ("ovoo", "oovv", "ovvv"):
        yield labels[:2] + labels[3] + labels[2]
    if tensor == "oovv":
        yield labels[1] + labels[0] + labels[2:]
        yield labels[1] + labels[0] + labels[3] + labels[2]


def layouts(dst, lhs, rhs, batch):
    """Search free and reduced index orderings, transposes and AB vs BA.

    Lexicographically minimize packing of higher-rank, virtual-rich blocks
    first. All candidates for one binary contraction have identical FLOPs.
    """
    out = dst[1]
    for left, right in ((lhs, rhs), (rhs, lhs)):
        a = left[1].replace(batch, "")
        b = right[1].replace(batch, "")
        red = "".join(i for i in a if i in b)
        rows = "".join(i for i in a if i not in red)
        cols = "".join(i for i in b if i not in red)
        assert sorted(batch + rows + cols) == sorted(out)
        ls = set(equivalent(*left))
        rs = set(equivalent(*right))
        for m, n, k, ta, tb in product(orders(rows), orders(cols), orders(red), "NT", "NT"):
            ma = (batch if batch in left[1] else "") + (m+k if ta == "N" else k+m)
            mb = (batch if batch in right[1] else "") + (k+n if tb == "N" else n+k)
            mc = batch + m + n
            packs = [i for i, needed in ((ma, ma not in ls), (mb, mb not in rs), (mc, mc != out)) if needed]
            cost = sorted(((len(i), shape(i).count("v")) for i in packs), reverse=True)
            yield cost, (left, right, ma if ma not in ls else "", mb if mb not in rs else "",
                         mc if mc != out else "", m, n, k, ta, tb)


class Map:
    """One pointwise pass, optionally with an occupied diagonal trace."""

    def __init__(self, labels, terms, value, trace=""):
        self.labels = labels
        self.terms = terms
        self.value = value
        self.trace = trace

    def append(self, src, alpha):
        atom = f"@{len(self.terms)}"
        self.terms.append(src)
        if abs(alpha) != 1:
            atom = f"{abs(float(alpha))} * {atom}"
        self.value += (" + " if alpha > 0 else " - ") + atom

    def emit(self, index, dst, namespace="ccsd_detail"):
        # Device threads write contiguous elements. A host invocation writes
        # a row with unit stride, hoisting index division out of the hot loop.
        labels, dims = self.labels, shape(self.labels)
        tag = f"Map{index}"
        inputs = list(dict.fromkeys(name for name, _ in self.terms))
        args = ", ".join([dst] + inputs)
        total = size(labels)
        rows = size(labels[:-1])
        call = f"B.map(B.device ? {total} : {rows}, {namespace}::{tag}<Backend::device, Index>{{Index(o), Index(v), {args}}});"

        def load(name, indices):
            source = "x" + str(inputs.index(name))

            def fetch(order):
                if order == labels:
                    return f"{source}[pos]"
                offset = order[0]
                for i, dim in zip(order[1:], shape(order)[1:]):
                    offset = f"({offset}*{dim} + {i})"
                return f"{source}[{offset}]"

            # A mapped exchange read separated by v or o*v words would
            # fault across unrelated pages on every inner-loop iteration.
            # Keep the in-core schedule and choose the equivalent RHF pair
            # orientation with contiguous reads for the wide specialization.
            if indices[-1] != labels[-1]:
                for order in equivalent(name, indices):
                    if order[-1] == labels[-1]:
                        return (f"(!std::is_same<Index, int>::value ? "
                                f"{fetch(order)} : {fetch(indices)})")
            return fetch(indices)

        value, trace = self.value, self.trace
        for i, (name, indices) in enumerate(self.terms):
            token = f"@{i}"
            value = value.replace(token, load(name, indices))
            trace = trace.replace(token, load(name, indices))
        description = ", ".join(f"{n}[{s}]" for n, s in self.terms)
        lines = [
            f"// {dst}[{labels}] from {description}",
            f"template<bool Device, class Index> struct {tag} {{",
            "  Index o, v;",
            "  double* out;",
            "  const double* " + ", *".join(f"x{i}" for i in range(len(inputs))) + ";",
            "  CCSD_HD void operator()(std::size_t t) const {",
            f"    const Index row = Device ? Index(t)/{dims[-1]} : Index(t);",
        ]
        if any(indices != labels for _, indices in self.terms):
            for i, index in enumerate(labels[:-1]):
                stride = "*".join(dims[i+1:-1])
                quotient = f"row/({stride})" if stride else "row"
                lines.append(f"    const Index {index} = {quotient}" + (f" % {dims[i]};" if i else ";"))
        c, step = labels[-1], dims[-1]
        lines += [
            f"    const Index start = Device ? Index(t)%{step} : 0;",
            f"    for (Index {c} = start; {c} < (Device ? start+1 : {step}); ++{c}) {{",
            f"      const Index pos = row*{step} + {c};",
        ]
        if trace:
            lines += [
                f"      double y = {value};",
                f"      for (Index k = 0; k < o; ++k) y += {trace};",
                "      out[pos] = y;",
            ]
        else:
            lines.append(f"      out[pos] = {value};")
        return call, lines + ["    }", "  }", "};", ""]


class Generator:
    def __init__(self):
        self.shapes = PARAMS.copy()
        self.program = []
        self.defined = set(PARAMS) - {"r1", "r2"}
        self.packs = 0
        self.ops = Counter()

    def note(self, text):
        self.program.append(("", [], "// " + text))

    def ladder(self):
        self.program.append(("r2", ["tau"], "B.ladder(r2, tau);"))
        self.defined.add("r2")

    def temp(self, layout):
        self.packs += 1
        return f"pack{self.packs} {layout}"

    def operand(self, value):
        name, labels = value.split()
        assert len(set(labels)) == len(labels)
        known = self.shapes.setdefault(name, shape(labels))
        assert known == shape(labels), value
        return name, labels

    def pointwise(self, dst, *sources, value="", trace=""):
        name, labels = self.operand(dst)
        terms = [s.split() for s in sources]
        for src, indices in terms:
            assert src in self.defined and src != name
            assert shape(indices) == self.shapes[src]
            assert set(indices) <= set(labels + ("k" if trace else ""))
        self.program.append((name, [s for s, _ in terms], Map(labels, terms, value, trace)))
        self.defined.add(name)

    def add(self, dst, lhs, rhs=None, alpha=1., batch=""):
        out = self.operand(dst)
        left = self.operand(lhs)
        assert left[0] in self.defined and left[0] != out[0]
        beta = float(out[0] in self.defined)
        if not rhs:
            name, labels = out
            assert sorted(left[1]) == sorted(labels)
            # Fuse adjacent axpys and permutations sharing a destination.
            if self.program and self.program[-1][0] == name and isinstance(self.program[-1][2], Map):
                _, inputs, op = self.program[-1]
                assert op.labels == labels and not op.trace
                inputs.append(left[0])
                op.append(left, alpha)
            else:
                self.pointwise(dst, lhs, value=("out[pos] + " if beta else "") +
                               ("@0" if alpha == 1. else f"{float(alpha)} * @0"))
            return
        right = self.operand(rhs)
        assert right[0] in self.defined and right[0] != out[0]
        _, best = min(layouts(out, left, right, batch), key=lambda x: x[0])
        a, b, pa, pb, pc, m, n, k, ta, tb = best

        def packed(operand, layout):
            if not layout:
                return operand[0]
            tmp = self.temp(layout)
            self.add(tmp, " ".join(operand))
            return tmp.split()[0]

        aa, bb = packed(a, pa), packed(b, pb)
        result = self.temp(pc) if pc else dst
        name = self.operand(result)[0]
        args = f"'{ta}', '{tb}', {size(m)}, {size(n)}, {size(k)}, {float(alpha)}, {aa}, {bb}, {0. if pc else beta}, {name}"
        if batch:
            sa = size(m+k) if batch in a[1] else "0"
            sb = size(k+n) if batch in b[1] else "0"
            code = f"B.batch({args}, {size(batch)}, {sa}, {sb});"
        else:
            code = f"B.gemm({args});"
        self.program.append((name, [aa, bb], code))
        self.ops[size(m+n+k+batch)] += 2
        self.defined.add(name)
        if pc:
            self.add(dst, result)

    def render(self):
        # Color closed live ranges, including pack buffers. A slot is reusable
        # only in a later operation, never while a kernel reads that slot.
        last = {name: i for i, (dst, src, _) in enumerate(self.program) for name in src + [dst]}
        # In the external-memory plan P and Q are produced together with
        # Z. Extend both lifetimes to Z's definition before assigning slots.
        # This also prevents them from aliasing tau or an earlier producer.
        dense_pack, = [src[0] for dst, src, _ in self.program if dst == "r1" and "ovvv" in src]
        # Replace two exact runs of short vector operations in the dense
        # CUDA backend. Keep the original program as the reference path.
        def match(ops):
            start, = [i for i, (dst, src, _) in enumerate(self.program) if (dst, src) == ops[0]]
            assert [(dst, src) for dst, src, _ in self.program[start:start+len(ops)]] == ops
            return start, start+len(ops)-1

        foo_pack, = [src[0] for dst, src, _ in self.program
                     if dst == "loo" and len(src) == 2 and src[0].startswith("pack")]
        f0, f1 = match([("f", ["spin", "t1"]), ("f", ["fov"])])
        v_pack, = [src[0] for dst, src, _ in self.program if dst == "hole" and "tau" in src]
        h0, h1 = match([(v_pack, ["ovov"]), ("hole", [v_pack, "tau"]),
                        ("hole", ["oooo", "h", "h"]), ("r2", ["hole", "tau"])])
        r0, r1 = match([("loo", ["foo"]), ("loo", ["ovoo", "t1"]),
                        (foo_pack, ["ovoo"]), ("loo", [foo_pack, "t1"]),
                        ("r1", ["ovov", "t1"]), ("r1", ["u", "f"])])
        active, free, slots = {}, defaultdict(list), []
        code = []
        maps = ["#ifdef __CUDACC__", "#define CCSD_HD __host__ __device__", "#else",
                "#define CCSD_HD", "#endif", "namespace ccsd_detail {", ""]
        self.calls = Counter()
        for i, (dst, src, line) in enumerate(self.program):
            if not dst:
                code += ["", "  " + line]
                continue
            for result in ([dst, "p", "q"] if dst == "z" and "ovvv" in src else [dst]):
                if result not in active and result not in PARAMS:
                    dim = "".join(sorted(self.shapes[result]))
                    if not free[dim]:
                        free[dim].append(len(slots))
                        slots.append(dim)
                    active[result] = free[dim].pop()
                    code.append(f"  double* const {result} = slot{active[result]};")
            if isinstance(line, Map):
                self.calls["map"] += 1
                line, body = line.emit(self.calls["map"], dst)
                maps += body
            else:
                self.calls[line.split("(")[0][2:]] += 1
            if dst == "r2" and src == ["tau"]:
                # The wide ladder borrows the remainder of the arena.
                assert active == {"tau": 0}
            if i == h0:
                hole_anchor = len(code)
            if i == h0+1:
                decl = code.pop()
                assert decl.startswith("  double* const hole = ")
                code[hole_anchor:hole_anchor] = [
                    decl, "  if (paired_dense) {",
                    f"    if constexpr (!Wide) paired::hole(B, oooo, ovov, h, r2, {v_pack}, hole);",
                    "  } else {"]
            if dst == "z" and "ovvv" in src:
                # Tensors above the last live slot can hold temporary
                # integral panels during this call, including P and Q.
                mixed_end = 1 + max(active.values())
                code.append("  if constexpr (Wide) B.mixed(t1, tau, z, p, q, r1);")
                code.append("  else if constexpr (Backend::device) B.contract_z(tau, ovvv, z, p, q, paired_dense);")
                code.append("  else if (paired_dense) {")
                code.append("    paired::z(B, ovvv, z, p, q);")
                code.append("  }")
                line = "else " + line
            elif "ovvv" in src or dst == dense_pack:
                # Only the direct dense singles contraction needs packed U.
                if dst == dense_pack:
                    assert src == ["u"]
                line = "if constexpr (!Wide) " + line
            if i == f0:
                code += ["  const bool short_rows = !Wide && Backend::device && o*v <= 1024 && o <= 64;",
                         "  if (short_rows) {",
                         "    if constexpr (!Wide && Backend::device) B.short_f(spin, t1, fov, f);",
                         "  } else {"]
            elif i == r0:
                code += ["  if (short_rows) {",
                         "    if constexpr (!Wide && Backend::device) B.short_r(ovoo, ovov, foo, t1, u, f, loo, r1);",
                         "  } else {"]
            if h0 <= i <= h1 or f0 <= i <= f1 or r0 <= i <= r1:
                if i > r0 and dst == foo_pack:
                    assert code[-1].startswith("  double* const " + foo_pack)
                    code[-1] = "  " + code[-1]
                code.append("    " + line)
            else:
                code.append("  " + line)
            if i in (h1, f1, r1):
                code.append("  }")
            for name in src + [dst]:
                if name in active and last[name] == i:
                    slot = active.pop(name)
                    free[slots[slot]].append(slot)
        header = [
            "// SPDX-License-Identifier: GPL-3.0-or-later",
            "// Generated by tools/ccgen/ccsd.py. Edit the generator, not this file.",
            "#pragma once", "#include <cstddef>", "#include <type_traits>", "#include <src/cc/paired.h>",
            "", "namespace bagel { namespace cc {", "",
            *maps, "}  // namespace ccsd_detail", "#undef CCSD_HD", "",
            "inline std::size_t residual_size(std::size_t o, std::size_t v) {",
            "  return " + " + ".join(f"{n}*" + "*".join(s) for s, n in Counter(slots).items()) + ";",
            "}", "",
            "// Unused tail of the residual arena during B.mixed().",
            "inline std::size_t residual_mixed_tail(std::size_t o, std::size_t v) {",
            "  return " + (" + ".join("*".join(s) for s in slots[mixed_end:]) or "0") + ";",
            "}", "",
            "// Real chemists' ERIs. Row-major t1[ia], t2[ijab] and all integral blocks.",
            "// Supply foo, fvv minus the orbital energies on their diagonals.",
            "// Outputs still require division by Jacobi denominators.",
            "template<class Backend, bool Wide = false, bool Local32 = false>",
            "void residual(Backend& B, std::size_t o, std::size_t v,",
            "              const double* t1, const double* t2, const double* oooo,",
            "              const double* ovoo, const double* ovov, const double* oovv,",
            "              const double* ovvv, const double* fov, const double* foo,",
            "              const double* fvv, double* r1, double* r2, double* work) {",
            "  // Unsigned local offsets retain the wide pair orientation.",
            "  using Local = typename std::conditional<Local32, unsigned, std::size_t>::type;",
            "  using Index = typename std::conditional<Wide, Local, int>::type;",
            "  const bool paired_dense = !Wide && paired::enabled(o,v);",
            "  double* const slot0 = work;",
        ]
        for i, dim in enumerate(slots[:-1]):
            header.append(f"  double* const slot{i+1} = slot{i} + {'*'.join(dim)};")
        return "\n".join(header + code + ["}", "", "} }  // namespace bagel::cc", ""])


def contraction_cost(gen, o, v):
    """Real GEMMs per dense step. Each multiply-add counts as two FLOPs."""
    dims = {"o": o, "v": v}
    x, h, p = o*v, o*(o+1)//2, v*(v+1)//2
    particle = 4*h*p*p
    baseline = particle + sum(n*prod(dims[i] for i in key.split("*")) for key, n in gen.ops.items())
    hole, z = 4*o**4*v**2, 2*x**3
    paired_hole, paired_z = 8*h*h*p, 4*h*p*x
    return dict(reference=baseline, particle=particle, hole=hole, z=z,
                paired_hole=paired_hole, paired_z=paired_z,
                with_hole=baseline-hole+paired_hole,
                with_both=baseline-hole-z+paired_hole+paired_z)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check the tracked header without updating it")
    parser.add_argument("--cost", nargs=2, type=int, metavar=("O", "V"),
                        help="count GEMM FLOPs for each dense equation variant without writing the header")
    args = parser.parse_args()
    gen = Generator()
    equations(gen)
    path = Path(__file__).resolve().parents[2] / "src/cc/ccsd.h"
    text = gen.render()
    if args.check:
        if path.read_text() != text:
            raise SystemExit(f"Regenerate {path.name}")
    elif not args.cost:
        path.write_text(text)
    if args.cost:
        if min(args.cost) < 1:
            parser.error("orbital counts must be positive")
        print("CC_GEMM_FLOPS", *(f"{k}={n}" for k, n in contraction_cost(gen, *args.cost).items()))
    else:
        print("Reference operations", dict(gen.calls))
        print("Reference GEMM FLOPs excluding bare particle ladder", " + ".join(f"{n}*{s}" for s, n in gen.ops.items()))


if __name__ == "__main__":
    main()
