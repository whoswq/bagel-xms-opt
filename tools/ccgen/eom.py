# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate the singlet EOM-EE-CCSD numerator action from the RCCSD graph.

Run python3 tools/ccgen/eom.py [--check]. The only differentiated inputs
are the two amplitudes. The orbital diagonal removed in ccsd.py is restored
by the eigensolver, not by the generated action.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from . import ccsd
else:
    import ccsd


class Setup(ccsd.Generator):
    """Use disjoint names for pack buffers in the two schedules."""

    def temp(self, layout):
        return "fixed_" + super().temp(layout)


class Directional:
    """Split forward differentiation into setup(T) and repeated action(T, R)."""

    def __init__(self):
        self.setup = Setup()
        self.action = ccsd.Generator()
        self.version = {}
        self.saved = set()
        for name in ("t1", "t2"):
            self.action.shapes["dot_" + name] = ccsd.PARAMS[name]
            self.action.defined.add("dot_" + name)

    def primal(self, tensor):
        name, labels = tensor.split()
        return self.version.get(name, name) + " " + labels

    def invariant(self, tensor):
        value = self.primal(tensor)
        name = value.split()[0]
        self.action.shapes[name] = self.setup.shapes[name]
        self.action.defined.add(name)
        self.saved.add(name)
        return value

    def write(self, dst):
        # Copy only when a product used the old value as an invariant.
        # In particular the Loo used in the singles differs from the Loo
        # used in the doubles by Fov*T1.
        name, labels = dst.split()
        current = self.primal(dst)
        if current.split()[0] in self.saved:
            self.version[name] = current.split()[0] + "_next"
            self.setup.add(self.primal(dst), current)
        return self.primal(dst)

    def add(self, dst, lhs, rhs=None, alpha=1., batch=""):
        # In the final (1 + P_ij P_ab) sum, dot_X E X and X E dot_X
        # coincide since the three factors are symmetric on compound
        # (ia,jb) indices. The same holds for U spin U. Fold the former
        # into the latter before differentiating BX/AU. Exchange of a,b
        # commutes with P_ij P_ab. Both folds save an (ov)^3 GEMM per R.
        if (dst, lhs, rhs) in (("b iakc", "x iald", "e ldkc"),
                              ("a iakc", "u iald", "spin ldkc")):
            self.setup.add(self.write(dst), self.primal(lhs), self.primal(rhs), 2*alpha, batch)
            return
        self.setup.add(self.write(dst), self.primal(lhs), self.primal(rhs) if rhs else None, alpha, batch)
        if "dot_" + lhs.split()[0] in self.action.defined:
            self.action.add("dot_" + dst, "dot_" + lhs, self.invariant(rhs) if rhs else None, alpha, batch)
        if rhs and "dot_" + rhs.split()[0] in self.action.defined:
            self.action.add("dot_" + dst, self.invariant(lhs), "dot_" + rhs, alpha, batch)

    def pointwise(self, dst, *sources, value, trace=""):
        self.setup.pointwise(self.write(dst), *map(self.primal, sources), value=value, trace=trace)
        # These are the graph's only nonlinear map and two traces. Traces
        # have constant uncontracted terms (fov or fvv).
        if value == "@0 + @1 * @2" and not trace:
            a, b, c = sources
            self.action.pointwise("dot_" + dst, "dot_" + a, "dot_" + b, self.invariant(c),
                                  self.invariant(b), "dot_" + c, value="@0 + @1 * @2 + @3 * @4")
        else:
            assert value == "@0" and trace and sources[0].split()[0] in ("fov", "fvv")
            for i in range(1, len(sources)):
                trace = trace.replace(f"@{i}", f"@{i-1}")
            self.action.pointwise("dot_" + dst, *("dot_" + s for s in sources[1:]), value="0.", trace=trace)

    def ladder(self):
        # The bare particle ladder is linear in tau. Evaluate it only
        # for dot_tau, reusing the existing cached or striped kernel.
        self.setup.ladder()
        self.action.program.append(("dot_r2", ["dot_tau"], "B.ladder(dot_r2, dot_tau);"))
        self.action.defined.add("dot_r2")

    def note(self, text):
        self.action.note(text)

    def programs(self):
        # Prune unused primal branches (e.g. BX, AU) and move permutation
        # of fixed tensors out of the Davidson loop.
        needed = self.saved.copy()
        setup, action = [], []
        for op in reversed(self.setup.program):
            dst, inputs, _ = op
            if dst in needed:
                setup.append(op)
                needed.update(inputs)
        setup.reverse()
        for op in self.action.program:
            dst, inputs, _ = op
            if dst.startswith("pack") and all(name in self.saved or name in ccsd.PARAMS for name in inputs):
                setup.append(op)
            else:
                action.append(op)
        return setup, action


def mixed_panels(dst, inputs):
    if "ovvv" in inputs:
        if dst == "z":
            return ["p", "q"]
        if dst == "dot_z":
            return ["dot_p", "dot_q"]
    return []


def singles_zeros(action):
    """Find vanishing terms for CIS directions, where R2 is identically zero."""
    zero, live = {"dot_t2"}, set()
    omit, initialize = set(), set()
    for i, (dst, inputs, op) in enumerate(action):
        if not dst:
            continue
        # A product vanishes with either factor. Keep a mixed map such
        # as dot_tau even when one of its summands vanishes.
        vanishes = all if isinstance(op, ccsd.Map) else any
        if vanishes(name in zero for name in inputs):
            omit.add(i)
            if dst not in live:
                zero.add(dst)
        else:
            if dst in zero:
                # The first nonzero product must now overwrite, not add.
                initialize.add(i)
                zero.remove(dst)
            live.add(dst)
    return omit, initialize


def compact_programs(setup, action):
    """Schedule the same graph in five oovv slots plus the output image.

    Keep only the two expensive particle-hole matrices, the dressed hole
    interaction and small intermediates. Redo permutations and linear
    combinations in the slots vacated by their previous users. In
    particular, the image is free until the final ladder overwrites it.
    """
    fixed = {op[0]: op for op in setup}
    prepare = [op for op in setup if op[0] not in ("pack1", "pack2", "pack7", "pack11", "p", "q")]
    nodes = [op for op in action if op[0]]

    def take(*names):
        chosen = [op for op in nodes if op[0] in names]
        nodes[:] = [op for op in nodes if op[0] not in names]
        assert set(names) == {op[0] for op in chosen}
        return chosen

    def combine(name, left, right, repack=None):
        # Both product-rule terms for D*T1 have the same output order.
        # Accumulate before transposing instead of keeping both packs.
        first, second = take(left, right)
        perm, add = take(name)
        assert perm[1] == [left] and add[1][0] == right
        assert perm[2].terms[0][1] == add[2].terms[0][1]
        assert second[2].endswith(f"0.0, {right});")
        yield first
        if repack:
            yield repack
        yield left, second[1], second[2].replace(f"0.0, {right});", f"1.0, {left});")
        yield name, [left, add[1][1]], ccsd.Map(perm[2].labels, perm[2].terms + add[2].terms[1:], "@0 + @1")

    def inplace(dst, lhs, rhs, repack=None):
        # Rows are independent and lhs has no further consumers.
        first, second = take(dst)
        assert first[2] == f"B.gemm('N', 'N', o*v, o*v, o*v, 1.0, {lhs}, {rhs}, 0.0, {dst});"
        yield dst, first[1], f"B.right_product({lhs}, {rhs}, pack3);"
        if repack:
            yield repack
        yield second

    # These operations are already included in the mixed-integral sweep.
    take("dot_p", "dot_q", "pack12")
    singles = [op for op in take("dot_r1") if "ovvv" not in op[1]]
    ladder, h, hole, add_h, apply_h, apply_tau, finish = take("dot_r2", "dot_h", "dot_hole")
    lvv = take("dot_lvv")
    a0, a1, add_b = take("dot_a")
    nodes.extend((a0, a1))
    z0, z1, bare, bx, au, *fock = take("dot_s")
    tau, = take("dot_tau")
    exchange, = take("dot_x")
    # Recompute U directly from T2 so that X may die after the BX product.
    _, _, u = fixed["u"]
    _, _, x = fixed["x"]
    assert u.terms[-1][1] == x.labels
    rebuild_u = "u", ["t2"], ccsd.Map(u.labels, u.terms[:-1] + x.terms, u.value)
    sigma = [
        tau, *take("dot_m"), singles[0], *take("dot_z", "pack3"), lvv[0],
        *take("dot_d"), *combine("dot_b", "pack9", "pack10"),
        *take("pack5"), *combine("dot_a", "pack6", "pack8", fixed["pack7"]),
        z0, z1, bare, add_b,
        fixed["x"], *inplace("dot_bx", "dot_b", "x", exchange), bx,
        *take("dot_u"), rebuild_u, *inplace("dot_au", "dot_a", "u"), au,
        fixed["spin"], *take("dot_f"), *lvv[1:], fixed["pack11"],
    ]
    # Preserve the two versions of dot_loo around its use in the singles.
    loo = take("dot_loo")
    sigma += loo[:3] + singles[1:] + loo[3:] + fock
    sigma += [tau, ladder, fixed["pack1"], h, fixed["pack2"], hole, add_h,
              fixed["tau"], apply_h, apply_tau, finish]
    assert not nodes
    return prepare, sigma


def compact_code(setup, action, shapes, args, maps, calls):
    """Check each destructive reuse and emit the two wide entry points."""
    prepare, sigma = compact_programs(setup, action)
    omit, initialize = singles_zeros(sigma)
    # A packed CIS vector can be supplied directly. Only R1 is present.
    tau = sigma[0][2]
    assert sigma[0][0] == "dot_tau" and tau.value == "@0 + @1 * @2 + @3 * @4"
    seed_tau = ccsd.Map(tau.labels, tau.terms[1:], "@0 * @1 + @2 * @3")
    # When reading a triangular vector, the first full ijab form is
    # needed only by the final Fock terms. Reuse dot_u's slot, which is
    # also the destination of the last elementwise tau update.
    expand, = [i for i, (dst, args_, _) in enumerate(sigma)
               if dst == "dot_s" and args_ == ["dot_t2", "lvv"]]
    assert all("dot_u" not in inputs for _, inputs, _ in sigma[expand:])
    assert [dst for dst, inputs, _ in sigma if "dot_t2" in inputs] == [
        "dot_tau", "dot_x", "dot_u", "dot_s", "dot_s", "dot_tau"]
    persistent = "a b d pack4 hole lvv f loo loo_next trace".split()
    scratch = "dot_s dot_f dot_lvv dot_loo dot_tau dot_q dot_m dot_z pack5 dot_h dot_hole".split()
    slots = persistent + scratch
    shapes = dict(shapes, trace="vv")
    result = ["namespace eom_detail {", "struct Compact {", "  std::size_t o,v;"]
    end = "0"
    for slot in slots:
        result.append(f"  std::size_t {slot} = {end};")
        end = slot + " + " + "*".join(shapes[slot])
    result += [
        f"  std::size_t end = {end};",
        "  // Allow four packed panels after dot_tau even for singleton spaces.",
        "  std::size_t ladder_end = dot_q + o*(o+1)*v*(v+1);",
        "  std::size_t words = end > ladder_end ? end : ladder_end;",
        "};", "",
    ]
    live = {}
    for ops in (prepare, sigma):
        init = ops is prepare
        aliases = {
            "dot_tau": "tau fixed_pack5 fixed_pack6 x",
            "dot_q": "q spin",
            "dot_s": "fixed_pack2 p e u",
            "dot_m": "fixed_pack1 m fixed_pack4 fixed_pack7",
            "dot_z": "z", "dot_h": "h",
        } if init else {
            "dot_tau": "pack9 pack6 x dot_x dot_u",
            "dot_q": "dot_a dot_au spin pack2 tau",
            "dot_s": "dot_p",
            "dot_r2": "dot_b dot_bx u",
            "dot_m": "pack3 pack11 pack1",
            "dot_z": "dot_d",
            "pack5": "pack7",
        }
        position = {n: slot for slot, tensors in aliases.items() for n in tensors.split()}
        for n, slot in position.items():
            assert sorted(shapes[n]) == sorted(shapes[slot])
        for slot in scratch:
            live.pop(slot, None)
        name = "compact_prepare" if init else "compact_sigma"
        signature = ("double* work, double* diag" if init else
                     "const double* r, double* sigma, double* work, bool singles_only, bool packed")
        result += [
            "template<class Backend, class Blocks>",
            f"void {name}(Backend& B, const Blocks& l, const double* t, {signature}) {{",
            "  using Index = std::size_t;",
            "  const Index o = l.o, v = l.v;",
            "  const Compact layout{o,v};",
        ]
        declared = set()
        for i, (dst, inputs, op) in enumerate(ops):
            if not init and i == expand:
                assert position["dot_x"] == position["dot_u"] == "dot_tau"
                assert live["dot_tau"] == "dot_u"
                result.append("  if (packed && !singles_only) B.unpack_r2(r, dot_tau);")
            panels = mixed_panels(dst, inputs)
            reads = [n for n in inputs if n != "ovvv"]
            if (isinstance(op, ccsd.Map) and "out[pos]" in op.value or
                    isinstance(op, str) and op.endswith(f"1.0, {dst});")):
                reads.append(dst)
            for n in reads:
                if n in args and n not in ("dot_r1", "dot_r2"):
                    continue
                slot = position.get(n, n)
                assert live.get(slot) == n, (dst, n, slot, live.get(slot))
            if isinstance(op, str) and op.startswith("B.right_product"):
                live.pop(position["pack3"], None)
                assert position[dst] == position[inputs[0]]
            else:
                # Only an elementwise map can consume an operand in place.
                for n in inputs:
                    if position.get(n, n) == position.get(dst, dst):
                        assert isinstance(op, ccsd.Map)
                        assert all(labels == op.labels for src, labels in op.terms if src == n)
            if isinstance(op, str) and op.startswith("B.ladder"):
                for slot in scratch[scratch.index("dot_q"):]:
                    live.pop(slot, None)
            for n in [dst] + panels:
                slot = position.get(n, n)
                assert init or slot not in persistent
                live[slot] = n
            for n in reads + [dst] + panels:
                if n in declared or n == "oovv":
                    continue
                slot = position.get(n, n)
                const = not init and slot in persistent
                if slot in args:
                    ptr = "l." + slot if slot in ccsd.PARAMS and slot not in ("t1", "t2") else args[slot]
                    const = not slot.startswith("dot_r")
                    if slot == "dot_t2":
                        ptr = "packed ? work + layout.dot_tau : " + ptr
                else:
                    assert slot in slots
                    ptr = "work + layout." + slot
                result.append(f"  {'const ' if const else ''}double* const {n} = {ptr};")
                declared.add(n)
            if isinstance(op, ccsd.Map):
                if op not in calls:
                    calls[op], body = op.emit(len(calls)+1, dst, "eom_detail")
                    maps.extend(body)
                op = calls[op]
            if "oovv" in inputs:
                if dst in ("m", "dot_m"):
                    assert inputs[0] == "oovv" and inputs[1] in ("t1", "dot_t1")
                    op = f"B.pair_product({inputs[1]}, {dst});"
                else:
                    assert dst == "b" and inputs == ["fixed_pack6", "q", "oovv"]
                    op = "B.pair_sum(b, fixed_pack6, q);"
            if panels:
                op = ("B.mixed_products(t1, tau, z, p, q);" if init else
                      "B.mixed_products(dot_t1, dot_tau, dot_z, dot_p, dot_q, singles_only ? nullptr : dot_r1);")
            if not init:
                if dst == "dot_tau":
                    if seed_tau not in calls:
                        calls[seed_tau], body = seed_tau.emit(len(calls)+1, dst, "eom_detail")
                        maps.extend(body)
                    result.append("  if (singles_only) " + calls[seed_tau])
                    if i == 0:
                        result.append("  else if (packed) B.unpack_tau(r, t1, dot_tau);")
                    op = "else " + op
                elif dst == "dot_r2" and inputs == ["dot_tau"]:
                    op = "if (!singles_only || !B.seed_ladder(t1, dot_t1, dot_tau, dot_r2)) " + op
                elif i in omit:
                    op = "if (!singles_only) " + op
                    if dst in ("dot_x", "dot_u"):
                        read = "B.unpack_x(r, dot_x);" if dst == "dot_x" else "B.couple_x(dot_u);"
                        result.append("  if (packed && !singles_only) " + read)
                        op = "else " + op
                elif i in initialize:
                    suffix = f"1.0, {dst});"
                    assert op.endswith(suffix)
                    op = op[:-len(suffix)] + "singles_only ? 0.0 : " + suffix
                else:
                    assert "dot_t2" not in inputs
            result.append("  " + op)
            if dst == "lvv" and "fvv" in inputs:
                result.append("  B.save_trace(lvv, fvv);")
            if dst == "dot_lvv" and "dot_p" in inputs:
                # The trace minus its disconnected correction is linear in R2.
                result.append("  if (!singles_only) B.remove_disconnected(t1, dot_t1, dot_lvv, dot_r1);")
        if init:
            result.append("  if (diag) B.map(l.x, Diagonal<Index>{o, v, l.eps, lvv, loo_next, a, diag});")
        result += ["}", ""]
    return result + ["}  // namespace eom_detail", ""]


def render():
    graph = Directional()
    ccsd.equations(graph)
    setup, action = graph.programs()
    shapes = {**graph.setup.shapes, **graph.action.shapes}
    # Dense CPU and CUDA share one slab. compact_code uses DF panels instead.
    args = {key: f"g + l.{key}" for key in ccsd.PARAMS if key not in ("r1", "r2")}
    args.update(t1="t", t2="t + l.x", dot_t1="r", dot_t2="r + l.x",
                dot_r1="sigma", dot_r2="sigma + l.x")

    # Color temporary slots over both schedules. All values from the
    # setup read by the action are live until the *next* Davidson vector.
    program = setup + action
    last = {n: i for i, (dst, inputs, _) in enumerate(program) for n in inputs + [dst]}
    fixed = {dst for dst, _, _ in setup} & {n for _, inputs, _ in action for n in inputs}
    last.update({n: len(program) for n in fixed})
    slots, offsets, free, location = [], [], defaultdict(list), {}
    for i, (dst, inputs, _) in enumerate(program):
        if not dst:
            continue
        # A striped mixed-integral sweep produces Z, P and Q together.
        # Dense paired Z can borrow the future directional P and Q panels.
        for name in [dst] + mixed_panels(dst, inputs):
            if name not in args and name not in location:
                dim = "".join(sorted(shapes[name]))
                if not free[dim]:
                    free[dim].append(len(slots))
                    offsets.append(" + ".join(f"{n}*" + "*".join(s) for s, n in Counter(slots).items()))
                    slots.append(dim)
                location[name] = free[dim].pop()
        # Keep tie order deterministic when several inputs expire here.
        for name in dict.fromkeys(inputs + [dst]):
            if name in location and last[name] == i:
                free[slots[location[name]]].append(location[name])

    # The optional dense fold borrows the entire directional tail during
    # setup, either for 3 o^3 v or for 2 o^3 v + 4 o^2 v^2 doubles.
    anchor = location["dot_tau"]
    assert all(location[n] < anchor for n in fixed)
    assert slots[anchor+1:].count("oovv") >= 4
    assert slots[anchor:].count("ooov") >= 2 and "oooo" in slots[anchor:]
    # Identify the dA, dB subgraph replaced by the precontracted W and M.
    z_pack, = [inputs[0] for dst, inputs, _ in action if dst == "dot_s" and inputs[-1] == "dot_t1"]
    start, = [i for i, (dst, _, _) in enumerate(action) if dst == "dot_d"]
    stop, = [i for i, (dst, _, _) in enumerate(action) if dst == "dot_x"]
    assert all(dst in ("", "dot_d", "dot_a", "dot_b", "dot_s") or dst.startswith("pack")
               for dst, _, _ in action[start:stop])
    omit, initialize = singles_zeros(action)
    maps, functions, calls = [], [], {}
    count = 0
    for ops, name, extra in [(setup, "eom_prepare", ""),
                             (action, "eom_sigma", "const double* r, double* sigma, ")]:
        optional = (", double* diag=nullptr, double* fold=nullptr" if ops is setup else
                    ", const double* fold=nullptr, bool singles_only=false")
        functions += [
            "template<class Backend>",
            f"void {name}(Backend& B, const Layout& l, const double* g, const double* t,",
            " " * (len(name) + 6) + extra + "double* work" + optional + ") {",
            "  using Index = int;",
            "  const std::size_t o = l.o, v = l.v;",
        ]
        if ops is action:
            functions.append("  const bool folded = fold != nullptr;")
            functions.append("  const bool seed = singles_only;")
        declared = set()
        for i, (dst, inputs, op) in enumerate(ops):
            panels = mixed_panels(dst, inputs)
            for n in inputs + [dst] + panels:
                if not n or n in declared:
                    continue
                if n in args:
                    pointer = args[n]
                else:
                    offset = offsets[location[n]]
                    pointer = "work" + (" + " + offset if offset else "")
                qualifier = "const " if (n in fixed and ops is action) or (n in args and not n.startswith("dot_r")) else ""
                functions.append(f"  {qualifier}double* const {n} = {pointer};")
                declared.add(n)
            if isinstance(op, ccsd.Map):
                count += 1
                calls[op], body = op.emit(count, dst, "eom_detail")
                op = calls[op]
                maps += body
            if ops is action:
                if panels:
                    assert dst == "dot_z"
                    functions.append("  if (paired::enabled(o,v)) paired::z(B, ovvv, dot_z, dot_p, dot_q);")
                    op = "else " + op
                elif dst == "dot_r2" and inputs == ["dot_tau"]:
                    functions.extend([
                        "  if (seed && fold_detail::seed_df(l))",
                        "    fold_detail::seed_ladder(B, l, g+l.vv, t1, dot_t1, dot_tau, dot_r2);",
                    ])
                    op = "else " + op
                elif dst == "dot_s" and inputs == [z_pack, "dot_t1"]:
                    functions.append("  if (folded) fold_detail::apply(B, o, v, dot_t1, fold, dot_s);")
                    op = "else " + op
                elif (start <= i < stop and dst) or inputs in (["dot_b", "x"], ["dot_a", "u"]):
                    op = "if (!folded) " + op
                elif dst in ("dot_bx", "dot_au") or i in initialize:
                    # The leading term was folded into W/M or is zero for a seed.
                    reset = "seed" if i in initialize else "folded"
                    suffix = f"1.0, {dst});"
                    assert op.endswith(suffix)
                    op = op[:-len(suffix)] + f"{reset} ? 0.0 : " + suffix
                if i in omit:
                    op = "if (!seed) " + op
                elif dst == "dot_s" and inputs[0] in ("dot_bx", "dot_au"):
                    # With both optimizations, neither product was evaluated.
                    op = "if (!(folded && seed)) " + op
            functions.append("  " + op)
        if ops is setup:
            assert {"lvv", "loo_next", "a"} <= fixed
            functions.append("  if (diag) B.map(l.x, eom_detail::Diagonal<Index>{Index(o), Index(v), g, lvv, loo_next, a, diag});")
            functions.extend([
                f"  if (fold) fold_detail::prepare(B, o, v, t1, d, {z_pack}, u, x, ovov, ovvv, fold,",
                f"                                 work + {offsets[anchor]});",
            ])
        functions += ["}", ""]
    compact = compact_code(setup, action, shapes, args, maps, calls)
    return "\n".join([
        "// SPDX-License-Identifier: GPL-3.0-or-later",
        "// Generated by tools/ccgen/eom.py. Edit the generator, not this file.",
        "#pragma once", "#include <src/cc/paired.h>", "#include <src/cc/eom_fold.h>",
        "", "namespace bagel { namespace cc {", "",
        "#ifdef __CUDACC__", "#define CCSD_HD __host__ __device__", "#else",
        "#define CCSD_HD", "#endif", "namespace eom_detail {", "",
        *maps,
        "// The folded particle-hole product in a supplies the T2 dressing.",
        "template<class Index> struct Diagonal {",
        "  Index o,v;",
        "  const double *eps,*lvv,*loo,*a;",
        "  double* out;",
        "  CCSD_HD void operator()(std::size_t ia) const {",
        "    const Index i=ia/v, b=ia%v;",
        "    out[ia]=eps[o+b]-eps[i]+lvv[b*v+b]-loo[i*o+i]+2.*a[ia*(o*v+1)];",
        "  }",
        "};",
        "}  // namespace eom_detail", "#undef CCSD_HD", "",
        "inline std::size_t eom_sigma_size(std::size_t o, std::size_t v) {",
        "  return " + " + ".join(f"{n}*" + "*".join(s) for s, n in Counter(slots).items()) + ";",
        "}", "",
        "// Keep work live from eom_prepare through all calls to eom_sigma.",
        "// Stacked [ia,ijab] real spatial amplitudes. Add orbital gaps separately.",
        *functions, *compact, "} }  // namespace bagel::cc", "",
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check the tracked header without modifying it")
    path = Path(__file__).resolve().parents[2] / "src/cc/eom_sigma.h"
    text = render()
    if parser.parse_args().check:
        if path.read_text() != text:
            raise SystemExit(f"Regenerate {path.name}")
    else:
        path.write_text(text)
