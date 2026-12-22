"""Generate and audit XMS E+F(S1)+full NAC(0,1) pairs using the response run layout."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations
import json
import math
from pathlib import Path
import re
import sys
from statistics import median

from audit import VECTOR_TOL, fields
from tools.gpu.bench.accuracy import LEVELS, energy as compare_energy, vectors as compare_vectors

ROOT = Path(__file__).resolve().parents[5]
EXAMPLES = {"01": "01_single_point_efn_det.json", "02": "02_large_cas_efn_native_csf.json"}
STABLE = ROOT / "tools/gpu/research/casscf/stable"


def load(path):
    spec = spec_from_file_location(path.stem, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# stable/settings.py imports tools/gpu/benchmark.py. inputs.py uses a different benchmark.
saved_path = sys.path.copy()
previous = sys.modules.pop("benchmark", None)
try:
    settings = load(STABLE / "settings.py")
finally:
    sys.path[:] = saved_path
    sys.modules.pop("benchmark", None)
    if previous is not None:
        sys.modules["benchmark"] = previous

# This driver compares the same analytic derivatives on two backends. A
# GPU-only CASSCF benchmark has no CPU measurement to pair with.
PAIRED = tuple(name for name, profile in settings.CASES.items() if not profile.gpu_only)
CASES = (*EXAMPLES, *sorted(PAIRED))
MODES = ("cpu", "auto", "audit")
TARGETS = ("force 1 1", "nacme 0 1")


def example(case):
    return json.loads((ROOT / "examples/xms_opt" / EXAMPLES[case]).read_text())["bagel"]


def stable(case, pt=None):
    mol, hf, guess, cas = settings.template(case)["bagel"]
    mol.pop("gpu")  # Historical host RHF pairs.
    core = settings.SUITE["cases"][case]["electrons"] - guess["nelec"]
    if pt is None:  # Reproduce historical diagnostic input decks.
        forces = example("01")[-1]
        template = forces["method"][0]
        smith_opt, smith = template["smith_opt"], template["smith"]
        smith["thresh"] = settings.SUITE["methods"]["xms-caspt2"]["smith"]["thresh"]
    else:
        config = settings.SUITE["derivatives"]
        forces = dict(title="forces", export=True, grads=[dict(config[t]) for t in ("gradient", "nac")])
        smith = dict(pt)
        del smith["title"]
        smith_opt = dict(smith.pop("smith_opt"))
    cas.update(title="caspt2", nclosed=core // 2, nact=guess["nact"], zthresh=settings.SUITE["derivatives"]["zthresh"],
               smith_opt=smith_opt, smith=smith)
    forces["method"] = [cas]
    return [mol, hf, guess, forces]


def job(case, mode, tables=Path("."), *, min_flops=None, df=False, cas_gpu=False,
        csf_audit=False, resident=False, compensated_df=False, pt=None):
    if case not in CASES or mode not in MODES:
        raise ValueError("Unknown case or mode")
    blocks = example(case) if case in EXAMPLES else stable(case, pt)
    forces = blocks[-1]
    method = forces["method"][0]
    forces["response_diagnostics"] = True
    if case in EXAMPLES:
        method["report_scf"] = True  # implicit reference RHF
    elif compensated_df:
        blocks[1]["compensated_df"] = True  # stable/settings.py CPU template
    if method.get("ci_basis") == "csf":
        method["csf_table"] = str(tables / method["csf_table"])
        if csf_audit:
            method["csf_audit"] = True
    device = mode != "cpu"
    gpu = dict(enabled=cas_gpu and device, response=device, response_verify=mode == "audit")
    if device and min_flops is not None:
        gpu["response_min_flops"] = min_flops
    method["casscf_opt"]["gpu"] = gpu
    sm = method["smith_opt"]
    sm["caspt2_iter_profile"] = True
    if device and df:
        sm["gpu_df"] = True
    if device and resident:
        sm.update(gpu_subspace=True, gpu_residual=True)
    if device and (df or resident) and mode == "audit":
        sm["gpu_verify"] = True
    return {"bagel": blocks}


def solver_coverage(text, roots, pt, pt_tol, options, check):
    # A run can accept only some states or right-hand sides. Verification
    # failures must still count if a subsequent host solve succeeds.
    tags = set(re.findall(r"^\s*CASPT2_GPU_(\w+) ", text, re.M))
    records = {tag: fields(text, "CASPT2_GPU_" + tag)
               for tag in sorted(tags - {"WHITE", "FOCK", "K2EXT"})}
    verify = options["gpu_verify"]
    grams = records.get("RDM", [])
    if options["gpu_rdm"]:
        # The batch planner may split one bra into several ket panels.
        check({g["bra"] for g in grams} == set(range(roots)), "RDM coverage")
        for g in grams:
            active = g["backend"] == "cuda"
            check((active and g["reason"] == "none" and g["tile"] > 0
                   and (not verify or g["checked"] == g["panels"] > 0))
                  or (g["backend"] == "cpu" and g["reason"] in ("small", "budget")), "RDM dispatch")
    else:
        check(not grams, "unexpected RDM dispatch")
    for tag, rows in records.items():
        for row in rows:
            check(row.get("failed", 0) == 0 and 0 <= row.get("abs_fallback", 0)
                  <= row.get("checked", 0), "SMITH check " + tag)
            if verify and row.get("reason", "none") == "none":
                # The resident solver audits all seven retained sectors.
                # Subspace checks add three projections and two norms to
                # the three updated vectors per sector for every step.
                if tag in ("RESIDUAL", "SUBSPACE") and row["steps"] > 0:
                    expected = 7 if tag == "RESIDUAL" else 3 + 2 + 3 * 7
                    check(row.get("checked") == expected * row["steps"], "missing checks " + tag)
                if tag == "DENOM" and row["solved"]:
                    check(row.get("checked") == 2 * row["solved"], "missing checks " + tag)
    requested = options["gpu_residual"]
    check(options["gpu_subspace"] == requested, "resident options")
    # The first phase reports one amplitude count per state. gpu_steps
    # alone can also refer to a device subspace with host residuals.
    first = text.split("CASPT2_ENERGY_FULLPREC", 1)[0].split("SS-SR mixed lambda source", 1)[0]
    active = {(r["state"], r["steps"]) for r in fields(first, "CASPT2_GPU_RESIDUAL")
              if r.get("phase") != "lambda" and r["steps"] > 0 and r["reason"] == "none"}
    if verify:
        for row in records.get("SCHUR", []):
            if any(s == row["state"] for s, _ in active):
                check(row.get("checked") == 8, "missing checks SCHUR")
    amplitudes = sorted(x["state"] for x in pt if x.get("gpu_steps", 0) == x["iters"]
                        and (x["state"], x["iters"]) in active)
    candidates = records.get("LAMBDA", [])
    accepted = []
    for row in candidates:
        check(0 <= row["state"] < roots and row["target"] in (0, 1) and
              row["accepted"] in (0, 1), "lambda label")
        if row["accepted"]:
            check(row["steps"] > 0 and 0 <= row["residual"] < row["threshold"] <= pt_tol,
                  "device lambda residual")
            accepted.append((row["state"], row["target"]))
    check(len(set(accepted)) == len(accepted), "duplicate device lambda")
    if not requested:
        check(not candidates and not active and not any(x.get("gpu_steps", 0) for x in pt),
              "unexpected resident solver")
    # A failed preflight can also leave no LAMBDA line. Count the host
    # right-hand sides from the solver's spectator and zero-step totals.
    summary = re.search(r"lambda_batch solved K=2 .*?spectators=(\d+), krylov_zero=(\d+)", text)
    skipped = sum(map(int, summary.groups())) if summary else None
    on_host = 2 * roots - skipped - len(accepted) if skipped is not None else None
    check(on_host is None or on_host >= 0, "lambda coverage")
    attempted = {(r["state"], r["target"]) for r in candidates}
    return records, dict(requested=requested, amplitude_states=amplitudes,
                         amplitude_fallback=sorted(set(range(roots)) - set(amplitudes)) if requested else [],
                         lambda_accepted=sorted(accepted), lambda_fallback=sorted(attempted - set(accepted)),
                         lambda_skipped=skipped, lambda_host=on_host,
                         lambda_unattempted=2 * roots - len(attempted) if requested else 0)


def sequential_lambda(text, roots, pt_tol, check):
    """Check both completed orthogonal solves after a batch fallback.

    Legacy logs print errors to seven decimals. The actual stopping check
    is inside print_iteration(!converged), which reports any failed root.
    """
    solves = {}
    for name, trace, steps in re.findall(
            r"SS-SR mixed lambda source \((diag|offdiag)\).*?# +aibj .*?Etot +error +time(.*?)"
            r"CASPT2_ITER_PROFILE iters=(\d+) [^\n]+\nCASPT2_ITER_DETAIL tag=lambda_ortho .*?"
            r"CASPT2_PHASE_PROFILE tag=lambda_ortho .*?- CASPT2 lambda equation\s+[\d.]+", text, re.S):
        states = []
        for line in trace.splitlines():
            cells = line.split()
            if not cells or not cells[0].isdigit():
                continue
            if int(cells[0]) == 0:
                states.append([])
            if not states or len(cells) not in (3, 12) or int(cells[0]) != len(states[-1]):
                check(False, "invalid lambda trace")
                break
            check(all(math.isfinite(float(x)) for x in cells[1:]), "nonfinite lambda trace")
            states[-1].append(float(cells[-2]))
        check(len(states) == roots and all(s and 0 <= s[-1] < pt_tol for s in states)
              and int(steps) <= sum(map(len, states)), "lambda states " + name)
        solves[name] = dict(iterations=int(steps), residuals_printed=states)
    check(sorted(solves) == ["diag", "offdiag"], "sequential lambda incomplete")
    return solves


def lambda_diagnostics(text, roots, pt_tol, check, coverage=None):
    """Account for each state separately for each sequential right-hand side."""
    states = fields(text, "CASPT2_LAMBDA_STATE")
    skips = fields(text, "CASPT2_LAMBDA_SKIP")
    if not (states or skips):
        return states, skips  # Legacy prints only the iteration trace.
    parts = re.split(r"SS-SR mixed lambda source \((diag|offdiag)\)", text)
    check(sorted(parts[1::2]) == ["diag", "offdiag"] and "CASPT2_LAMBDA_" not in parts[0],
          "lambda source labels")
    attempted, accepted = set(), set()
    for name, part in zip(parts[1::2], parts[2::2]):
        solved = fields(part, "CASPT2_LAMBDA_STATE")
        rows = solved + fields(part, "CASPT2_LAMBDA_SKIP")
        check(sorted(r["state"] for r in rows) == list(range(roots)), "lambda coverage " + name)
        # A subspace-only solve can have gpu_steps == iters. Require the
        # matching residual in this source block, never a previous batch.
        target = 0 if name == "diag" else 1
        residuals = fields(part, "CASPT2_GPU_RESIDUAL")
        attempted.update((r["state"], target) for r in residuals)
        active = {(r["state"], r["steps"]) for r in residuals
                  if r.get("target", target) == target and r["reason"] == "none"
                  and r["steps"] > 0 and not r.get("failed", 0)}
        accepted.update((s["state"], target) for s in solved
                        if s.get("gpu_steps", 0) == s.get("iters") and (s["state"], s["iters"]) in active
                        and s["converged"] == 1 and 0 <= s["residual"] <= pt_tol)
    check(all(r["converged"] == 1 and 0 <= r["residual"] <= pt_tol for r in states),
          "sequential lambda residual")
    bounds = {"spectator": 0., "source": 1.e-15, "schur_source": 1.e-15}
    check(all(r["reason"] in bounds and r["source_rms_bound"] == bounds[r["reason"]] < pt_tol
              for r in skips), "lambda source test")
    if coverage is not None:
        requested = coverage["requested"]
        check(requested or not (attempted or any(s.get("gpu_steps", 0) for s in states)),
              "unexpected sequential device lambda")
        coverage.update(lambda_accepted=sorted(accepted), lambda_fallback=sorted(attempted - accepted),
                        lambda_skipped=len(skips), lambda_host=len(states)-len(accepted),
                        lambda_unattempted=2*roots-len(attempted) if requested else 0)
    return states, skips


def parse(path, *, include_preparation=False):
    rc, start, stop = map(int, (path / "sample").read_text().split())
    text = (path / "run.log").read_text(errors="replace")
    blocks = json.loads((path / "input.json").read_text())["bagel"]
    sequence = [b["title"] for b in blocks]
    if sequence not in (["molecule", "hf", "active_guess", "forces"],
                        ["molecule", "forces"], ["load_ref", "forces"]) or len(blocks[-1]["method"]) != 1:
        raise ValueError("unexpected XMS job sequence")
    method = blocks[-1]["method"][0]
    roots = method["nstate"]
    archived = blocks[0]["title"] == "load_ref"
    preparation, ref_text = blocks, text
    if archived:
        stem = path / blocks[0]["file"]
        preparation = json.loads((stem.parent / "prepare.json").read_text())["bagel"]
        ref_text = (stem.parent / "prepare.log").read_text(errors="replace")
    atoms = len(preparation[0]["geometry"])
    native = method.get("ci_basis") == "csf"
    opt = method["casscf_opt"].pop("gpu")
    sm = method["smith_opt"]
    flags = ("gpu_df", "gpu_verify", "gpu_residual", "gpu_subspace", "gpu_rdm", "reuse_df")
    dispatch = {key: sm.pop(key, False) for key in flags}
    dispatch["gpu"] = opt
    rhf_gpu = None
    if not archived:
        rhf_gpu = blocks[0].pop("gpu", None)
        dispatch["rhf_gpu"] = rhf_gpu
        if sequence[1] == "hf":
            dispatch["compensated_df"] = blocks[1].pop("compensated_df", False)
    mode = path.name.rsplit("-", 1)[1].split(".")[0]
    errors = []

    def check(ok, reason):
        if not ok:
            errors.append(reason)

    check(rc == 0 and stop > start, "process or clock")
    check(mode in MODES and all(isinstance(dispatch[k], bool) for k in flags)
          and isinstance(dispatch.get("compensated_df", False), bool)
          and all(isinstance(opt.get(k, False), bool) for k in ("enabled", "response", "response_verify")),
          "dispatch options")
    device_hf = fields(text, "CUDA DF-RHF")
    resident_hf = fields(text, "CUDA_RESIDENT_SCF")
    if rhf_gpu is not None:
        check(isinstance(rhf_gpu, dict) and rhf_gpu.get("enabled") is True and sequence[1] == "hf"
              and not dispatch["compensated_df"] and mode != "cpu" and len(device_hf) == 1
              and device_hf[0]["device"] == rhf_gpu.get("device", 0)
              and (not rhf_gpu.get("resident_scf") or len(resident_hf) == 1)
              and "CPU RHF compensated DF reference" not in text, "GPU RHF dispatch")
    else:
        check(not device_hf and not resident_hf, "unexpected GPU RHF")
    if archived:
        check(method.get("algorithm") == "noopt" and
              preparation[-1] == dict(title="save_ref", file=stem.name) and
              stem.with_suffix(".archive").stat().st_size > 0 and
              "SCF iteration converged." in ref_text and
              not any(tag in ref_text for tag in ("ERROR:", "EXCEPTION", "Convergence not reached",
                                                   "Max iteration reached")), "archive preparation")
    check(not any(tag in text for tag in ("ERROR:", "EXCEPTION", "Convergence not reached",
                                           "Max iteration reached")), "solver failure")
    check(roots > 1 and method["title"] == "caspt2" and
          all(method["smith"][k] for k in ("ms", "xms", "sssr")) and
          all(grad["ciderivative"] for grad in blocks[-1]["grads"]), "XMS input")
    check("The gradients will be computed analytically." in text and
          text.count("NACME convention: <target|d/dR target2> (nacmtype full)") == 1, "analytic mode")
    hf = fields(ref_text, "RHF_RESULT")
    hf_opt = preparation[1] if preparation[1]["title"] == "hf" else method
    check(len(hf) == 1 and math.isfinite(hf[0]["energy"]) and
          0 <= hf[0]["residual"] < hf_opt.get("thresh_scf", hf_opt["thresh"]), "RHF")

    # CASSCF macro energies are printed to eight places. Keep the last attempt
    # per macro index in case the optimizer did an exact-final verification.
    cas = ref_text.split("=== CASSCF iteration")[-1]
    trace = cas.split("Second-order optimization converged.")[0]
    rows = re.findall(r"^\s*(\d+)\s+(\d+)\s+(-[\d.]+)\s+([\d.eE+-]+)\s+[\d.]+\s*$", trace, re.M)
    macro = {}
    for step, state, value, rms in rows:
        macro.setdefault(int(step), {})[int(state)] = float(value)
    orbital = float(rows[-roots][3]) if len(rows) >= roots else None
    check("Second-order optimization converged." in cas and orbital is not None and
          0 <= orbital <= method["thresh"] and all(sorted(x) == list(range(roots))
          and all(map(math.isfinite, x.values())) for x in macro.values()), "CASSCF")
    ci_tol = method.get("thresh_fci", method["thresh"])
    if native:
        ci = fields(text, "NATIVE_CSF_FCI_DONE")[-1:]
        check(ci and ci[0]["roots"] == roots and 0 <= ci[0]["true_max_rms"] <=
              ci[0]["threshold"] <= ci_tol, "native CSF")
        if archived:
            saved = fields(cas, "NATIVE_CSF_FCI_DONE")[-1:]
            check(saved and saved[0]["roots"] == roots and 0 <= saved[0]["true_max_rms"] <=
                  saved[0]["threshold"] <= ci_tol, "archive CSF")
    else:
        final = cas.split("=== FCI iteration ===")[-1]
        ci = [dict(state=int(i), rms=float(x)) for i, x in re.findall(
            r"^\s*\d+\s+(\d+)\s+\*\s+[-\d.]+\s+([\d.eE+-]+)\s+[\d.]+\s*$", final, re.M)[-roots:]]
        check([x["state"] for x in ci] == list(range(roots)) and
              all(0 <= x["rms"] <= ci_tol for x in ci), "determinant CI")

    pt = fields(text, "CASPT2_STATE")
    pt_tol = method["smith"].get("thresh", 1.e-8)
    check("XMS-CASPT2 rotation matrix" in text and "SS-SR internal contraction" in text, "XMS")
    check(sorted(x["state"] for x in pt) == list(range(roots)) and all(
        x["converged"] == 1 and 0 <= x["residual"] <= pt_tol
        for x in pt), "PT amplitudes")
    batch = re.findall(r"lambda_batch solved K=2 targets \((\d+) states, .*?op_calls=(\d+).*?\) in ([\d.]+) s", text)
    hits = re.findall(r"lambda_batch cache hit for target=\((\d+),(\d+)\)", text)
    sequential = {}
    if batch or hits:
        check(len(batch) == 1 and int(batch[0][0]) == roots and
              sorted(sorted(map(int, p)) for p in hits) == [[0, 1], [1, 1]], "lambda batch")
    else:
        sequential = sequential_lambda(text, roots, pt_tol, check)
    z = fields(text, "Z_NATIVE_RESIDUAL" if native else "Z_STOP")
    exact = fields(text, "Z_NATIVE_DETERMINANT_AUDIT" if native else "Z_TRUE_RESIDUAL")

    def converged(row):
        a, b = row["orbital_rms"], row["scaled_ci_rms"]
        return (row.get("converged", 1) == 1 and 0 < row["threshold"] <= method["zthresh"]
                and min(a, b) >= 0 and a + b <= row["threshold"])

    check(len(z) == 2 and all(map(converged, z)), "Z solve")
    recycle_z = fields(text, "Z_NATIVE_RECYCLE_AUDIT")
    if recycle_z:
        check(native and all(row.get("converged") == 1 and converged(row) for row in recycle_z),
              "recycled Z residual")
    host_z = fields(text, "Z_NATIVE_HOST_RESIDUAL")
    if host_z or (native and mode == "audit"):
        check(native and opt["response"] and len(host_z) == 2 and all(map(converged, host_z)),
              "native host residual")
    if not native or method.get("csf_audit") or exact:
        check(len(exact) == 2 and all(map(converged, exact)), "determinant Z residual")

    stages = fields(text, "CAS_RESPONSE_STAGE")
    response = fields(text, "CAS_RESPONSE")
    check(opt["response"] == (mode != "cpu") and opt.get("response_verify", False) ==
          (mode == "audit"), "response mode")
    cuda_ci = fields(text, "CUDA_CI")
    if opt["enabled"]:
        check(not archived and "CUDA_CASSCF FP64" in text, "CASSCF dispatch")
        if native:
            check(len(cuda_ci) == 1 and cuda_ci[0]["states"] == roots and cuda_ci[0]["solves"] > 0
                  and "using host CI" not in text, "GPU CI dispatch")
    else:
        check("CUDA_CASSCF " not in text and not cuda_ci, "unexpected GPU CASSCF")
    if opt["response"]:
        check(len(response) == 1 and response[0].get("backend") == "cuda" and
              response[0].get("reason") == "ok" and response[0].get("errors") == 0 and
              stages and all(s["calls"] > 0 and s["failed"] == 0 for s in stages), "device response")
        if opt.get("response_verify"):
            check(stages and all(s["checked"] == s["calls"] for s in stages), "operator checks")
    else:
        check(not response and not stages and not opt["enabled"] and not any(dispatch[k] for k in flags)
              and "CASPT2_GPU_" not in text, "host path")
    if dispatch["gpu_residual"] or dispatch["gpu_df"] or dispatch["gpu_rdm"]:
        check(dispatch["gpu_verify"] == (mode == "audit"), "SMITH audit mode")
    resident, coverage = solver_coverage(text, roots, pt, pt_tol, dispatch, check)
    if sequential:
        coverage["lambda_discarded"] = coverage["lambda_accepted"]
        coverage["lambda_accepted"] = []
    lambda_states, lambda_skips = lambda_diagnostics(text, roots, pt_tol, check, coverage if sequential else None)
    if lambda_states or lambda_skips:
        check(bool(sequential), "unexpected sequential lambda")
    transform = {tag: fields(text, "CASPT2_GPU_" + tag) for tag in ("WHITE", "FOCK", "K2EXT")}
    for tag, rows in transform.items():
        check(all(x["failed"] == 0 for x in rows), "SMITH check " + tag)
    if dispatch["gpu_df"] or dispatch["reuse_df"]:
        for tag in ("FOCK", "K2EXT"):
            rows = transform[tag]
            check(len(rows) == 1 and rows[0]["backend"] == "cuda", "SMITH " + tag)
        if dispatch["reuse_df"]:
            check(opt["enabled"] and all(row.get("source") == "casscf" for row in transform["FOCK"]),
                  "SMITH DF handoff")
        if mode == "audit":
            for tag, rows in transform.items():
                if tag == "WHITE" and dispatch["reuse_df"] and not rows:
                    continue  # A handed-off tensor has already been whitened.
                check(rows and all(x["checked"] > 0 and x["failed"] == 0 for x in rows), "check " + tag)

    def spectrum(tag):
        return [list(map(float, line.split())) for line in re.findall("^" + tag + " (.+)$", text, re.M)]

    reference = spectrum("CAS_REFERENCE")
    if reference:  # not emitted by the older response binary
        check(len(reference) == 1 and len(reference[0]) == roots and
              all(map(math.isfinite, reference[0])), "CAS reference")
    energies = spectrum("CAS_SPECTRUM")
    check(len(energies) == 2 and energies[0] == energies[1] and len(energies[0]) == roots and
          all(map(math.isfinite, energies[0])), "spectrum")
    printed = fields(text, "CASPT2_ENERGY_FULLPREC")
    if printed:
        check([x["state"] for x in printed] == list(range(roots)) and energies
              and [x["E"] for x in printed] == energies[0], "XMS state order")
    values = re.findall(r"^CAS_DERIVATIVE (\w+ \d+ \d+) (.+)$", text, re.M)
    vectors = [list(map(float, raw.split())) for _, raw in values]
    check(tuple(name for name, _ in values) == TARGETS and atoms > 0 and
          all(len(v) == 3 * atoms and all(map(math.isfinite, v)) for v in vectors), "vectors")
    timers = {}
    for key, val in re.findall(r"^\s*[-*o]\s+([A-Za-z][^=\n]+?)\s{2,}(\d+\.\d+)\s*$", text, re.M):
        timers.setdefault(key, []).append(float(val))
    if batch:
        timers["lambda_batch"] = [float(batch[0][2])]
    steps = re.search(r"\[CASOPT_PROF\] macros=(\d+) micros=(\d+)", ref_text)
    if include_preparation:
        # standard_report has checked both jobs against their full templates.
        # Join only the chemistry inputs, never add preparation to the clock.
        if not archived or mode != "cpu":
            raise ValueError("expected a prepared CPU reference")
        check("CPU RHF compensated DF reference" in ref_text and "CUDA_CASSCF " not in ref_text and
              "CUDA DF-RHF" not in ref_text and
              len(re.findall(r"using [1-9]\d* threads per process", ref_text)) == 1,
              "CPU preparation backend or threads")
        blocks = preparation[:3] + blocks[-1:]
        dispatch["compensated_df"] = blocks[1].pop("compensated_df", False)
        del method["algorithm"], sm["rma_scratch"]
    return dict(errors=errors, rc=rc, wall_s=(stop - start) * 1.e-9, timers_s=timers,
                thread_counts=re.findall(r"using (\d+) threads per process", text),
                native_recycle_checks=recycle_z,
                dispatch=dispatch, physical_input=blocks, rhf=hf, ci=ci, orbital_printed=orbital,
                macros=int(steps[1]) if steps else len(macro), micros=int(steps[2]) if steps else None,
                shared_reference=archived and not include_preparation, lambda_skips=lambda_skips,
                macro_printed={} if archived and not include_preparation else
                    {i: [r[j] for j in sorted(r)] for i, r in macro.items()},
                pt=pt, lambda_calls=int(batch[0][1]) if batch else None, lambda_sequential=sequential, lambda_states=lambda_states,
                lambda_batch_fallback="lambda_batch fell back to sequential solver" in text,
                z_stops=z, native_host_checks=host_z, determinant_checks=exact, device=stages, transfer=response, smith_transform=transform,
                smith_resident=resident, resident_coverage=coverage,
                reference=reference[0] if reference and "CAS reference" not in errors else None,
                energies=energies[0] if "spectrum" not in errors else None,
                vectors=vectors if "vectors" not in errors else None)


def gaps(values):
    return [b - a for a, b in combinations(values, 2)]


def trajectory(a, b):
    common = sorted((a.keys() - {max(a)}) & (b.keys() - {max(b)})) if a and b else []
    trace = {}
    for name, fn in (("states", list), ("gaps", gaps)):
        peak, above, fallback = 0., [], 0
        for step in common:
            flag = False
            for x, y in zip(fn(a[step]), fn(b[step])):
                error = abs(x - y)
                peak = max(peak, error)
                relative = 1.e-10 * max(abs(x), abs(y))
                flag |= error > max(1.e-11, relative)
                fallback += relative < error <= 1.e-11
            if flag:
                above.append(step)
        trace[name] = dict(steps=len(common), max_printed_abs=peak, above=len(above),
                           indices=above, abs_fallback=fallback)
    return trace


def compare(a, b):
    failed = a["errors"] + b["errors"]
    if not all(r.get("energies") and r.get("vectors") and r.get("rhf") for r in (a, b)):
        return dict(failed=failed + ["incomplete"])
    same_host_hf = not any(r["dispatch"].get("rhf_gpu") for r in (a, b))
    if a["physical_input"] != b["physical_input"] or (same_host_hf and
            a["dispatch"].get("compensated_df", False) != b["dispatch"].get("compensated_df", False)):
        return dict(failed=failed + ["different physical inputs"])
    energy, levels = {}, {}
    for label, fn in (("rhf", lambda r: [r["rhf"][0]["energy"]]),
                      ("states", lambda r: r["energies"]), ("gaps", lambda r: gaps(r["energies"])),
                      ("cas_states", lambda r: r["reference"]), ("cas_gaps", lambda r: gaps(r["reference"]))):
        if label == "rhf" and a.get("shared_reference"):
            continue
        if label.startswith("cas_") and not (a["reference"] and b["reference"]):
            if bool(a["reference"]) != bool(b["reference"]):
                failed.append("incomplete reference")
            break
        scores = [compare_energy(x, y) for x, y in zip(fn(a), fn(b), strict=True)]
        diff = [x['error'] for x in scores]
        count = sum(x['accuracy'] != 'within_target' for x in scores)
        energy[label] = dict(errors_Eh=diff, failed=count, abs_fallback=0)
        levels[label] = max((x['accuracy'] for x in scores), key=LEVELS.index, default='within_target')
        if levels[label] == 'investigate':
            failed.append(label)
    errors, counts = [], []
    for label, ref, trial in zip(TARGETS, a["vectors"], b["vectors"], strict=True):
        scores = list(compare_vectors(ref, trial, coupling=label.startswith("nacme")))
        phase = scores[0]['phase']
        delta = [x['error'] for x in scores]
        levels[label] = max((x['accuracy'] for x in scores), key=LEVELS.index)
        misses = sum(x['accuracy'] != 'within_target' for x in scores)
        absolute = 0
        for start, err in zip(range(0, len(ref), 3), delta):
            x, y = ref[start:start+3], trial[start:start+3]
            rel = VECTOR_TOL * max(math.hypot(*x), math.hypot(*y))
            absolute += rel < err <= VECTOR_TOL
        errors.append(delta)
        counts.append([len(delta), misses, absolute])
        if levels[label] == 'investigate':
            failed.append(label)
    return dict(failed=failed, energy=energy, phase=phase, atom_error=errors, counts_by_vector=counts,
                max_by_vector=list(map(max, errors)), vector_counts=list(map(sum, zip(*counts))),
                accuracy=max(levels.values(), key=LEVELS.index), by_quantity=levels)


def collect(folder):
    env = (folder / "environment").read_text().splitlines()
    repeat = int(re.search(r"repeat=(\d+)", env[0])[1])
    samples, pairs, groups = {}, {}, {}
    for directory in sorted(folder.glob("*-xms-*.*")):
        if not directory.is_dir():
            continue
        name = directory.name
        try:
            row = parse(directory)
            json.dumps(row, allow_nan=False)
        except (OSError, KeyError, ValueError, TypeError, IndexError) as exc:
            row = dict(errors=["missing or malformed sample: " + type(exc).__name__])
        samples[name] = row
        groups.setdefault(name.rsplit(".", 1)[0], []).append(row)
    repeats = {}
    for prefix, rows in groups.items():
        case, mode = prefix.split("-xms-")
        for i in range(1, repeat + 1):
            name, host = f"{prefix}.{i}", f"{case}-xms-cpu.{i}"
            if name not in samples:
                pairs[name] = dict(failed=["missing sample"])
            elif mode == "cpu":
                if not any(k.startswith(case + "-xms-") and k.endswith(f".{i}") and k != name for k in samples):
                    pairs[name] = dict(failed=["missing GPU"])
            else:
                pairs[name] = compare(samples[host], samples[name]) if host in samples else dict(failed=["missing CPU"])
        valid = len(rows) == repeat and not any(r["errors"] for r in rows)
        repeats[prefix] = dict(n=len(rows), median_wall_s=median(r["wall_s"] for r in rows) if valid else None,
                               compared_to_first=[compare(rows[0], r) for r in rows[1:]])
    return dict(environment=env, vector_tolerance=VECTOR_TOL, samples=samples, comparisons=pairs, repeat=repeats)


def audit(folder, out):
    result = collect(folder)
    # The public report records the table name only. Comparison uses the original path.
    for row in result["samples"].values():
        if "physical_input" in row:
            method = row["physical_input"][-1]["method"][0]
            if "csf_table" in method:
                method["csf_table"] = Path(method["csf_table"]).name
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, pair in result["comparisons"].items():
        print(name, pair.get("vector_counts"), pair.get("max_by_vector"), pair["failed"])
    return int(not result["comparisons"] or any(p["failed"] for p in result["comparisons"].values())
               or any(p["failed"] for g in result["repeat"].values() for p in g["compared_to_first"])
               or any(r["errors"] for r in result["samples"].values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    gen = sub.add_parser("inputs")
    gen.add_argument("out", type=Path)
    gen.add_argument("--cases", nargs="+", choices=CASES, required=True)
    gen.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    gen.add_argument("--tables", type=Path, default=Path("."),
                     help="CSF directory, absolute or relative to each per-process directory")
    gen.add_argument("--min-flops", type=float)
    gen.add_argument("--df", action="store_true", help="also offload the SMITH integral transform")
    gen.add_argument("--resident", action="store_true", help="request resident SMITH amplitudes and lambda")
    gen.add_argument("--cas-gpu", action="store_true", help="also offload the CASSCF reference")
    gen.add_argument("--csf-audit", action="store_true", help="add determinant checks on both sides")
    gen.add_argument("--compensated-df", action="store_true",
                     help="use the stable CPU benchmark's compensated RHF on both sides (stable cases only)")
    check = sub.add_parser("audit")
    check.add_argument("folder", type=Path)
    check.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.action == "inputs":
        args.out.mkdir()
        for case in args.cases:
            for mode in args.modes:
                data = job(case, mode, args.tables, min_flops=args.min_flops, df=args.df,
                           cas_gpu=args.cas_gpu, csf_audit=args.csf_audit, resident=args.resident,
                           compensated_df=args.compensated_df)
                path = args.out / f"{case}-xms-{mode}.json"
                path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    else:
        return audit(args.folder, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
