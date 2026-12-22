"""Input, convergence and vector checks for the one-way NAC benchmark."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import efn
import replay


def sample(case, mode, directory):
    data = efn.job(case, mode)
    mol, *_, forces = data["bagel"]
    m = forces["method"][0]
    roots = m["nstate"]
    tol = m["thresh"]
    spectrum = " ".join(str(i-10) for i in range(roots))
    vec = " ".join(["0 0 1"] * len(mol["geometry"]))
    log = [
        "The gradients will be computed analytically.",
        "NACME convention: <target|d/dR target2> (nacmtype full)",
        "RHF_RESULT energy=-9 residual=1e-13 iterations=10",
        "=== CASSCF iteration ===",
        *(f"0 {i} {i-9}.0 1e-11 0.1" for i in range(roots)),
        "Second-order optimization converged.",
        "=== FCI iteration ===",
        *(f"0 {i} * {i-9}.0 1e-12 0.2" for i in range(roots)),
        f"NATIVE_CSF_FCI_DONE roots={roots} iterations=0 true_max_rms=1e-12 threshold={tol}",
        "SS-SR internal contraction",
        "XMS-CASPT2 rotation matrix",
        *(f"CASPT2_STATE state={i} iters=3 residual=1e-13 converged=1" for i in range(roots)),
        "CAS_REFERENCE " + spectrum,
        f"lambda_batch solved K=2 targets ({roots} states, mode=auto, op_calls=42, "
        "spectators=1, krylov_zero=1) in 0.5 s",
        "lambda_batch cache hit for target=(1,1)",
        "lambda_batch cache hit for target=(0,1)",
    ]
    for name in efn.TARGETS:
        for tag in (("Z_NATIVE_RESIDUAL",) if "ci_basis" in m else ("Z_STOP", "Z_TRUE_RESIDUAL")):
            log.append(f"{tag} threshold={tol} orbital_rms=2e-12 scaled_ci_rms=3e-13 converged=1")
        log.extend([f"CAS_DERIVATIVE {name} {vec}", "CAS_SPECTRUM " + spectrum])
    if mode != "cpu":
        log.extend(["CAS_RESPONSE_STAGE name=z calls=4 checked=4 failed=0 abs_fallback=0",
                    "CAS_RESPONSE backend=cuda reason=ok errors=0"])
    if mode == "audit" and "ci_basis" in m:
        log.extend([f"Z_NATIVE_HOST_RESIDUAL threshold={tol} orbital_rms=4e-11 scaled_ci_rms=5e-11"] * 2)
    path = directory / f"{case}-xms-{mode}.1"
    path.mkdir()
    (path / "input.json").write_text(json.dumps(data))
    (path / "sample").write_text("0 0 2300000000\n")
    (path / "run.log").write_text("\n".join(log) + "\n")
    return path


class EFNTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.root = Path(work.name)
        self.addCleanup(work.cleanup)
        (self.root / "environment").write_text("threads=4 repeat=1\n")

    def test_exclude_unpaired_and_opt_in(self):
        for name in ('dz14', 'dpp16'):
            self.assertNotIn(name, efn.CASES)
            for mode in efn.MODES:
                with self.assertRaises(ValueError):
                    efn.job(name, mode)

    def test_templates(self):
        for case in efn.CASES:
            spec = efn.job(case, "audit", Path("../../tables"), df=True)["bagel"]
            m = spec[-1]["method"][0]
            self.assertTrue(m["smith"]["xms"] and m["smith_opt"]["gpu_verify"])
            self.assertTrue(m["casscf_opt"]["gpu"]["response_verify"])
            self.assertFalse(m["casscf_opt"]["gpu"]["enabled"])
            if case in efn.EXAMPLES:
                self.assertEqual(spec[-1]["grads"], efn.example(case)[-1]["grads"])
            else:
                self.assertEqual(m["nact"], spec[2]["nact"])
                self.assertEqual(Path(m["csf_table"]).parent, Path("../../tables"))
        self.assertEqual(efn.stable("oxirane")[-1]["method"][0]["nclosed"], 9)
        self.assertTrue(efn.job("fulvene", "cpu", compensated_df=True)["bagel"][1]["compensated_df"])

    def test_replay_and_native_checks(self):
        path = sample("fulvene", "audit", self.root)
        report = {"samples": {path.name: efn.parse(path)}}
        copy = replay.inputs(report)["fulvene-xms-audit"]
        self.assertEqual(copy, json.loads((path / "input.json").read_text()))
        log = path / "run.log"
        self.assertFalse(efn.parse(path)["errors"])
        text = log.read_text()
        for bad in (text.replace("Z_NATIVE_HOST", "missing"), text.replace("scaled_ci_rms=5e-11", "scaled_ci_rms=7e-11")):
            log.write_text(bad)
            self.assertIn("native host residual", efn.parse(path)["errors"])

    def test_chain_dispatch_and_replay(self):
        cpu = sample("fulvene", "cpu", self.root)
        data = efn.job("fulvene", "cpu", compensated_df=True)
        (cpu/"input.json").write_text(json.dumps(data))
        a = efn.parse(cpu)
        self.assertEqual(replay.inputs({"samples": {cpu.name: a}})["fulvene-xms-cpu"], data)
        path = sample("fulvene", "auto", self.root)
        data = efn.job("fulvene", "auto", df=True, cas_gpu=True)
        blocks = data["bagel"]
        blocks[0]["gpu"] = dict(enabled=True, resident_scf=True)
        blocks[-1]["method"][0]["smith_opt"]["gpu_rdm"] = True
        (path/"input.json").write_text(json.dumps(data))
        log = path/"run.log"
        text = log.read_text() + """  CUDA DF-RHF device=0 n=114 aux=558
  CUDA_RESIDENT_SCF n=114
  CUDA_CASSCF FP64 df_bytes=20
  CUDA_CI rows=175 states=3 solves=5 iterations=0
CASPT2_GPU_FOCK backend=cuda source=host host_ao=1 reason=none bytes=100 failed=0
CASPT2_GPU_K2EXT backend=cuda device_factors=1 reason=none bytes=100 failed=0
"""
        text += "".join(f"CASPT2_GPU_RDM bra={i} kets=2 rows=175 panels=3 backend=cpu tile=0 "
                        "bytes=0 checked=0 failed=0 reason=small\n" for i in range(3))
        log.write_text(text)
        b = efn.parse(path)
        self.assertFalse(efn.compare(a, b)["failed"])
        self.assertEqual(replay.inputs({"samples": {path.name: b}})["fulvene-xms-auto"], data)
        for tag in ("CUDA DF-RHF", "CUDA_CI", "CASPT2_GPU_RDM"):
            log.write_text(text.replace(tag, "missing"))
            self.assertTrue(efn.parse(path)["errors"])
        blocks[-1]["method"][0]["smith_opt"]["reuse_df"] = True
        (path/"input.json").write_text(json.dumps(data))
        log.write_text(text)
        self.assertIn("SMITH DF handoff", efn.parse(path)["errors"])
        log.write_text(text.replace("source=host", "source=casscf"))
        reuse = efn.parse(path)
        self.assertFalse(efn.compare(a, reuse)["failed"])
        self.assertEqual(replay.inputs({"samples": {path.name: reuse}})["fulvene-xms-auto"], data)
        (cpu/"run.log").write_text(text)
        self.assertIn("host path", efn.parse(cpu)["errors"])

    def test_sequential_lambda_coverage(self):
        text = ("SS-SR mixed lambda source (diag)\n"
                "CASPT2_LAMBDA_STATE state=0 residual=1e-11 converged=1\n"
                "CASPT2_LAMBDA_SKIP state=1 reason=source source_rms_bound=1e-15\n"
                "SS-SR mixed lambda source (offdiag)\n"
                "CASPT2_LAMBDA_SKIP state=0 reason=spectator source_rms_bound=0\n"
                "CASPT2_LAMBDA_STATE state=1 residual=0 converged=1\n")

        def errors(log):
            failed = []
            efn.lambda_diagnostics(log, 2, 1e-10, lambda ok, msg: None if ok else failed.append(msg))
            return failed

        self.assertEqual(errors(text), [])
        self.assertIn("lambda coverage diag", errors(text.replace("state=1 reason", "state=0 reason")))
        self.assertIn("lambda coverage diag", errors(text.replace("SKIP state=1", "OTHER state=1")))
        self.assertIn("lambda source test", errors(text.replace("1e-15", "nan")))
        self.assertIn("lambda source test", errors(text.replace("reason=source", "reason=unreported")))
        self.assertIn("sequential lambda residual", errors(text.replace("1e-11", "1e-8")))

    def test_sequential_resident_requires_matched_residual(self):
        text = """SS-SR mixed lambda source (diag)
CASPT2_GPU_RESIDUAL state=0 steps=3 reason=none
CASPT2_LAMBDA_STATE state=0 iters=3 gpu_steps=3 residual=1e-11 converged=1
CASPT2_LAMBDA_SKIP state=1 reason=source source_rms_bound=1e-15
SS-SR mixed lambda source (offdiag)
CASPT2_LAMBDA_STATE state=0 iters=3 gpu_steps=3 residual=1e-11 converged=1
CASPT2_GPU_RESIDUAL state=1 steps=3 reason=none
CASPT2_LAMBDA_STATE state=1 iters=3 gpu_steps=2 residual=1e-11 converged=1
"""
        coverage = dict(requested=True)
        efn.lambda_diagnostics(text, 2, 1e-10, self.assertTrue, coverage)
        self.assertEqual(coverage["lambda_accepted"], [(0, 0)])
        self.assertEqual(coverage["lambda_host"], 2)
        self.assertEqual(coverage["lambda_skipped"], 1)
        for bad in ("steps=2 reason=none", "steps=3 reason=budget", "steps=3 reason=none target=1"):
            efn.lambda_diagnostics(text.replace("steps=3 reason=none", bad), 2, 1e-10, self.assertTrue, coverage)
            self.assertFalse(coverage["lambda_accepted"])

    def test_one_phase_and_per_atom(self):
        a = efn.parse(sample("01", "cpu", self.root))
        b = efn.parse(sample("01", "audit", self.root))
        b["vectors"][1] = [-x for x in b["vectors"][1]]
        result = efn.compare(a, b)
        self.assertFalse(result["failed"])
        self.assertEqual(result["phase"], -1)
        b["vectors"][1][2] *= -1
        b["vectors"][0][:2] = [8.e-9, 8.e-9]
        pair = efn.compare(a, b)
        self.assertEqual(pair["failed"], [efn.TARGETS[1]])
        self.assertEqual(pair["by_quantity"][efn.TARGETS[0]], "over_target")
        b["vectors"][0][:3] = [8.e-9, 0., 0.]
        a["vectors"][0][:3] = [0.] * 3
        self.assertEqual(efn.compare(a, b)["vector_counts"], [24, 1, 1])

    def test_nonadjacent_gap_and_trace(self):
        a = efn.parse(sample("fulvene", "cpu", self.root))
        b = deepcopy(a)
        b["energies"][0] += 8.e-10
        b["energies"][2] -= 8.e-10
        b["reference"][0] -= 2.e-9
        pair = efn.compare(a, b)
        self.assertFalse(pair["failed"])
        self.assertEqual(pair["accuracy"], "over_target")
        self.assertEqual([k for k,v in pair["by_quantity"].items() if v == "over_target"],
                         ["gaps", "cas_states", "cas_gaps"])
        x = {0: [-10., -9., -8.], 1: [-11., -10., -9.]}
        y = {0: [-10., -9., -8. + 3.e-10], 1: [-12., -9., -7.]}
        trace = efn.trajectory(x, y)
        self.assertEqual(trace["states"]["above"], 0)
        self.assertEqual(trace["gaps"]["indices"], [0])

    def test_incomplete_and_failed(self):
        sample("02", "cpu", self.root)
        self.assertEqual(efn.audit(self.root, self.root / "missing.json"), 1)
        path = sample("02", "audit", self.root) / "run.log"
        self.assertEqual(efn.audit(self.root, self.root / "ok.json"), 0)
        path.write_text(path.read_text().replace("2e-12", "1e-4").replace("checked=4", "checked=0"))
        pair = efn.collect(self.root)["comparisons"]["02-xms-audit.1"]
        self.assertEqual(pair["failed"], ["Z solve", "operator checks"])
        path.write_text(path.read_text().replace("0 0 1", "0 0 nan"))
        self.assertEqual(efn.audit(self.root, self.root / "bad.json"), 1)

    def test_resident_coverage_and_rejected_checks(self):
        a = efn.parse(sample("01", "cpu", self.root))
        path = sample("01", "audit", self.root)
        data = efn.job("01", "audit", resident=True)
        (path / "input.json").write_text(json.dumps(data))
        log = (path / "run.log").read_text().replace("state=0 iters=3", "state=0 iters=3 gpu_steps=3")
        log += ("CASPT2_GPU_RESIDUAL state=0 steps=3 reason=none checked=21 failed=0 abs_fallback=1\n"
                "CASPT2_GPU_RESIDUAL state=1 steps=0 reason=budget checked=0 failed=0 abs_fallback=0\n"
                "CASPT2_GPU_LAMBDA state=0 target=0 steps=3 residual=1e-11 threshold=1e-10 accepted=1\n"
                "CASPT2_GPU_LAMBDA state=1 target=0 steps=0 residual=0 threshold=1e-10 accepted=0\n")
        (path / "run.log").write_text(log)
        b = efn.parse(path)
        self.assertFalse(efn.compare(a, b)["failed"])
        self.assertEqual(b["resident_coverage"]["amplitude_fallback"], [1, 2])
        self.assertEqual(b["resident_coverage"]["lambda_fallback"], [(1, 0)])
        self.assertEqual(b["resident_coverage"]["lambda_unattempted"], 4)
        self.assertEqual(b["resident_coverage"]["lambda_host"], 3)
        (path / "run.log").write_text(log.replace("residual=1e-11", "residual=2e-10")
                                     .replace("budget checked=0 failed=0", "verification checked=1 failed=1"))
        self.assertEqual(efn.parse(path)["errors"], ["SMITH check RESIDUAL", "device lambda residual"])

    def test_sequential_adjoint(self):
        path = sample("01", "auto", self.root) / "run.log"
        lines = [s for s in path.read_text().splitlines() if "lambda_batch" not in s]
        lines.append("CASPT2 lambda_batch fell back to sequential solver")
        for name in ("diag", "offdiag"):
            lines += [
                f"SS-SR mixed lambda source ({name}): off-diagonal queues=3",
                "# aibj rist Etot error time",
                *(["0 0.01 0.01", "1 0.0 0.02"] * 3),
                "CASPT2_ITER_PROFILE iters=6 total=0.02s",
                "CASPT2_ITER_DETAIL tag=lambda_ortho sol_project=0.01",
                "CASPT2_PHASE_PROFILE tag=lambda_ortho ortho_construct=0.00",
                "- CASPT2 lambda equation  0.04",
            ]
        path.write_text("\n".join(lines))
        self.assertFalse(efn.parse(path.parent)["errors"])
        path.write_text("\n".join(lines[:-1]))
        self.assertIn("sequential lambda incomplete", efn.parse(path.parent)["errors"])


if __name__ == "__main__":
    unittest.main()
