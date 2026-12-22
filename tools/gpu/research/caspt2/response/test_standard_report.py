"""Audit synthetic paired logs without running BAGEL."""
import csv
import json
from pathlib import Path
import unittest

import standard
from standard_report import CASES, main
import test_efn
import test_standard


class ReportTests(unittest.TestCase):
    setUp = test_standard.StandardTests.setUp  # temporary experiment root and CSF headers

    def pair(self, name, fixed=False, pipeline="baseline"):
        folder = Path(f"standard_{name}")
        folder.mkdir()
        (folder / "environment").write_text(f"threads={CASES[name].threads} repeat=1\n")
        refs = Path("standard_refs") if fixed else None
        for mode in ("cpu", "auto"):
            path = test_efn.sample(name, mode, folder)
            log = path / "run.log"
            text = f"  * using {CASES[name].threads} threads per process\n" + log.read_text()
            if fixed and mode == "cpu":
                directory = refs / name
                directory.mkdir(parents=True)
                data = standard.settings.template(name, False)
                data["bagel"].append(dict(title="save_ref", file="ref"))
                standard.settings.write(directory / "prepare.json", data)
                (directory / "prepare.log").write_text("CPU RHF compensated DF reference\nSCF iteration converged.\n" + text)
                (directory / "ref.archive").write_bytes(b"test")
            data = standard.job(name, mode, Path("tables"), refs, pipeline=pipeline)
            (path / "input.json").write_text(json.dumps(data))
            if mode == "auto":
                if pipeline == "baseline":
                    text += "Z_NATIVE_HOST_RESIDUAL threshold=1e-10 orbital_rms=1e-12 scaled_ci_rms=1e-12\n" * 2
                else:
                    roots = data["bagel"][-1]["method"][0]["nstate"]
                    if pipeline in ("chain", "reuse"):
                        text += "  CUDA DF-RHF device=0 n=114 aux=558\n  CUDA_RESIDENT_SCF n=114\n"
                    if not fixed:
                        text += f"  CUDA_CASSCF FP64 df_bytes=100\n  CUDA_CI rows=175 states={roots} solves=5\n"
                    source = "casscf" if pipeline == "reuse" else "host"
                    text += f"CASPT2_GPU_FOCK backend=cuda source={source} failed=0\n"
                    text += "CASPT2_GPU_K2EXT backend=cuda failed=0\n"
                    text += "".join(f"CASPT2_GPU_RDM bra={i} backend=cpu reason=small failed=0\n"
                                    for i in range(roots))
                text += "CASPT2_GPU_RESIDUAL state=0 steps=3 reason=none\n"
                text = text.replace("state=0 iters=3", "state=0 iters=3 gpu_steps=3")
            log.write_text(text.replace("0 0 1 ", "0 0 8e-9 " if mode == "auto" else "0 0 0 ", 1))
        return folder

    def report(self, status, *overrides):
        self.assertEqual(main(["summary.csv", *overrides]), status)
        with open("summary.csv") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["case"] for r in rows], list(CASES))
        return {r["case"]: r for r in rows}

    def test_all_and_override(self):
        for name in standard.PAIRED:
            self.pair(name, fixed=name == "fulvene")
        Path("standard_watertz").rename("reviewed_watertz")
        rows = self.report(0, "watertz=reviewed_watertz")
        self.assertEqual(rows["fulvene"]["reference"], "fixed")
        self.assertNotIn("common_steps", rows["fulvene"])
        self.assertEqual(rows["dz14"]["reason"], "GPU-only CASSCF")
        water = rows["watertz"]
        self.assertEqual(water["abs_fallback"], "1")
        self.assertEqual(water["gpu_states"], "1/5")
        self.assertEqual(water["gpu_s"], "2.3")
        self.assertEqual(water["z_host"], "2")

    def test_failed_rows(self):
        folder = self.pair("watertz")
        (folder / "environment").write_text("threads=8 repeat=1\n")
        log = folder / "watertz-xms-auto.1/run.log"
        log.write_text(log.read_text().replace("CAS_REFERENCE", "missing").replace("Z_NATIVE_HOST", "missing", 1))
        path = self.pair("fulvene") / "fulvene-xms-cpu.1/input.json"
        path.write_text(path.read_text().replace('"zthresh": 1e-10', '"zthresh": 1e-7'))
        log = self.pair("ox") / "ox-xms-auto.1/run.log"
        log.write_text(log.read_text().replace("0 0 8e-9 ", "0 0 2e-8 "))
        rows = self.report(1)
        for tag in ("threads", "CAS_REFERENCE", "native host residual"):
            self.assertIn(tag, rows["watertz"]["reason"])
        self.assertIn("nonstandard input", rows["fulvene"]["reason"])
        self.assertEqual(rows["ox"]["failed"], "1")
        self.assertEqual(rows["tpe"]["reason"], "missing directory")
        self.assertEqual(rows["ox"]["accuracy"], "over_target")
        self.assertEqual(rows["ox"]["passed"], "1")
        self.assertTrue(all(rows[name]["passed"] == "0" for name in standard.PAIRED if name != "ox"))

    def test_mixed_pipeline(self):
        self.pair("fulvene", pipeline="reuse")
        self.pair("dz", fixed=True, pipeline="modules")
        args = ["--cases", "fulvene", "dz"]
        rows = self.report(0, "--pipeline", "reuse", *args)
        self.assertEqual([rows[n]["z_host"] for n in ("fulvene", "dz")], ["0", "0"])
        rows = self.report(1, "--pipeline", "chain", *args)
        self.assertIn("nonstandard input", rows["fulvene"]["reason"])
        self.assertEqual(rows["dz"]["passed"], "1")
        self.assertEqual(self.report(0, "--pipeline", "modules", "--cases", "dz")["dz"]["passed"], "1")

    def test_independent_gpu_against_prepared_cpu(self):
        self.pair("dz", fixed=True, pipeline="modules").rename("prepared")
        folder = self.pair("dz", pipeline="reuse")
        path = folder / "dz-xms-cpu.1"
        path.rename("unused")
        (Path("prepared") / path.name).rename(path)
        args = ["--pipeline", "reuse", "--cases", "dz"]
        self.assertIn("different physical inputs", self.report(1, *args)["dz"]["reason"])
        args += ["--cpu-archive", "dz"]
        row = self.report(0, *args)["dz"]
        self.assertEqual(row["reference"], "split")
        log = Path("standard_refs/dz/prepare.log")
        log.write_text(log.read_text().replace("energy=-9", "energy=-8"))
        self.assertIn("rhf", self.report(1, *args)["dz"]["reason"])

    def test_sequential_lambda(self):
        folder = self.pair("fulvene")
        for mode in ("cpu", "auto"):
            log = folder/f"fulvene-xms-{mode}.1/run.log"
            lines = [s for s in log.read_text().splitlines() if "lambda_batch" not in s]
            if mode == "auto":
                lines.append("CASPT2_GPU_LAMBDA state=1 target=1 steps=3 residual=1e-11 threshold=1e-10 accepted=1")
            lines.append("lambda_batch fell back to sequential solver")
            for name in ("diag", "offdiag"):
                lines.extend([f"SS-SR mixed lambda source ({name})", "# aibj rist Etot error time"])
                for i in range(3):
                    lines.append("0 0.0 0.02")
                    if i == 2:
                        lines.append("CASPT2_LAMBDA_SKIP state=2 reason=source source_rms_bound=1e-15")
                        continue
                    gpu = mode == "auto" and i == 0
                    if gpu:
                        lines.append("CASPT2_GPU_RESIDUAL state=0 steps=1 reason=none")
                    lines.append(f"CASPT2_LAMBDA_STATE state={i} iters=1 gpu_steps={int(gpu)} residual=1e-11 converged=1")
                lines.extend(["CASPT2_ITER_PROFILE iters=2 total=0.02s", "CASPT2_ITER_DETAIL tag=lambda_ortho ",
                              "CASPT2_PHASE_PROFILE tag=lambda_ortho ", "- CASPT2 lambda equation  0.04"])
            log.write_text("\n".join(lines))
        row = self.report(0, "--cases", "fulvene")["fulvene"]
        self.assertEqual((row["gpu_lambda"], row["lambda_skipped"]), ("2/6", "2"))

    def test_recycle_true_residual_and_thread_count(self):
        log = self.pair("watertz") / "watertz-xms-auto.1/run.log"
        text = log.read_text().replace("Z_NATIVE_RESIDUAL threshold=1e-10",
                                       "Z_NATIVE_RESIDUAL threshold=8e-11", 1)
        log.write_text(text)
        self.assertIn("missing recycled Z", self.report(1, "--cases", "watertz")["watertz"]["reason"])
        text += "Z_NATIVE_RECYCLE_AUDIT threshold=1e-10 orbital_rms=8e-11 scaled_ci_rms=1e-11 converged=1\n"
        log.write_text(text)
        self.assertAlmostEqual(float(self.report(0, "--cases", "watertz")["watertz"]["max_z_residual"]),
                               9.e-11, delta=1.e-20)
        log.write_text(text.replace("orbital_rms=8e-11", "orbital_rms=1e-10").replace("using 4", "using 8"))
        reason = self.report(1, "--cases", "watertz")["watertz"]["reason"]
        self.assertIn("recycled Z residual", reason)
        self.assertIn("runtime thread count", reason)

    def test_requested_subset(self):
        self.pair("watertz")
        rows = self.report(0, "--cases", "watertz")
        self.assertEqual(rows["watertz"]["passed"], "1")
        self.assertEqual(rows["tpe"]["passed"], "")
        self.assertEqual(rows["tpe"]["reason"], "out of scope")
        self.assertEqual(self.report(1, "--cases", "watertz", "dz")["dz"]["passed"], "0")


if __name__ == "__main__":
    unittest.main()
