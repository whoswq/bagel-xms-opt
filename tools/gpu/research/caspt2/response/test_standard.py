"""Exercise input generation with temporary CSF headers and reference records."""
import json
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from standard import PAIRED, bench, efn, job, main, settings


class StandardTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(tmp.name)
        Path("tables").mkdir()
        for name in PAIRED:
            guess, cas = settings.template(name, False)["bagel"][2:]
            n = guess["nelec"] // 2
            table = Path("tables") / cas["csf_table"]
            table.write_bytes(struct.pack("<8s3Q", b"BGCSF01\n", guess["nact"], n, n))

    def test_standard_suite(self):
        with patch.object(efn, "example", side_effect=AssertionError("example used")):
            main(["inputs"])
        self.assertEqual(len(list(Path("inputs").glob("*.json"))), 2 * len(PAIRED))
        self.assertNotIn("dz14", PAIRED)
        with self.assertRaisesRegex(ValueError, "pair"):
            job("dz14", "cpu", Path("tables"))
        pt = bench.job({})["bagel"][-1]
        del pt["title"]
        options = pt.pop("smith_opt")
        for name in PAIRED:
            ref = settings.job(name, False, Path("tables"))["bagel"]
            for mode in ("cpu", "auto"):
                blocks = json.loads(Path(f"inputs/{name}-xms-{mode}.json").read_text())["bagel"]
                self.assertEqual(blocks[:3], ref[:3])
                method = blocks[-1]["method"][0]
                self.assertEqual(method["zthresh"], settings.SUITE["derivatives"]["zthresh"])
                self.assertEqual(method["smith"], pt)
                self.assertTrue(options.items() <= method["smith_opt"].items())
                self.assertEqual(method["smith_opt"].get("gpu_residual", False), mode != "cpu")
                self.assertEqual(method["csf_table"], "../../tables/" + Path(ref[-1]["csf_table"]).name)

    def test_pipelines(self):
        tables = Path("tables")
        for pipeline in ("modules", "chain", "reuse"):
            main([pipeline, "--pipeline", pipeline, "--modes", *efn.MODES])
            for name in PAIRED:
                for mode in efn.MODES:
                    expected = job(name, mode, tables)["bagel"]
                    if mode != "cpu":
                        method = expected[-1]["method"][0]
                        method["casscf_opt"]["gpu"].update(enabled=True, device=0, profile=True)
                        method["smith_opt"].update(gpu_df=True, gpu_rdm=True)
                        if pipeline in ("chain", "reuse"):
                            expected[:3] = settings.job(name, True, tables)["bagel"][:3]
                        if pipeline == "reuse":
                            method["smith_opt"]["reuse_df"] = True
                    path = Path(pipeline)/f"{name}-xms-{mode}.json"
                    self.assertEqual(json.loads(path.read_text())["bagel"], expected)
        with self.assertRaisesRegex(ValueError, "pipeline"):
            job("fulvene", "auto", tables, pipeline="unknown")

    def test_archive(self):
        folder = Path("standard_refs/watertz")
        folder.mkdir(parents=True)
        data = settings.template("watertz", False)
        data["bagel"].append(dict(title="save_ref", file="ref"))
        settings.write(folder / "prepare.json", data)
        log = folder / "prepare.log"
        log.write_text("SCF iteration converged.\nSecond-order optimization converged.\n")
        argv = ["inputs", "--refs", "standard_refs", "--cases", "watertz", "--modes", "auto"]
        with self.assertRaisesRegex(ValueError, "archive"):
            main(argv)
        (folder / "ref.archive").write_bytes(b"test")
        main(argv)
        ref, call = json.loads(Path("inputs/watertz-xms-auto.json").read_text())["bagel"]
        self.assertEqual(ref, dict(title="load_ref", file="../../standard_refs/watertz/ref"))
        self.assertEqual(call["method"][0]["algorithm"], "noopt")
        self.assertEqual(call["method"][0]["smith_opt"]["rma_scratch"], {"dir": "."})
        args = ("watertz", "auto", Path("tables").resolve(), folder.parent.resolve())
        self.assertEqual(job(*args)["bagel"][0]["file"], str(folder.resolve() / "ref"))
        rdm = job(*args, pipeline="rdm")
        self.assertTrue(rdm["bagel"][-1]["method"][0]["smith_opt"].pop("gpu_rdm"))
        self.assertEqual(rdm, job(*args))
        for mode in efn.MODES:
            fixed = ("watertz", mode, *args[2:])
            expected = job(*fixed)
            if mode != "cpu":
                expected["bagel"][-1]["method"][0]["smith_opt"].update(gpu_df=True, gpu_rdm=True)
            self.assertEqual(job(*fixed, pipeline="modules"), expected)
            for pipeline in ("chain", "reuse"):
                with self.assertRaisesRegex(ValueError, "fresh"):
                    job(*fixed, pipeline=pipeline)
        log.write_text("SCF iteration converged.\n")
        with self.assertRaisesRegex(ValueError, "failed reference"):
            job(*args)
        (folder / "prepare.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "preparation"):
            job(*args)

    def test_exclusion_and_table(self):
        with self.assertRaises(FileNotFoundError):
            job("watertz", "cpu", Path("absent"))
        ref = settings.template("watertz", False)
        ref["bagel"][2].update(nelec=16, nact=16)
        with patch.object(settings, "job", return_value=ref), self.assertRaisesRegex(ValueError, "Excluded"):
            job("watertz", "cpu", Path("tables"))


if __name__ == "__main__":
    unittest.main()
