"""Exercise paired XMS restart preparation and full-pair checks without a device."""
import copy
import unittest

from tools.gpu.bench.methods.caspt2 import _solve_routes, parse
from tools.gpu.bench.timings import observe
from tools.gpu.research.caspt2.paired import check_log, inputs

JOB = dict(title="smith", method="caspt2", ms=True, xms=True, sssr=True,
           shift_imag=True, shift=0.2, thresh=1e-10, maxiter=20, smith_opt={"reuse_df": True})
LOG = """* METHOD: LOAD_REF
* MS-MR internal contraction is used
MSMR_TARGET_STORAGE targets=2 references=2
MSMR_ORTHOGONAL_ACTION enabled=1
CASPT2_RESIDUAL_TARGET kind=T state=0 input=1e-10 effective=1e-10
MSMR_RESIDUAL_VERIFY state=0 projected=8e-11 all_pairs=2e-10 threshold=1e-10
MSMR_ORTHOGONAL_ACTION refine=all_pairs state=0
CASPT2_STATE state=0 iters=6 residual=4e-11 converged=1
CASPT2_RESIDUAL_TARGET kind=T state=1 input=1e-10 effective=1e-10
MSMR_RESIDUAL_VERIFY state=1 projected=3e-11 all_pairs=5e-11 threshold=1e-10
CASPT2_STATE state=1 iters=6 residual=5e-11 converged=1
CASPT2_ENERGY_FULLPREC state=0 E=-4.12
CASPT2_ENERGY_FULLPREC state=1 E=-4.01
"""


class PairTests(unittest.TestCase):
    def test_only_contraction_differs(self):
        steps = [dict(title="casscf", nstate=2), copy.deepcopy(JOB)]
        pair = inputs(steps)
        self.assertEqual(steps[1], JOB)
        self.assertEqual(pair["reference"][-1], {"title": "save_ref", "file": "ref"})
        self.assertFalse(pair["msmr"][1]["smith_opt"]["reuse_df"])
        self.assertFalse(pair["msmr"][1]["sssr"])
        self.assertEqual(pair["sssr"], [pair["msmr"][0], dict(pair["msmr"][1], sssr=True)])

    def test_refinement_and_original_equations(self):
        self.assertEqual(check_log(LOG, "msmr", 2, JOB)[0], [-4.12, -4.01])
        fallback = LOG.replace("MSMR_RESIDUAL_VERIFY state=1 projected=3e-11 all_pairs=5e-11 threshold=1e-10",
                               "MSMR_ORTHOGONAL_ACTION fallback=all_pairs state=1")
        self.assertEqual(len(check_log(fallback, "msmr", 2, JOB)[0]), 2)

    def test_direct_restart_checks_the_ao_export_spectrum(self):
        job = dict(JOB, ncore=2, sssr=False)
        energies = [-4.03, -3.96]
        log = LOG.replace("* METHOD: LOAD_REF",
                          "DIRECT_CSF roots=2 det_vectors=0 frozen=2\nXMS_CAS_ROOTS -4.03 -3.96")
        self.assertEqual(check_log(log, "msmr", 2, job, csf_energies=energies)[0], [-4.12, -4.01])
        for before, after in [("-3.96", "-3.960000000000001"), ("roots=2", "roots=1"),
                              ("det_vectors=0", "det_vectors=1"), ("frozen=2", "frozen=0")]:
            with self.subTest(before=before), self.assertRaises(ValueError):
                check_log(log.replace(before, after), "msmr", 2, job, csf_energies=energies)

    def test_gpu_full_residual_and_corrections(self):
        log = ("MSMR_GPU stage=solve backend=fp64 state=0 steps=6 projected_converged=1\n"
               "MSMR_GPU stage=solve backend=fp64 state=1 steps=6 projected_converged=1\n"
               + LOG.replace("iters=6", "iters=6 gpu_steps=6")
                    .replace("all_pairs=2e-10", "all_pairs=4e-11 first=2e-10 corrections=1 backend=fp64")
                    .replace("all_pairs=5e-11", "all_pairs=5e-11 first=5e-11 corrections=0 backend=fp64")
                    .replace("MSMR_ORTHOGONAL_ACTION refine=all_pairs state=0\n", ""))
        result = observe(log, ["energy"])
        parse(log, result, dict(nstate=2), [dict(JOB, sssr=False)])
        self.assertEqual(result["coverage"]["gpu_msmr_verification_states"], [0, 1])
        self.assertEqual(result["coverage"]["host_msmr_verification_states"], [])
        self.assertEqual(result["work"]["msmr_verification"][0]["corrections"], 1)
        for before, after in [("first=2e-10", "first=4e-11"), ("first=5e-11", "first=8e-11"),
                              ("corrections=1", "corrections=6"), ("corrections=1", "corrections=-1"),
                              ("corrections=0", ""), ("backend=fp64 threshold", "backend=fp32 threshold")]:
            with self.subTest(before=before), self.assertRaises(ValueError):
                check_log(log.replace(before, after), "msmr", 2, JOB)

    def test_reject_unverified_results(self):
        for old, new in [("refine=all_pairs", "skipped=1"), ("residual=4e-11", "residual=1e-10"),
                         ("converged=1", "converged=0"), ("references=2", "references=1"),
                         ("all_pairs=5e-11", "all_pairs=3e-11"), ("-4.01", "nan"),
                         ("state=1 E", "state=0 E"), ("MSMR_RESIDUAL_VERIFY", "IGNORED"),
                         ("MS-MR", "SS-SR")]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                check_log(LOG.replace(old, new), "msmr", 2, JOB)

    def test_stopped_projection_needs_original_equations(self):
        solve = "MSMR_GPU stage=solve backend=fp64 state=0 steps=5 projected_converged=0\n"
        log = (LOG.replace("projected=8e-11", "projected=2e-10")
                  .replace("state=0 iters=6", "state=0 iters=6 gpu_steps=5"))
        self.assertEqual(check_log(solve + log, "msmr", 2, JOB)[0], [-4.12, -4.01])
        # The unprojected candidate can already pass on its last step.
        accepted = (log.replace("state=0 iters=6", "state=0 iters=5")
                       .replace("all_pairs=2e-10", "all_pairs=4e-11")
                       .replace("MSMR_ORTHOGONAL_ACTION refine=all_pairs state=0\n", ""))
        self.assertEqual(check_log(solve + accepted, "msmr", 2, JOB)[0], [-4.12, -4.01])
        for old, new in [(solve, ""), (solve, solve * 2), ("projected_converged=0", ""),
                         ("projected_converged=0", "projected_converged=1"),
                         ("projected=2e-10", "projected=-1"), ("backend=fp64", "failed=1 backend=fp64"),
                         ("state=0 steps", "state=1 steps"), ("gpu_steps=5", "gpu_steps=3"),
                         ("iters=6", "iters=5"), ("iters=6", "iters=21"),
                         ("residual=4e-11", "residual=1e-10"), ("refine=all_pairs", "skip=1"),
                         ("threshold=1e-10", "threshold=2e-10")]:
            with self.subTest(old=old, new=new), self.assertRaises(ValueError):
                check_log((solve + log).replace(old, new), "msmr", 2, JOB)

    def test_projected_device_iterations_and_host_refinement(self):
        rows = [dict(state=i, iters=6, gpu_steps=k) for i, k in enumerate((6, 5, 0, 6, 6, 6))]

        def solve(state, steps=6, **kw):
            return dict(stage="solve", backend="fp64", state=state, steps=steps, **kw)

        gpu = [solve(0), solve(1, 5), dict(state=2, stage="project", backend="fp64"),
               solve(3, 5), solve(4, failed=1), solve(5), solve(5)]
        self.assertEqual(_solve_routes(rows, [], [], gpu),
                         dict(gpu=[0], mixed=[1], host=[2], unreported=[3, 4, 5]))

    def test_benchmark_solver_coverage_and_acceptance(self):
        def coverage(log):
            result = observe(log, ["energy"])
            parse(log, result, dict(nstate=2), [dict(JOB, sssr=False)])
            return result["coverage"]

        log = ("MSMR_GPU stage=solve backend=fp64 state=0 steps=5 projected_converged=1\n"
               "MSMR_GPU stage=solve backend=fp64 state=1 steps=6 projected_converged=1\n"
               + LOG.replace("state=0 iters=6", "state=0 iters=6 gpu_steps=5")
                    .replace("state=1 iters=6", "state=1 iters=6 gpu_steps=6"))
        routes = coverage(log)
        self.assertEqual(routes["gpu_amplitude_states"], [1])
        self.assertEqual(routes["mixed_amplitude_states"], [0])
        self.assertEqual(routes["gpu_msmr_verification_states"], [])
        self.assertEqual(routes["host_msmr_verification_states"], [0, 1])
        for old, new in [("all_pairs=5e-11", "all_pairs=1e-10"),
                         ("residual=4e-11", "residual=1e-10"),
                         ("refine=all_pairs", "skip=1"), ("stage=solve", "stage=action")]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                coverage(log.replace(old, new))
        fallback = ("MSMR_GPU stage=solve fallback=host state=0 reason=msmr_iteration_budget\n"
                    + LOG.replace("iters=6", "iters=6 gpu_steps=0"))
        self.assertEqual(coverage(fallback)["host_amplitude_states"], [0, 1])
        self.assertEqual(len(check_log(fallback, "msmr", 2, JOB)[1]), 2)
