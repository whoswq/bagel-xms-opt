"""Unit tests for the strict paired-vector checks, independent of a CUDA installation."""
import unittest
from copy import deepcopy

import audit
from inputs import job


class ResponseTests(unittest.TestCase):
    @staticmethod
    def example():
        return dict(errors=[], physical_input=[{"state_count": 2}],
                    energies=[-1.0, -0.8], vectors=[[0.,0.,0.],[1.,0.,0.],
                    [0.,0.25,0.],[0.,-0.25,0.]], macro_printed=[], rhf=[])

    def test_sign_and_reverse(self):
        base = self.example()
        other = deepcopy(base)
        other["vectors"][2][1] *= -1
        self.assertTrue(audit.compare(base, other)["failed"])
        other["vectors"][3][1] *= -1
        self.assertEqual(audit.compare(base, other)["phase"], -1)
        self.assertFalse(audit.compare(base, other)["failed"])

    def test_atomic_norm_absolute_and_relative(self):
        base = self.example()
        other = deepcopy(base)
        other["vectors"][0] = [8.e-9, 8.e-9, 0.]
        self.assertEqual(audit.compare(base,other)["by_quantity"]["force 0 0"], "over_target")
        other["vectors"][0][1] = 0.
        self.assertEqual(audit.compare(base,other)["vector_counts"], [4,0,1])
        base["vectors"][1][0] = 10.
        other["vectors"][1][0] = 10.+2.e-8
        self.assertFalse(audit.compare(base,other)["failed"])

    def test_missing_different_input_and_gap(self):
        base = self.example()
        other = deepcopy(base)
        other["energies"] = [-1.+8.e-10, -.8-8.e-10]
        self.assertEqual(audit.compare(base,other)["by_quantity"]["energies"], "over_target")
        other["physical_input"] = []
        self.assertIn("different physical inputs",audit.compare(base,other)["failed"])
        other["vectors"] = None
        self.assertIn("incomplete",audit.compare(base,other)["failed"])

    def test_reference_gap(self):
        a = self.example()
        b = deepcopy(a)
        a["reference"] = [-7., -6.]
        self.assertIn("incomplete CAS reference", audit.compare(a,b)["failed"])
        b["reference"] = [-7.+7.e-10, -6.-7.e-10]
        self.assertEqual(audit.compare(a,b)["by_quantity"]["CAS energies"], "over_target")

    def test_options(self):
        call = job("water","xms","audit",1.e-13,"off",restart=True,df=True)["bagel"][-1]
        cas = call["method"][0]
        self.assertEqual(cas["algorithm"],"noopt")
        self.assertNotIn("active",cas)
        self.assertEqual(cas["smith_opt"],cas["smith"]["smith_opt"])
        self.assertTrue(cas["smith_opt"]["gpu_verify"])
        self.assertTrue(cas["casscf_opt"]["gpu"]["response"])
        self.assertFalse(cas["casscf_opt"]["gpu"]["enabled"])
        self.assertEqual(len(call["grads"]),4)


if __name__=="__main__":
    unittest.main()
