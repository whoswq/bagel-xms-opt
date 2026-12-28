# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent derivatives of a tiny spin-adapted molecular Hamiltonian."""
import unittest

import numpy as np

from ._oracle import _graph, fixture, oracle
from .derivatives import cartesian, direction
from .solver import solve


def _path(d):
    """Exact CAS response to variation of h, DF, and nuclear repulsion."""
    rng = np.random.default_rng(481)
    dh = rng.normal(size=d["h1"].shape)*.12
    db = rng.normal(size=d["df"].shape)*.025
    dn = -.13
    dh += dh.T
    db += db.swapaxes(1, 2)
    m = d["ci"].shape[1]
    h, e, rows, _, _ = _graph(d)
    vals, q = np.linalg.eigh(h[np.ix_(rows, rows)])
    def lift(b):
        return np.einsum("ij,ijuv->uv", b, e)
    delta = lift(dh)
    for b, v in zip(d["df"], db):
        x, y = lift(b), lift(v)
        delta += (x@y + y@x - lift(b@v + v@b))*.5
    dv = q.T @ delta[np.ix_(rows, rows)] @ q
    gap = vals[None, :] - vals[:, None]
    rot = np.divide(dv, gap, out=np.zeros_like(dv), where=gap != 0.)
    tangent = dict(h1=dh, df=db, enuc=dn, ci=q@rot[:, :m], connection=dh*0.)
    def moved(t):
        pert = dict(d, df=d["df"]+t*db, h1=d["h1"]+t*dh, enuc=d["enuc"]+t*dn)
        cas = _graph(pert)[0][np.ix_(rows, rows)]
        w, x = np.linalg.eigh(cas)
        x = x[:, :m]*np.sign(np.diag(d["ci"].T @ x[:, :m]))
        return dict(pert, e_cas=w[:m], ci=x)
    return tangent, moved


class TangentTest(unittest.TestCase):
    def test_cartesian_and_cached_pair(self):
        from types import SimpleNamespace
        d = fixture(2, 2, 2, 2)
        t, _ = _path(d)
        w = np.array([[1., 0., -.85]])
        def source(v):
            return {key: x*np.vdot(v, w) for key, x in t.items()}
        xyz = cartesian(SimpleNamespace(data=d, natm=1, direction=source))
        v = direction(d, t)
        for key in ("gradients", "nac", "numerator", "nac_pt1"):
            np.testing.assert_allclose(xyz[key], v[key][..., None, None]*w,
                                       rtol=0., atol=1.e-12)

    def test_all_sectors_and_overlap(self):
        for args, three in [((1, 3, 4, 1), "no2b"), ((1, 3, 4, 1), "full"),
                            ((2, 2, 2, 2, 1), "no2b"), ((0, 2, 2, 1), "no2b")]:
            d = fixture(*args)
            t, moved = _path(d)
            v = direction(d, t, three_body=three)
            dt = 1.e-5
            samples = [moved(h) for h in (-dt, dt)]
            l, r = (solve(x, three_body=three) for x in samples)
            def check(value, x, y):
                np.testing.assert_allclose(value, (y-x)/(2*dt), rtol=0., atol=2.e-8)
            for k in v["sectors"]:
                check(v["sectors"][k], l["sectors"][k], r["sectors"][k])
            check(v["dh0"], l["h0"], r["h0"])
            check(v["dheff"], l["heff"], r["heff"])
            check(v["gradients"], l["energies"], r["energies"])
            center = d["ci"] @ v["vectors"]
            def overlap(i, ref):
                s = center.T @ samples[i]["ci"] @ ref["vectors"]
                return s*np.sign(np.diag(s))
            check(v["nac"], overlap(0, l), overlap(1, r))

    def test_external_pt1(self):
        d = fixture(1, 3, 4, 1)
        omega = np.random.default_rng(119).normal(size=d["h1"].shape)
        omega -= omega.T
        t = {k: 0.*d[k] for k in ("h1", "df", "ci", "enuc")}
        v = direction(d, dict(t, connection=omega))
        conn, ext = oracle(d, .5, connection=omega)
        r = v["vectors"]
        self.assertGreater(np.linalg.norm(ext), 1.e-4)
        np.testing.assert_allclose(v["nac"], r.T@conn@r, atol=1.e-13)
        np.testing.assert_allclose(v["nac_pt1"], r.T@(conn+ext)@r, atol=1.e-13)

    def test_root_gauge_and_gap(self):
        d = fixture(1, 3, 4, 1)
        t, _ = _path(d)
        ref = direction(d, t)
        q = np.array([[0., -.58], [.58, 0.]])
        gauge = direction(d, dict(t, ci=t["ci"]+d["ci"]@q))
        self.assertGreater(np.linalg.norm(gauge["mixing"]-ref["mixing"]), 1.e-3)
        for key in ("gradients", "nac", "numerator", "nac_pt1"):
            np.testing.assert_allclose(gauge[key], ref[key], atol=1.e-12, rtol=0.)
        d = fixture(0, 2, 2, 1, roots=3)
        d = dict(d, h1=d["h1"]*0., df=d["df"]*0., e_cas=np.full(3, d["enuc"]))
        t = dict(h1=np.eye(3), df=d["df"], enuc=0., ci=d["ci"]*0., connection=d["h1"])
        out = direction(d, t)
        np.testing.assert_array_equal(out["degenerate"], ~np.eye(3, dtype=bool))
        np.testing.assert_array_equal(np.isnan(out["nac"]), out["degenerate"])
        np.testing.assert_allclose(out["numerator"], 2.*np.eye(3), atol=1.e-13)
        for bad in (dict(t, ci=d["ci"]), dict(t, connection=np.eye(3)),
                    dict(t, h1=np.ones((2, 3))), dict(t, enuc=np.nan)):
            with self.assertRaises(ValueError):
                direction(d, bad)
        with self.assertRaises(ValueError):
            direction(d, t, gap_tol=-1.)


if __name__ == "__main__":
    unittest.main()
