# SPDX-License-Identifier: GPL-3.0-or-later
"""Spatial derivatives in PySCF AO order, with optional GPU4PySCF."""
import numpy as np


class DeviceIP:
    """GPU Rys derivative panels. Only d/d r_1 is independent.

    The integral library packs nonzero Cartesian pairs and reorders the
    auxiliary shells within each batch. Unpack one batch at a time and
    apply both basis transformations before exposing any AO indices.
    """
    def __init__(self, mol, aux, chunk, *, include_nuclei=False):
        import cupy as cp
        from gpu4pyscf.df import int3c2e_bdiv as lib
        from pyscf import gto

        l, k = max(mol._bas[:, gto.ANG_OF]), max(aux._bas[:, gto.ANG_OF])
        if l > lib.LMAX or k > lib.L_AUX_MAX:
            raise NotImplementedError("angular momentum exceeds the GPU derivative kernel")
        self.xp, self.n, self.q = cp, mol.nao, aux.nao
        self.include_nuclei = include_nuclei
        # Use one AO-pair setup for both the DF basis and the point-charge
        # integrals. The latter are retained once even when DF is streamed.
        if include_nuclei:
            if (mol._pseudo or mol.has_ecp() or mol.omega or
                    np.any(mol._atm[:, gto.NUC_MOD_OF] != gto.NUC_POINT)):
                raise NotImplementedError("GPU core derivatives require point nuclei")
            aux = gto.conc_mol(aux, gto.fakemol_for_charges(mol.atom_coords()))
        self.opt = opt = lib.Int3c2eOpt(mol, aux).build(tril=False)
        # Bound the Cartesian intermediates separately from the final AO panel.
        shell = (k+1)*(k+2)//2
        batch = max(shell, int(chunk*(mol.nao/opt.mol.nao)**2/4))
        if batch > chunk:
            raise NotImplementedError("auxiliary panel cannot hold a Cartesian shell")
        self.evaluate, order, offsets = lib._int3c2e_ip1_evaluator(
            opt, lib.int3c2e_scheme_ip1(0., 27), batch)
        self.address = opt.pair_and_diag_indices(cart=True, original_ao_order=False)[0]
        coef = opt.auxmol.ctr_coeff
        ordered = cp.empty_like(coef)
        ordered[order] = coef
        rows = [ordered[a:b] for a, b in zip(offsets, offsets[1:])]
        support = cp.stack([cp.any(x != 0, axis=0) for x in rows])
        if not bool(cp.all(support.sum(axis=0) == 1)):
            raise NotImplementedError("auxiliary contraction spans multiple derivative panels")
        # Only panel sizes are needed on the host. Avoid a synchronizing
        # nonzero operation for every shell group and auxiliary type.
        ids = cp.nonzero(support)[1]
        counts = cp.asnumpy(cp.stack((support[:, :self.q].sum(axis=1),
                                      support.sum(axis=1)), axis=1))
        self.groups = []
        start = 0
        for row, (naux, width) in zip(rows, counts):
            idx = ids[start:start+width]
            self.groups.append((idx[:naux], idx[naux:]-self.q, row[:, idx]))
            start += width

    def _panel(self, i, coeff):
        cp, nc = self.xp, self.opt.mol.nao
        x = self.evaluate(i) @ coeff
        pairs = cp.zeros((3, nc**2, coeff.shape[1]))
        pairs[:, self.address] = x
        del x
        full = cp.ascontiguousarray(pairs.transpose(2, 0, 1)).reshape(-1, nc, nc)
        del pairs
        y = self.opt.mol.apply_CT_mat_C(full)
        return y.reshape(-1, 3, self.n, self.n)

    def panels(self):
        for i, (ids, _, coeff) in enumerate(self.groups):
            if len(ids):
                yield ids, self._panel(i, coeff[:, :len(ids)]).transpose(0, 2, 3, 1)

    def resident(self):
        result = self.xp.empty((self.q, self.n, self.n, 3))
        for ids, panel in self.panels():
            result[ids] = panel
            del panel
        return result

    def prepare(self, mol, owners, stream):
        """Compute nuclear attraction, kinetic, overlap and nuclear repulsion.

        For V_A = -Z_A / |r-R_A| the charge-center derivative equals the
        sum of the two electronic spatial derivatives. The moving AO basis
        contributes their negative on its own atom, including kinetic energy.
        """
        if not self.include_nuclei:
            raise ValueError("point-charge integrals were not requested")
        from gpu4pyscf.pbc.gto.int1e import int1e_ipkin, int1e_ipovlp
        cp, n = self.xp, self.n
        raw = None if stream else cp.empty((self.q, n, n, 3))
        core = cp.empty((mol.natm, 3, n, n))
        for i, (ids, centers, coeff) in enumerate(self.groups):
            if stream and not len(centers):
                continue
            panel = self._panel(i, coeff[:, len(ids):] if stream else coeff)
            if not stream and len(ids):
                raw[ids] = panel[:len(ids)].transpose(0, 2, 3, 1)
            if len(centers):
                core[centers] = panel[-len(centers):]
            del panel
        z = cp.asarray(mol.atom_charges(), dtype=cp.float64)
        core *= -z[:, None, None, None]
        h = int1e_ipkin(mol) + core.sum(axis=0)
        core[owners, :, cp.arange(n)] -= h.swapaxes(0, 1)
        core = core + core.swapaxes(2, 3)
        r = cp.asarray(mol.atom_coords())
        dr = r[:, None, :] - r
        r2 = (dr*dr).sum(axis=2)
        r2.ravel()[::len(z)+1] = 1.
        enuc = ((-z[:, None]*z/(r2*cp.sqrt(r2)))[:, :, None]*dr).sum(axis=1)
        return raw, enuc, core, int1e_ipovlp(mol)


def host_ip(mol, aux):
    from pyscf import df
    x = df.incore.aux_e2(mol, aux, intor="int3c2e_ip1", comp=3, aosym="s1")
    return np.ascontiguousarray(x.transpose(3, 1, 2, 0))
