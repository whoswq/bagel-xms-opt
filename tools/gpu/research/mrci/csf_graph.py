# SPDX-License-Identifier: GPL-3.0-or-later
"""Small singlet GUGA blocks for ordered external hole and particle slots.

Orbitals are ordered active, holes, particles. The external slots carry one
electron each. Inserting an empty or a doubly occupied spectator leaves the
spin path, its phase and its local index unchanged. No external orbital label
or multiplicity factor enters these reduced generators.
"""

from math import comb
from operator import index

import numpy as np
from scipy.sparse import csr_matrix, eye

from tools.gpu.research.nevpt2.invariant.csf.graph import Space, generator, generators


class Coupling:
    """Spin couplings for a singlet CAS(ne, a) with up to two holes and particles.

    Dense arrays use output CSFs before input CSFs. The CSR variants stack
    the same matrices vertically in row-major order of the orbital indices.
    """

    def __init__(self, a, ne):
        self.a, self.ne = index(a), index(ne)
        if not 1 <= self.a <= 10 or self.ne % 2 or not 0 <= self.ne <= 2*self.a:
            raise ValueError("expected 1..10 active orbitals and an even active electron count")
        self._spaces = {}
        self._blocks = {}

    def size(self, h, p):
        """Number of CSFs for h+p singly occupied external slots."""
        h, p = index(h), index(p)
        if not (0 <= h <= 2 and 0 <= p <= 2):
            raise ValueError("hole and particle counts must each be in 0..2")
        return self._count(self.ne+h-p, h+p)

    def _count(self, n, external_open):
        d = 0
        for u in range(n % 2, min(n, 2*self.a-n)+1, 2):
            # Choose singly and doubly occupied active orbitals. The remaining
            # spin multiplicity is the Catalan number for all 2m open shells.
            m = (u+external_open)//2
            d += comb(self.a, u)*comb(self.a-u, (n-u)//2)*(comb(2*m, m)//(m+1))
        return d

    def dimension(self, closed, virtual):
        """Count physical CSFs including coincident hole and particle indices."""
        def counts(n):
            # (total excitations, singly occupied sites, spatial multiplicity)
            return ((0, 0, 1), (1, 1, n), (2, 2, comb(n, 2)), (2, 0, n))

        closed, virtual = index(closed), index(virtual)
        if min(closed, virtual) < 0:
            raise ValueError("negative external orbital count")
        return sum(i*j*self._count(self.ne+h-p, u+v)
                   for h, u, i in counts(closed) for p, v, j in counts(virtual))

    def _space(self, n, slots):
        key = n, slots
        if key not in self._spaces:
            # The shared graph accepts three fixed slots. For four slots
            # include the first one in the active prefix and fix it via
            # its number operator. This preserves the original path order.
            if len(slots) == 4:
                s = Space(self.a+1, n+slots[0], slots[1:])
                occ = generator(s, s, self.a, self.a).diagonal()
                rows = np.flatnonzero(occ == slots[0])
            else:
                s = Space(self.a, n, slots)
                rows = np.arange(len(s))
            self._spaces[key] = s, rows
        return self._spaces[key]

    def _matrix(self, nd, dst, ns, src, pairs):
        """Pure GUGA matrix of E_ij with the indicated fixed spatial occupancies."""
        left, rows = self._space(nd, dst)
        right, cols = self._space(ns, src)
        block = generators(left, right, pairs)
        if len(rows) != len(left):
            select = np.arange(len(pairs))[:, None]*len(left) + rows
            block = block[select.ravel()]
        if len(cols) != len(right):
            block = block[:, cols]
        return block

    def active_csr(self, h, p):
        """All active E_ij in row blocks i*a+j."""
        d = self.size(h, p)
        key = 'active', h, p
        if key not in self._blocks:
            n = self.ne+h-p
            slots = (1,)*(h+p)
            pairs = [(i, j) for i in range(self.a) for j in range(self.a)]
            self._blocks[key] = (self._matrix(n, slots, n, slots, pairs)
                                 if d else csr_matrix((0, 0)))
        return self._blocks[key]

    def active(self, h, p):
        """Return E_ij as (a, a, d, d)."""
        d = self.size(h, p)
        return self.active_csr(h, p).toarray().reshape(self.a, self.a, d, d)

    def occupations(self, h, p):
        """Active spatial occupations in the shared BGCSF01 block order."""
        d = self.size(h, p)
        if not d:
            return np.empty((0, self.a), dtype=np.int8)
        n = self.ne+h-p
        s, rows = self._space(n, (1,)*(h+p))
        return np.column_stack([generator(s, s, i, i).diagonal()[rows]
                                for i in range(self.a)]).astype(np.int8)

    def create_csr(self, h, p, kind):
        """Append distinct slots, ordered by active index where applicable."""
        if kind not in ('h', 'p', 'hp'):
            raise ValueError("expected h, p or hp")
        d = self.size(h, p)
        nh, npart = h + ('h' in kind), p + ('p' in kind)
        m = self.size(nh, npart)
        key = 'create', h, p, kind
        if key not in self._blocks:
            src = (1,)*h + (2,)*('h' in kind) + (1,)*p + (0,)*('p' in kind)
            dst = (1,)*(nh+npart)
            i, j = self.a+h, self.a+nh+p
            if kind == 'h':
                pairs = [(t, i) for t in range(self.a)]
            elif kind == 'p':
                pairs = [(j, t) for t in range(self.a)]
            else:
                pairs = [(j, i)]
            self._blocks[key] = (self._matrix(self.ne+nh-npart, dst, self.ne+h-p, src, pairs)
                                 if d and m else csr_matrix((len(pairs)*m, d)))
        return self._blocks[key]

    def create(self, h, p, kind):
        """E_ti ('h'), E_at ('p') or E_ai ('hp'), without repeated-slot factors."""
        op = self.create_csr(h, p, kind)
        if kind == 'hp':
            return op.toarray()
        return op.toarray().reshape(self.a, op.shape[0]//self.a, op.shape[1])

    def swap_csr(self, h, p, kind):
        """Spatial slot exchange: +1 for the singlet pair and -1 for the triplet."""
        d = self.size(h, p)
        if not ((kind == 'h' and h == 2) or (kind == 'p' and p == 2)):
            raise ValueError("two slots of the requested kind are required")
        key = 'swap', h, p, kind
        if key not in self._blocks:
            if not d:
                return csr_matrix((0, 0))
            src = (1,)*(h+p)
            k = 0 if kind == 'h' else h
            dst = src[:k] + (0, 2) + src[k+2:]
            n = self.ne+h-p
            i = self.a+k
            op = self._matrix(n, dst, n, src, [(i+1, i)])
            self._blocks[key] = (op.T @ op - eye(d, format='csr')).tocsr()
        return self._blocks[key]

    def swap(self, h, p, kind):
        """Return E_ij E_ji - I for two equivalent singly occupied slots."""
        return self.swap_csr(h, p, kind).toarray()
