# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase-wise memory estimates for coupled response and AO derivatives."""
import numpy as np

from ..common.df import device_budget, workspace_bytes


class Work:
    """Plan peak buffers by phase. Retain the independent derivative tensor when possible."""
    def __init__(self, xp, point, nd, o, max_mib):
        self.xp = xp
        q, n, _ = point.data['df'].shape
        a = point.data['nact']
        d, m = point.data['ci'].shape
        v = (d-m)*m
        cap = workspace_bytes(xp, max_mib, reuse_pool=True)//8
        graph = 4*a*a*d*min(d, a*a*m)+8*d*d
        no = nd-v
        # Keep the full route when the three smaller eigensystems would
        # save less than half of the cubic work of the original solve.
        self.eliminate = (xp is not np and no > 0 and v > 0 and
                          2*(no**3+(d-m)**3+m**3) <= nd**3)
        system = no*nd+(d-m)**2+m**2 if self.eliminate else nd**2
        # The orbital Hessian, transition panel and linear factorization
        # peak at different times. Only the occupied integral block, DF,
        # CI complement and, in later stages, OO block carry across phases.
        permanent = q*n*n+q*q+n*o**3+3*d*d+o**4
        transition = 3*v*a**4+no**2
        factor_storage = (a*a+a**4)*v+no*nd
        build = max(graph+transition, 7*(n*o)**2+2*no**2+4*o**4,
                    transition+n*o*v+2*no*v)
        setup = permanent+max(build, 6*system+factor_storage)
        fixed = (4*q*q+(3*point.mol.natm+12)*n*n+q*n*n+
                 o**4+2*d*d+(a*a+a**4)*v)
        self.per_rhs = 6*q*n*n+5*q*q+3*n*o**3+20*n*n+5*nd
        self.dense_fits = max(6*nd**2+permanent+factor_storage, fixed+2*nd**2+self.per_rhs+3*q*n*n) <= cap
        base = 2*(max(nd**2, system) if self.dense_fits else system)+fixed
        # When the transition two-RDM or the full CI orthogonal frame
        # dominates, keep the orbital block and use projected CSF products.
        # If direct factorization fits, we can still contract GUGA images
        # before transforming them to Q. Compare the actual intermediate sizes.
        self.projected = v > 0 and no > 0 and (setup > cap or base+self.per_rhs > cap)
        self.contract_first = (xp is not np and not self.projected and no > 0
                               and v*a**4 > (a*(n-a)+3*a*a)*d*m)
        self.image_width = min(n-a, max(1, cap//(32*a*d)))
        if self.projected:
            nc = m*d
            mixed = (a*(n-a)+2*a*a)*nc
            physical = 4*q*q+(3*point.mol.natm+12)*n*n+q*n*n+o**4
            base = physical+2*no**2+mixed+4*nc
            setup = physical+n*o**3+max(7*(n*o)**2+2*no**2+4*o**4,
                                         4*a*d*self.image_width+mixed+3*no**2+4*n*a*d,
                                         7*no**2+mixed)
            self.per_rhs += (3*a*a+16)*nc
        self.stream = xp is not np and base+self.per_rhs+3*q*n*n > cap
        # Only one of the two legs is independent. Leave half of the
        # remaining space for batched adjoints, even at small budgets.
        self.chunk = min(q, max(1, (cap-base-self.per_rhs)//(6*n*n))) if self.stream else q
        reserved = base+3*self.chunk*n*n
        if max(setup, reserved+self.per_rhs) > cap:
            raise MemoryError("dense CSF reference/response exceeds the working memory limit")
        self.batch = (cap-reserved)//self.per_rhs
        self.info = dict(backend="cpu" if xp is np else "cuda", fallback=None,
                         contracted_images=self.projected or self.contract_first,
                         budget_bytes=8*cap, resident_estimate_bytes=8*(base if self.stream else reserved),
                         h2d_bytes=0, d2h_bytes=0, seed_h2d_bytes=0, stream_h2d_bytes=0,
                         df_derivatives_resident=not self.stream, auxiliary_block=self.chunk,
                         rhs_limit=self.batch, solves=0)

    def load(self, x, kind=None):
        out = self.xp.asarray(x)
        if self.xp is not np and not isinstance(x, self.xp.ndarray):
            self.info['h2d_bytes'] += out.nbytes
            if kind:
                self.info[kind+'_h2d_bytes'] += out.nbytes
        return out

    def width(self, count):
        size = min(count, self.batch)
        if self.xp is not np:
            if self.projected:
                # Repeated narrow products use up to sixteen columns
                # per register strip. Balance the final partial batch.
                size = min(size, 16)
                if size:
                    blocks = (count+size-1)//size
                    size = (count+blocks-1)//blocks
            size = min(size, device_budget(self.xp, reuse_pool=True)//(8*self.per_rhs))
        if not size:
            raise MemoryError("insufficient working memory for one CP right-hand side")
        return size
