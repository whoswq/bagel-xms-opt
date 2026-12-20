// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

namespace bagel { namespace gpu {

// Host views in RotFile and DF cache order. active() retains its updated
// diagonal on the device until finish() consumes the projected sources.
class CasCIDenom {
 public:
  virtual ~CasCIDenom() = default;
  virtual void fock(int c,int a,int v,const double* fc,const double* fa,
                    const double* rdm1,double* denom) = 0;
  virtual void active(int c,int a,int v,int q,const double* aa,const double* aag,
                      const double* rdm1,const double* rdm2,const double* mcaa,
                      const double* gav,const double* denom,double* active_sources) = 0;
  virtual void finish(int c,int a,int v,const double* vd,const double* cd,double* denom) = 0;
};

} }
