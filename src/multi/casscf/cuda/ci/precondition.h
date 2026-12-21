// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cfloat>
#include <cmath>

namespace bagel { namespace gpu { namespace ci_dav {

// The Davidson denominator is clamped at -0.1 in double precision.
// Keep both the FP32 input and its reciprocal normal. Near overflow,
// use division so reciprocal rounding cannot change a finite result to inf.
#ifdef __CUDACC__
__host__ __device__
#endif
inline double corrected_step(double r,double den) {
  if (!(den<=-.1 && den>=-1./FLT_MIN && fabs(r)<=DBL_MAX/16.)) return r/den;
#ifdef __CUDA_ARCH__
  const double inv=__frcp_rn(float(den));
#else
  const double inv=1.f/float(den);
#endif
  // One Newton step squares the seed's relative error. Keep the residual
  // and the correction vector in FP64, including for tiny residuals.
  return r*fma(inv,fma(-den,inv,1.),inv);
}

} } }
