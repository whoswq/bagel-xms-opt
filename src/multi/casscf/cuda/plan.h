// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace bagel {
namespace gpu {
namespace plan {

// Decide once, before forming a macro-step's preconditioner. Never change
// the operator underneath a Krylov solve. The gradient and state energies
// come from the outer solve, not the mixed products being judged.
enum class TrialGuard { none, predicted, final_step, gap, rejected, stalled, invalid, denominator, unsupported };
inline const char* guard_name(TrialGuard g) {
  switch (g) {
    case TrialGuard::none: return "progress";
    case TrialGuard::predicted: return "predicted";
    case TrialGuard::final_step: return "tail";
    case TrialGuard::gap: return "gap";
    case TrialGuard::rejected: return "trust";
    case TrialGuard::stalled: return "stalled";
    case TrialGuard::invalid: return "invalid";
    case TrialGuard::denominator: return "denominator";
    default: return "unsupported";
  }
}

struct TrialPolicy {
  double previous=0.;
  int slow=0;
  bool tail=false;
  bool cumulative_recovery=false;
  double contraction=1.;
  TrialGuard select(double rms,double target,const std::vector<double>& energies,
                    bool rejected) {
    if (!std::isfinite(rms) || !(rms>=0.) || !std::isfinite(target) ||
        !(target>0.) || energies.empty()) return TrialGuard::invalid;
    const double ratio=previous>0. ? rms/previous : 0.;
    previous=rms;
    // A single increase is normal on a change of orbital model. Two
    // consecutive weak steps or one severe increase warrant a retry at
    // the higher precision. Require clear progress before switching back.
    if (ratio<.75) slow=0;
    else if (ratio>=.95) ++slow;
    if (ratio>=4. || rejected) slow=2;
    // Steady but modest progress can leave the solver in protected
    // precision indefinitely. Optionally accept the same decrease over
    // several consecutive healthy steps. Restart after any weak step.
    if (cumulative_recovery && slow>=2 && !rejected && ratio>=.75 && ratio<.95) {
      contraction*=ratio;
      if (contraction<.75) {
        slow=0;
        contraction=1.;
      }
    } else contraction=1.;
    const bool entered=!tail && rms<=10.*target;
    tail=tail || entered;
    if (rejected) return TrialGuard::rejected;
    if (slow>=2) return TrialGuard::stalled;
    // Compare gaps in Eh, independent of the common core energy shift.
    // The outer eigensolver may track states out of energy order.
    const double gap_floor=std::max(10.*target,64.*std::numeric_limits<float>::epsilon());
    for (size_t i=0;i<energies.size();++i) {
      if (!std::isfinite(energies[i])) return TrialGuard::invalid;
      for (size_t j=0;j<i;++j)
        if (std::abs(energies[i]-energies[j])<=gap_floor) return TrialGuard::gap;
    }
    // In the final decade, allow at most one more inexact step if
    // the measured contraction predicts a gradient well inside tolerance.
    // The next true outer gradient must confirm it, or the tail stays
    // protected, even if the gradient rebounds above the final decade.
    if (entered && ratio>0. && ratio*rms<.5*target) return TrialGuard::predicted;
    if (tail) return TrialGuard::final_step;
    return TrialGuard::none;
  }
};

// Check the assembled host diagonal, already needed by the optimizer.
// Cancellation in a small denominator can amplify single-precision noise.
inline bool fragile_diagonal(const double* d,size_t len) {
  const double floor=64.*std::numeric_limits<float>::epsilon();
  for (size_t i=0;i<len;++i)
    if (!std::isfinite(d[i]) || std::abs(d[i])<=floor) return true;
  return false;
}

// The AO square and the combined Q/orbital index must fit the int
// dimensions passed to BLAS. Check before forming c+a or q*(c+a).
inline bool valid_df_dimensions(int n,int q,int c,int a) {
  return n>0 && n<=INT_MAX/n && q>0 && c>0 && c<n && a>0 && a<n-c && q<=INT_MAX/(c+a);
}

// X(Q,i,mu) is dead after term 2. Its first Q*o*o entries are
// reserved for checking the projection, then for the active response
// and the two traces. Additional disjoint slots hold S and P. Keep
// enough independent space for the macro-step users of both buffers.
struct ResponseStorage {
  size_t slot, tmp, swapped;
  bool reuse_p, reuse_s;
};
inline ResponseStorage response_storage(int n,int q,int c,int a,size_t panel_floor) {
  if (!valid_df_dimensions(n,q,c,a)) return {};
  const int o=c+a;
  const size_t qo=size_t(q)*o, full=qo*o, nn=size_t(n)*n;
  const size_t slot=(full+31)/32*32; // 256-byte alignment
  const size_t slots=qo*n/slot;
  ResponseStorage r{slot,full,full,false,false};
  if (slots>=2) {
    // Source projection uploads C/V and downloads at most o or 2a
    // columns for any given batch. It never needs the full S tensor.
    r.swapped=std::min(full,size_t(std::max(c,n-o))*std::max(n,2*a));
    r.reuse_s=r.swapped<full;
  }
  // If the large active factors might reside in tmp instead of panel,
  // preserve the original macro-step capacity for that orientation.
  if (slots>=3 && panel_floor>=size_t(q)*a*(n+a)) {
    const size_t sources=std::max(size_t(c+2*a),std::min<size_t>(65535,qo*n/nn));
    r.tmp=std::min(full,std::max({size_t(q)*sources,size_t(n)*(n+a),size_t(a)*a*c}));
    r.reuse_p=r.tmp<full;
  }
  return r;
}

// Plan in doubles, after charging the RHF lease against the device limit.
// A zero batch means the mandatory storage does not fit. Optional caches
// are chosen later, after allocating these arrays and probing the device.
struct ResidentLayout {
  ResponseStorage storage{};
  size_t fixed=0, panel=0, saved=0;
  int batch=0, source_batch=0;
  bool ozaki=false;
};
inline ResidentLayout resident_layout(int n,int q,int c,int a,size_t budget,bool use_ozaki) {
  if (!valid_df_dimensions(n,q,c,a)) return {};
  const int o=c+a;
  const size_t qo=size_t(q)*o, nn=size_t(n)*n, aa=size_t(a)*a;
  if (qo<size_t(n)) return {};  // X must also hold one unpacked AO square.
  const size_t pairs=size_t(n)*(n+1)/2, slab=size_t(q)*n;
  const size_t minimum=std::max(slab,nn), max_batch=std::min(n,256);
  // Size the panel conservatively before reclaiming response storage.
  // The chosen aliases may depend on this lower bound.
  ResidentLayout r;
  r.fixed=pairs*q+2*qo*n+3*qo*o+2*size_t(n)*o+aa+aa*aa;
  const size_t spare=budget>r.fixed ? (budget-r.fixed)/(use_ozaki ? 2 : 1) : 0;
  const size_t floor=std::max(nn,slab*std::min(max_batch,spare/slab));
  r.storage=response_storage(n,q,c,a,floor);
  r.saved=2*qo*o-r.storage.tmp-r.storage.swapped;
  r.fixed-=r.saved;
  if (budget<r.fixed || budget-r.fixed<minimum) return {};
  // Reserve a second panel for GEMMul8 only if both fit.
  size_t available=budget-r.fixed;
  r.ozaki=use_ozaki && available/2>=minimum;
  if (r.ozaki) available/=2;
  r.batch=int(std::min(max_batch,available/slab));
  r.panel=std::max(slab*r.batch,nn);
  r.source_batch=int(std::min<size_t>({r.panel/pairs,qo*n/nn,qo*o/q,65535}));
  return r;
}

// Retain the two response slabs. Replace the device triangle with a
// second panel as large as the first, one for the packed Q stripe, one
// for its AO expansion. All contractions along Q remain complete.
inline ResidentLayout streamed_layout(int n,int q,int c,int a,size_t budget,size_t host_bytes) {
  if (!valid_df_dimensions(n,q,c,a)) return {};
  const size_t triangle=size_t(n)*(n+1)/2*q;
  if (triangle>host_bytes/sizeof(double) || budget>std::numeric_limits<size_t>::max()-triangle)
    return {};
  auto r=resident_layout(n,q,c,a,budget+triangle,true);
  if (!r.ozaki || r.panel>=triangle) return {};
  r.fixed=r.fixed-triangle+r.panel;
  r.ozaki=false;
  return r;
}

// Device rates are measured, in GFLOP/s and GB/s. Each candidate describes
// the same exact contraction, with packed AO pairs p and auxiliary index Q:
//      diag(X^T S X) = D_X(p,i)^T L(p,Q) W(Q,s).
// V and C share the active Gamma sources. Cost their union only once.
inline bool valid_rate(double t) { return t>0. && std::isfinite(t); }

struct Hardware {
  int sm=1;
  size_t l2=0;
  double bandwidth=0, fp64=0, ozaki=0;
  double launch_us=0, int8=0;  // empty-kernel interval and dense INT8 GOP/s
  bool valid_latency() const { return launch_us>=0. && std::isfinite(launch_us); }
  double cost(int m,int n,int k) const {
    double flops=2.*m*n*k;
    double in=double(m)*k+double(n)*k, out=double(m)*n;
    double bytes=8.*(in+out);
    // If a device sample is unavailable, rank by FLOPs. The numerical
    // backend still checks the actual kernel for the winning path.
    if (!valid_rate(fp64) || !valid_rate(bandwidth)) return flops;
    double t=std::max(flops/fp64,bytes/bandwidth);
    if (valid_rate(ozaki) && k>=32 && n>1) {
      // 18 INT8 planes are both written and read. Estimate the lower
      // bound before additional library-specific reconstruction traffic.
      double encoded=bytes+36.*in;
      t=std::min(t,std::max(flops/ozaki,encoded/bandwidth));
    }
    return t;
  }
};

// Include the two casts and their launch costs when comparing a
// single-precision preconditioner GEMM against the calibrated dense path.
inline bool prefer_single(const Hardware& hw,double fp32,int rows,int cols,int k) {
  if (!valid_rate(fp32) || !valid_rate(hw.fp64) || !valid_rate(hw.bandwidth) || !hw.valid_latency() ||
      rows<1 || cols<1 || k<1) return false;
  const double input=(double(rows)+cols)*k, out=double(rows)*cols;
  const double cast=12.*input/hw.bandwidth;
  const double multiply=std::max(2.*out*k/fp32,4.*(input+out)/hw.bandwidth);
  return cast+multiply+2.e3*hw.launch_us<hw.cost(rows,cols,k);
}

// Screen once before starting the outer iteration. If even one
// active-space pair contraction outweighs the entire DF half-transform,
// a change in Davidson/Schur work can erase the gain from a faster HVP.
// Compare lower bounds in ns using the measured device rates. Leave
// the regular operator unchanged for these CI-dominated jobs.
inline bool df_trial_candidate(const Hardware& hw,int n,int q,int occ,int active,
                               size_t rows,int states) {
  if (!valid_rate(hw.fp64) || !valid_rate(hw.bandwidth) ||
      n<1 || q<1 || occ<1 || active<1 || states<1) return false;
  const double pairs=double(active)*(active+1.)*.5;
  const double elements=double(rows)*states*pairs;
  const double ci=std::max(2.*elements*(pairs+1.)/hw.fp64,32.*elements/hw.bandwidth);
  const double df=std::max(2.*q*n*n*occ/hw.fp64,8.*q*n*(double(n)+occ)/hw.bandwidth);
  return df>ci;
}

// One T -> L T trial. Rates in G/s, traffic in bytes. Model separate
// sequential kernels, not just a roofline on their combined work. The
// paired timer on real panels corrects for shape, occupancy and CRT cost.
struct HalfLayout {
  int width=0, pitch=0, cached=0, tile=8;
  size_t stride=0;  // aligned bytes per independently reusable A panel
  bool fused=false;
  double estimate_ms=0, measured_ms=0;

  bool fully_cached(int q) const { return q>0 && width*cached==q; }

  // Direct evaluation must beat a warm cache if every panel fits.
  // With partial coverage it can also serve just the uncached tail.
  double direct_baseline_ms(int q,double cached_ms) const {
    if (!valid_rate(measured_ms)) return 0.;
    if (!fully_cached(q)) return measured_ms;
    return valid_rate(cached_ms) ? std::min(measured_ms,cached_ms) : 0.;
  }
};

inline double roof_ms(const Hardware& h,double bytes,double work,double rate,int launches) {
  if (!valid_rate(h.bandwidth) || !h.valid_latency() || (work>0 && !valid_rate(rate)))
    return std::numeric_limits<double>::infinity();
  return std::max(bytes/h.bandwidth,work>0 ? work/rate : 0.)*1.e-6+launches*h.launch_us*.001;
}

// Fit the cost of a wave of 32-row CTAs to the measured direct product
// and CRT. Strip kernels restore in the same CTA. Count partial waves at each
// panel boundary, including the short tail. The trial is packed only once.
inline double direct_ms(const Hardware& h,int q,int n,int width,int resident,
                        int sample,double ms,int strip=0) {
  if ((strip && strip!=2 && strip!=4) || width<1 || sample<1 || !valid_rate(ms) ||
      n<1 || q<1 || h.sm<1 || resident<1 || !h.valid_latency())
    return std::numeric_limits<double>::infinity();
  const size_t wave=size_t(h.sm)*resident;
  auto waves=[&](int b) {
    const size_t blocks=strip ? ((size_t(n)+32/strip-1)/(32/strip))*((size_t(b)+strip-1)/strip)
                              : (size_t(b)*n+31)/32;
    return (blocks+wave-1)/wave;
  };
  const double launch=(strip ? 1 : 2)*h.launch_us*.001;
  const double step=std::max(0.,ms-launch)/waves(sample);
  return (1+(q-1)/width)*launch+step*((q/width)*waves(width)+waves(q%width));
}

// Roofline screen for overlapping panel j's CRT with panel j+1's IMMA.
// This is a logical traffic model, not a DRAM counter. Charge a second
// 8-byte gather for the other orientation of off-diagonal AO pairs.
// The packed trial is shared across CTAs; repeated cache accesses,
// integer encoding and resource contention are resolved by a paired run.
struct Overlap {
  double intensity=0, balance=0, compute_ms=0, memory_ms=0, restore_ms=0, slack_ms=0;
  bool probe=false;
};
inline Overlap overlap(const Hardware& h,int n,int q,int cols,int width,int pitch,int padded) {
  Overlap r;
  if (n<1 || q<1 || cols<1 || width<1 || width>q || pitch<n || padded<cols ||
      !valid_rate(h.bandwidth) || !valid_rate(h.int8) || !h.valid_latency()) return r;
  const double rows=double(n)*width, outputs=rows*cols;
  const double ops=26.*std::ceil(rows/32.)*32.*pitch*padded;
  const double bytes=8.*rows*n+2.*rows+13.*pitch*padded+13.*outputs;
  r.intensity=ops/bytes;
  r.balance=h.int8/h.bandwidth;
  r.compute_ms=ops/h.int8*1.e-6;
  r.memory_ms=bytes/h.bandwidth*1.e-6;
  r.restore_ms=21.*outputs/h.bandwidth*1.e-6;
  r.slack_ms=std::max(0.,std::min(r.restore_ms,r.compute_ms-r.memory_ms));
  // Require enough full panels to reuse both buffers. Two event
  // dependencies must also fit in the potential savings per panel.
  r.probe=q/width>=3 && r.slack_ms>2*h.launch_us*.001;
  return r;
}

inline HalfLayout half_layout(const Hardware& h,int q,int n,int k,int width,int pitch,
                              int padded_rows,size_t stride,size_t available,bool fused) {
  HalfLayout out;
  out.estimate_ms=std::numeric_limits<double>::infinity();
  if (n<1 || k<1 || width<1 || width>q || pitch<n || !stride || padded_rows<double(n)*width) return out;
  out.width=width;
  out.pitch=pitch;
  out.fused=fused;
  out.stride=stride;
  // Cache whole, identically shaped panels only. The last short panel
  // uses a different residue-plane stride and is always streamed.
  out.cached=int(std::min<size_t>(q/width,available/stride));
  if (!valid_rate(h.bandwidth) || !valid_rate(h.int8) || !h.valid_latency()) return out;
  const int calls=1+(q-1)/width;
  const double a=13.*pitch*padded_rows, b=13.*pitch*k;
  const double c=double(padded_rows)*k;
  const double scale=double(q)/width;
  const double encoding=roof_ms(h,8.*n*n*width+a,0,0,1);
  const double multiply=roof_ms(h,a+b+52.*c,26.*c*pitch,h.int8,fused?1:4);
  // Minimum CRT traffic: thirteen INT32 results read and one double
  // written. The library path also reads and writes a transposed slab.
  const double finish=roof_ms(h,(fused?60.:76.)*c,0,0,fused?1:5);
  const double overhead=h.launch_us*.001*(fused?3:10);
  out.estimate_ms=(scale-out.cached)*encoding+scale*(multiply+finish)+(calls-scale)*overhead;
  return out;
}

// GEMMul8 repacks both operands for each output tile. Minimize the
// number of encoded elements, including rereads of the other operand.
// Keep the scratch limits independent of the device model. The caller
// also checks the library's exact workspace and may retile further.
struct Tile { int rows, cols; };
inline Tile encoding_tile(int m,int n,int k) {
  if (m<1 || n<1 || k<1) return {};
  const int max_side=std::max(1,(1<<27)/k), area=1<<24;
  Tile best{1,1};
  double minimum=std::numeric_limits<double>::infinity();
  for (int nc=std::min({n,max_side,area});nc;nc/=2) {
    int mr=std::min({m,max_side,area/nc});
    int ni=1+(m-1)/mr, nj=1+(n-1)/nc;
    double elements=(double(m)*nj+double(n)*ni)*k;
    if (elements<minimum) {
      minimum=elements;
      best={mr,nc};
    }
  }
  return best;
}

struct Projection {
  int left=0;   // bit 0: contract virtual densities first, bit 1: closed
  int tile=0;
  int source_tile=0; // packed densities can follow the shared L W panel
  double cost=std::numeric_limits<double>::infinity();
  std::array<double,4> scores{};
};

inline Projection choose(const Hardware& hw,int p,int q,int c,int a,int nv,
                         size_t panel_elems,int capacity,int io_capacity=0) {
  Projection best;
  best.scores.fill(best.cost);
  if (p<1 || q<1 || c<1 || a<1 || nv<1 || a>(INT_MAX-c)/2 || capacity<1 || io_capacity<0)
    return best;
  const int o=c+a;
  for (int mask=0;mask<4;++mask) {
    // W columns [CC, Gamma, gamma]. Either group can require Gamma.
    int shared=mask==0 ? o+a : (mask==1 ? 2*a : (mask==2 ? o : 0));
    int cap=mask ? int(std::min<size_t>(capacity,panel_elems/q)) : capacity;
    if (!cap || size_t(shared)*p>panel_elems) continue;
    // D and L W are disjoint. If the tail fits more rows than the
    // ordinary trial buffer, avoid re-encoding L W on each D block.
    const int source_cap=std::max(capacity,int(std::min<size_t>(io_capacity,
                                             panel_elems/p-shared)));
    double cost=shared ? hw.cost(p,shared,q) : 0.;
    auto group=[&](int len,int cols,bool left) {
      const int width=left ? cap : source_cap;
      int parts=1+(len-1)/width, tile=1+(len-1)/parts;
      for (int j=0;j<len;) {
        int b=std::min(tile,len-j);
        if (left) cost+=hw.cost(q,b,p)+hw.cost(b,cols,q);
        else cost+=hw.cost(b,cols,p);
        j+=b;
      }
    };
    group(nv,o,mask&1);
    group(c,2*a,mask&2);
    best.scores[mask]=cost;
    if (cost<best.cost) {
      best.left=mask;
      best.tile=cap;
      best.source_tile=source_cap;
      best.cost=cost;
    }
  }
  return best;
}
} // namespace plan
} // namespace gpu
} // namespace bagel
