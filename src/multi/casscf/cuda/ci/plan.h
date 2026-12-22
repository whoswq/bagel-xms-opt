// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/multi/casscf/cuda/plan.h>
#include <climits>

namespace bagel { namespace gpu { namespace plan {

// The streamed graph packs 22-bit CSF indices and uses 32-bit offsets.
// Budget the uncompressed projection maps, even if shared blocks later fit.
// Optional occupation caches must fit in the remainder after the DF reserve.
constexpr int streamed_subspace=20;
enum class CiRoute { host, batched, streamed };

inline size_t streamed_bytes(int n,int rows,int ndet,int roots,size_t links,
                             size_t compress,size_t expand) {
  if (n<2 || n>14 || roots<1 || roots>3 || rows<roots || rows>(1<<22) ||
      ndet<rows || !links || links>UINT_MAX || !compress || !expand ||
      compress>UINT_MAX || expand>UINT_MAX) return 0;
  const size_t p=n*(n+1)/2,m=rows,d=ndet,s=roots;
  const size_t graph=4*(m*p+1)+5*links+(p-n+9)*m+(1u<<20);
  const size_t panels=(2*m*p+m+1)*sizeof(double);
  const size_t maps=12*(compress+expand)+8*(m+d+2);
  const size_t solver=8*(m*(2*s*(streamed_subspace+1)+6*s+8)+d*s);
  // Graph setup, library workspaces and transient buffers.
  return (size_t(2)<<30)+graph+panels+maps+solver;
}

inline CiRoute ci_route(size_t available,size_t batched,size_t streamed) {
  if (batched<=available) return CiRoute::batched;
  return streamed && streamed<=available ? CiRoute::streamed : CiRoute::host;
}

// Per-geometry measurements on the first Davidson block. All timings here
// are microseconds. A paired rotation produces both QW and (HQ)W.
struct DavidsonTrial {
  double blas_gram, split_gram, blas_rotate, fused_rotate;
  bool gram_ok, rotate_ok;
};
struct DavidsonPlan {
  bool incremental=false, split=false, fused=false;
};

// A restart reorthogonalizes all Ritz vectors and the pending corrections
// together. Split Gram allocates cap * roots entries per reduction slice.
constexpr int davidson_qr_limit=16;
inline bool restart_davidson(int roots,int active,int cap,bool split,bool mixed) {
  if (mixed || roots<1 || roots>davidson_qr_limit || active<1 || active>roots) return false;
  const int width=roots+active;
  return width<=davidson_qr_limit && width<cap && (!split || width*width<=size_t(cap)*roots);
}

// Use the last measured residual only to select the correction arithmetic.
// Never use a low precision residual to decide convergence.
inline bool dav_trial(double previous,double current,double target) {
  return std::isfinite(current) && current>16.*target && target>0. &&
         (previous==0. || current<previous);
}

inline double launch_margin(const Hardware& h) {
  return valid_rate(h.launch_us) ? h.launch_us : 0.;
}
inline bool prefer_trial(const Hardware& h,double library,double candidate,bool verified) {
  return verified && valid_rate(library) && valid_rate(candidate) &&
         candidate+launch_margin(h)<library;
}

// A single wave of warps can leave a long tail on the last SM. For s
// splits estimate half a wave of idle work, k*resident/(2*warps*s) rows
// per output, plus s warp reductions. Minimize A/s+B*s, with enough
// splits to fill the device, subject to the caller's workspace limit.
inline int gram_splits(int k,int warps,int resident,int lanes,int limit) {
  if (k<=0 || warps<=0 || resident<=0 || lanes<2 || limit<=0) return 0;
  const double waves=double(resident)/warps;
  const double reduction=lanes*std::log2(double(lanes));
  const double balance=std::sqrt(.5*k*waves/reduction);
  return int(std::min(double(limit),std::max(std::ceil(waves),std::round(balance))));
}

inline DavidsonPlan choose_davidson(const Hardware& device,int n,int roots,int cap,
                                    const DavidsonTrial& trial) {
  if (n<=cap || roots<=0 || cap<=roots) return {};
  if (!valid_rate(trial.blas_gram) || !valid_rate(trial.blas_rotate)) return {};
  // Require a gain larger than the launch jitter before changing backend.
  const bool split=prefer_trial(device,trial.blas_gram,trial.split_gram,trial.gram_ok);
  const bool fused=prefer_trial(device,trial.blas_rotate,trial.fused_rotate,trial.rotate_ok);

  // Estimate projection cost halfway through the allowed subspace. The
  // generalized solver rebuilds two m x m products. CGS2 forms two small
  // self-products, two projections and one new block of Q^T H Q. Charge
  // two more rotations for removing the old basis and four QR launches.
  // Use actual block measurements as a floor for the roofline estimate.
  if (!valid_rate(device.fp64) || !valid_rate(device.bandwidth)) return {true,split,fused};
  const double m=(double(cap)+roots)*.5;
  const auto product=[&](double p,double q) {
    const double work=2.*n*p*q/device.fp64;
    const double bytes=sizeof(double)*(n*(p+q)+p*q)/device.bandwidth;
    return std::max(work,bytes)*.001;
  };
  const double gram=split ? trial.split_gram : trial.blas_gram;
  const double panel=product(m,roots);
  const double full=2.*std::max(trial.blas_gram,product(m,m))
                   +std::max(trial.blas_rotate,2.*panel);
  const double update=2.*gram+3.*std::max(gram,panel)+4.*launch_margin(device)
                     +2.*std::max(fused ? trial.fused_rotate : trial.blas_rotate,2.*panel);
  return update<full ? DavidsonPlan{true,split,fused} : DavidsonPlan{};
}

// The two-pass scalar recycler projects a single vector at a time in one
// CTA. The block version shares reads across roots, at the cost of extra
// GEMMs and kernel launches. Compare streaming costs in nanoseconds.
inline bool recycle_panel(const Hardware& h,int rows,int states,int rank) {
  if (rows<=0 || states<1 || rank<0 || !valid_rate(h.bandwidth) || !valid_rate(h.fp64)) return false;
  const double entries=double(rows)*states;
  const double projections=2.*entries*(states+rank);
  const double serial=h.sm*std::max(6.*projections/h.fp64,8.*sizeof(double)*projections/h.bandwidth);
  const double streams=2.*rows*(3.*(states+rank)+(rank ? 10. : 5.)*states)+7.*entries;
  const double block=std::max(6.*projections/h.fp64,sizeof(double)*streams/h.bandwidth)
                     +(rank ? 15. : 9.)*1000.*launch_margin(h);
  return block<serial;
}

// Share the calibration performed by the DF store for this geometry. Units
// are GFLOP/s and GB/s, so both time estimates below are in nanoseconds.
struct CiPlan {
  Hardware device;
  int ao, aux, occupied;
  bool spectrum=true;
  bool adaptive_davidson=false,adaptive_schur=false;
  bool schur_block=true;
  bool strict_fp64=false;

  // Only stage an off-diagonal FP32 matrix if the cache and the packed
  // trial block fit alongside the FP64 operator and the DF reserve.
  static size_t trial_bytes(int rows,int roots,size_t nnz) {
    return sizeof(float)*(nnz+size_t(rows)*((roots+3)/4)*4)+sizeof(double)*rows;
  }

  bool trial_cache(int rows,int roots,size_t nnz,size_t spare) const {
    if (!(adaptive_schur || adaptive_davidson) || rows<=0 || roots<1 || roots>8 || !nnz ||
        nnz>=INT_MAX || trial_bytes(rows,roots,nnz)>spare ||
        !valid_rate(device.bandwidth) || !valid_rate(device.fp64))
      return false;
    const size_t block=size_t(rows)*((roots+3)/4)*4;
    const double full=std::max(2.*roots*nnz/device.fp64,10.*nnz/device.bandwidth);
    const double mixed=(6.*nnz+12.*block)/device.bandwidth+1000.*launch_margin(device);
    return mixed<full;
  }

  bool schur_trial(int rows,size_t nnz,double rtol) const {
    return adaptive_schur && rows>0 && nnz && rtol<1. &&
        rtol>8.*std::numeric_limits<float>::epsilon()*std::sqrt(double(nnz)/rows);
  }

  // One principal block per Hamiltonian in place of repeated Ritz builds.
  // Bound its dense work by 1% of the sparse entries, keep both rotations
  // in half of L2 and leave room for the eigensolver in the recycle budget.
  int schur_order(int rows,int roots,size_t nnz,int recycle) const {
    if (!schur_block || !adaptive_schur || rows<1 || rows>65535 || roots<1 ||
        roots>8 || !nnz || nnz>=INT_MAX || recycle<1 || recycle>256 ||
        !valid_rate(device.fp64) || !valid_rate(device.bandwidth)) return 0;
    const double cells=std::min({.01*nnz,double(device.l2)/(4*sizeof(double)),
                                 double(rows)*recycle/2.});
    const int k=int(std::sqrt(cells))/32*32;
    if (k<2*32 || k>=rows) return 0;
    // Two FP64 rotations plus two launches versus the FP32 CSR stream.
    const double dense=std::max(4.*roots*k*k/device.fp64,16.*k*k/device.bandwidth)
                      +2000.*launch_margin(device);
    return dense<.2*6.*nnz/device.bandwidth ? k : 0;
  }

  // A late expansion has small weight in the Ritz vector. Estimate the
  // rounding noise from the average row degree, then independently check
  // the Rayleigh defect and true residual with the original operator.
  static bool dav_image(int rows,size_t nnz,size_t ndet,double rms,double target) {
    if (rows<=0 || !nnz || !ndet || !(rms>=target && target>0.)) return false;
    const double noise=std::numeric_limits<float>::epsilon()*std::sqrt(double(nnz)/rows);
    return rms*std::sqrt(double(ndet))<1.e-3 && rms*noise<.01*target;
  }

  // Leave room for additional half transforms and two dense response blocks.
  // Already-resident DF and CI buffers were accounted for by the caller.
  size_t matrix_budget(size_t spare) const {
    const double reserve=sizeof(double)*double(ao)*(2.*aux*occupied+2.*ao);
    return reserve<spare ? spare-size_t(reserve) : 0;
  }

  // Solve the full CSF matrix only if the eigenspace and a second dense
  // panel fit in cache. Compare work (ns) with a Davidson restart cycle.
  // Each Davidson block needs at least the sigma, Gram, diagonalization,
  // rotation, residual and orthogonalization launches. For an assembled
  // matrix the same spectrum is also available to all Schur applications.
  bool prefer_spectrum(int rows,int roots,int subspace,size_t links,size_t budget) const {
    if (!spectrum || rows<1 || rows>46340 || roots<1 || rows<roots || subspace<2 ||
        !valid_rate(device.fp64) || !valid_rate(device.launch_us)) return false;
    const size_t cells=size_t(rows)*rows;
    if (cells>std::min(device.l2,budget)/(2*sizeof(double))) return false;
    const double degree=double(links)/rows;
    const double dense_ns=cells*(4.*rows+.5*degree*degree)/device.fp64;
    const double dav_ns=1000.*device.launch_us*subspace*(6.+roots);
    return dense_ns<dav_ns;
  }

  static size_t matrix_bytes(int rows,int roots,size_t paths,size_t nnz) {
    return 10*paths+14*nnz+8*(rows+1)+4+8*size_t(rows)*roots;
  }

  bool fits(int rows,int pairs,int roots,size_t paths,size_t nnz,size_t budget) const {
    // Compact pair products and column numbers are unsigned 16-bit.
    if (rows<1 || rows>65535 || pairs<1 || pairs>255 || roots<1 || roots>8 ||
        !paths || paths>=INT_MAX || nnz>paths) return false;
    return matrix_bytes(rows,roots,paths,nnz)<=budget;
  }

  bool prefer_matrix(int rows,int pairs,int roots,size_t nnz) const {
    if (!nnz || !valid_rate(device.fp64) || !valid_rate(device.bandwidth) ||
        device.sm<1 || rows<4.*device.sm) return false;
    // The implicit route forms B and BV on every action. Count a read and
    // write of each dense intermediate and the multiply by the integral block.
    const double elements=double(rows)*pairs*roots;
    const double implicit=std::max(2.*elements*(pairs+1)/device.fp64,
                                   32.*elements/device.bandwidth);
    // H is streamed once across all active roots. Charge for indirect vector
    // loads if two root panels cannot coexist in L2, plus assembly overhead.
    const double gather=16.*rows*roots<=device.l2 ? 0. : 8.*roots;
    const double csr=std::max(2.*nnz*roots/device.fp64,(10.+gather)*nnz/device.bandwidth);
    return 1.5*csr < implicit;
  }
};

} } }
