// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/multi/casscf/cuda/ci/ci.h>
#include <src/multi/casscf/cuda/ci/spin.h>
#include <src/multi/casscf/cuda/ci/plan.h>
#include <src/multi/casscf/cuda/ci/tuning.h>
#ifdef BAGEL_CI_DIAGNOSTICS
#include "ci_diagnostics.h"
#endif
#include <src/multi/casscf/cuda/ci/denominator.h>
#include <src/multi/casscf/cuda/ci/schur.h>
#include <src/multi/casscf/cuda/ci/trust_region.h>
#include <src/casopt/projected_rfo.h>
#include <src/util/cuda/runtime.cuh>
#include <src/util/cuda/resources.h>
#include <src/multi/casscf/cuda/ci/precondition.h>
#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#if defined(BAGEL_CUSOLVER) && __has_include(<cusolverDn.h>)
#include <cusolverDn.h>
#include <cub/device/device_scan.cuh>
#include "paths.h"
#define BAGEL_CAS_SOLVER 1
#endif

namespace bagel { namespace gpu {
#include "trust_region.cuh"
#include "spin.cuh"
#ifdef BAGEL_CAS_SOLVER
#include "sigma.cuh"
#include "wide.cuh"
#include "blocks.cuh"
// Shared by the batched RDM/Schur contractions and Davidson panels.
// Each block returns one tensor error relative to max(1, ||ref||, ||test||).
namespace ci_probe {
__global__ void errors(int length,const double* ref,const double* test,double* out) {
  const int which=blockIdx.x,t=threadIdx.x;
  ref+=size_t(which)*length;
  test+=size_t(which)*length;
  double a=0.,b=0.,d=0.;
  for (int i=t;i<length;i+=blockDim.x) {
    const double x=ref[i],y=test[i];
    a+=x*x; b+=y*y; d+=(x-y)*(x-y);
  }
  __shared__ double3 partial[256];
  partial[t]=make_double3(a,b,d);
  __syncthreads();
  for (int stride=128;stride;stride/=2) {
    if (t<stride) {
      partial[t].x+=partial[t+stride].x;
      partial[t].y+=partial[t+stride].y;
      partial[t].z+=partial[t+stride].z;
    }
    __syncthreads();
  }
  if (!t) {
    const auto v=partial[0];
    out[which]=isfinite(v.x) && isfinite(v.y) && isfinite(v.z)
        ? sqrt(v.z/fmax(1.,fmax(v.x,v.y))) : INFINITY;
  }
}

struct SampleEvent {
  cudaEvent_t event{};
  SampleEvent() { check(cudaEventCreate(&event)); }
  SampleEvent(const SampleEvent&)=delete;
  SampleEvent& operator=(const SampleEvent&)=delete;
  ~SampleEvent() { cudaEventDestroy(event); }
  void record() { check(cudaEventRecord(event)); }
  double us(const SampleEvent& start) const {
    float ms=0;
    check(cudaEventElapsedTime(&ms,start.event,event));
    return 1000.*ms;
  }
};

} // namespace ci_probe

#include "gram.cuh"
#include "davidson.cuh"
#include "schur.cuh"
#include "denominator.cuh"

namespace ci_rdm {
// Generate one panel of unit vectors and retain only the selected rows
// of its Hamiltonian image. The same two buffers serve every panel.
__global__ void units(int rows,const size_t* index,double* x) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i<rows) x[i+size_t(blockIdx.y)*rows]=double(i==index[blockIdx.y]);
}
__global__ void gather(int rows,int m,const size_t* index,const double* x,double* y) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i<m) y[i+size_t(blockIdx.y)*m]=x[index[i]+size_t(blockIdx.y)*rows];
}

// Pack the spatial Knowles-Handy operators, using the same ordering
// and one-electron trace correction as MOFile::compress_and_set.
__global__ void pack_mo(int n,const double* h,const double* eri,double* hp,double* vp) {
  const int p=n*(n+1)/2,x=blockIdx.x*blockDim.x+threadIdx.x;
  if (x>=p*p) return;
  const int ij=x/p,kl=x%p;
  int i=0,k=0;
  while ((i+1)*(i+2)/2<=ij) ++i;
  while ((k+1)*(k+2)/2<=kl) ++k;
  const int j=ij-i*(i+1)/2,l=kl-k*(k+1)/2;
  vp[x]=eri[l+k*n+(j+i*n)*n*n];
  if (!kl) {
    double value=h[j+i*n];
    for (int t=0;t<n;++t) value-=.5*eri[t+i*n+(t+j*n)*n*n];
    hp[ij]=value;
  }
}
__global__ void holes(int n,double* rdm) {
  const int x=blockIdx.x*blockDim.x+threadIdx.x;
  if (x<n*n) rdm[x]=(x%(n+1) ? 0. : 2.)-rdm[x];
}
__global__ void fock_block(int d,int b,int start,const double* fc,const double* fa,double* block) {
  const int x=blockIdx.x*blockDim.x+threadIdx.x;
  if (x<b*b) {
    const int i=start+x%b+d*(start+x/b);
    block[x]=fc[i]+fa[i];
  }
}
__global__ void active_occupations(int n,const double* u,const double* rdm,double* occupation) {
  const int i=threadIdx.x;
  if (i>=n) return;
  double value=0.;
  for (int j=0;j<n;++j) {
    double tmp=0.;
    for (int k=0;k<n;++k) tmp+=u[i+n*k]*rdm[k+n*j];
    value+=tmp*u[i+n*j];
  }
  occupation[i]=value;
}

__global__ void multiply(int rows,int n,const uint64_t* off,const uint32_t* col,
                         const double* val,const double* x,double* y) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=rows) return;
  const size_t base=size_t(blockIdx.y)*n;
  double sum=0.;
  for (auto k=off[i];k<off[i+1];++k) sum+=val[k]*x[base+col[k]];
  y[i+size_t(blockIdx.y)*rows]=sum;
}

struct Map {
  Buffer<uint64_t> off;
  Buffer<uint32_t> col;
  Buffer<double> val;
  void upload(int rows,CiCsr src) {
    off.upload(src.offsets,size_t(rows)+1);
    col.upload(src.columns,src.nnz);
    val.upload(src.values,src.nnz);
  }
  void apply(int states,int n,const double* x,double* y) const {
    const int rows=int(off.count-1);
    multiply<<<dim3((rows+127)/128,states),128>>>(rows,n,off.p,col.p,val.p,x,y);
  }
};

__global__ void assemble(int n,const double* gram,const double* one,double* two) {
  const int x=blockIdx.x*blockDim.x+threadIdx.x,p=n*n;
  if (x>=p*p) return;
  const int i=x%n,j=x/n%n,k=x/p%n,l=x/p/n;
  const int base=blockIdx.y*p*p;
  two[base+x]=gram[base+j+i*n+(k+l*n)*p]-(j==k ? one[blockIdx.y*p+i+l*n] : 0.);
}

__global__ void average(int count,int states,const double* weight,double* values) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=count) return;
  double x=0.;
  for (int s=0;s<states;++s) x+=weight[s]*values[i+count*s];
  values[i+count*states]=x;
}

__global__ void rotate_axis(int n,int stride,int count,const double* u,const double* input,double* output) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=count) return;
  const int j=i/stride%n;
  double x=0.;
  for (int k=0;k<n;++k) x+=u[k+n*j]*input[i+(k-j)*stride];
  output[i]=x;
}

// One warp factors the small orthogonal matrix. All determinant columns
// reuse the same rotations and orbital sign mask, without host-side QR.
__global__ void factor(int n,double* r,double2* rotations,uint32_t* neg,int* valid) {
  const int col=threadIdx.x;
  bool ok=true,identity=true;
  for (int j=0;j<n && col<n;++j) {
    double dot=0.;
    for (int i=0;i<n;++i) dot+=r[i+col*n]*r[i+j*n];
    const double target=double(col==j);
    ok=ok && fabs(dot-target)<=1.e-8;
    identity=identity && fabs(r[col+j*n]-target)<=1.e-15;
  }
  if (!__all_sync(0xffffffff,ok)) { if (!col) *valid=-1; return; }
  if (__all_sync(0xffffffff,identity)) { if (!col) *valid=0; return; }
  int k=0;
  for (int p=0;p<n-1;++p)
    for (int q=n-1;q>p;--q,++k) {
      double c=1.,s=0.;
      if (col==0) {
        const double x=r[p+p*n],y=r[q+p*n];
        if (fabs(y)>1.e-15) {
          const double length=hypot(x,y);
          c=x/length;
          s=y/length;
        }
        rotations[k]=make_double2(c,s);
      }
      c=__shfl_sync(0xffffffff,c,0);
      s=__shfl_sync(0xffffffff,s,0);
      if (col>=p && col<n) {
        const double x=r[p+col*n],y=r[q+col*n];
        r[p+col*n]=c*x+s*y;
        r[q+col*n]=col==p ? 0. : c*y-s*x;
      }
      __syncwarp();
    }
  if (col<n)
    for (int i=0;i<n;++i) ok=ok && fabs(fabs(r[i+n*col])-double(i==col))<=1.e-8;
  const auto mask=__ballot_sync(0xffffffff,col<n && r[col+n*col]<0.);
  const bool good=__all_sync(0xffffffff,ok);
  if (!col) { *valid=good?1:-1; *neg=mask; }
}

__global__ void givens(int na,int nb,int count,bool beta,const CiPair* pairs,const double2* rot,double* vectors) {
  const double c=rot->x, s=rot->y;
  if (s==0.) return;
  const int k=blockIdx.x*blockDim.x+threadIdx.x;
  const int fixed=beta ? na : nb;
  if (k>=fixed*count) return;
  const auto pair=pairs[k/fixed];
  const int pitch=beta ? 1 : nb;
  double* x=vectors+size_t(blockIdx.y)*na*nb+(k%fixed)*(beta ? nb : 1);
  const double a=x[pair.i*pitch], b=x[pair.j*pitch], t=pair.sign*s;
  x[pair.i*pitch]=c*a+t*b;
  x[pair.j*pitch]=c*b-t*a;
}
// One block owns a complete determinant string. The maps of a single
// Givens rotation contain disjoint pairs, so a block barrier is enough
// between successive rotations. The second spin also applies the phase.
template<bool beta>
__global__ void rotate_strings(CiStrings alpha,CiStrings b,int steps,const double2* rot,
                               const uint32_t* neg,double* vectors) {
  extern __shared__ double column[];
  const int fixed=blockIdx.x,t=threadIdx.x;
  const auto spin=beta ? b : alpha;
  const int len=spin.length;
  double* x=vectors+size_t(blockIdx.y)*alpha.length*b.length+(beta ? fixed*b.length : fixed);
  const int pitch=beta ? 1 : b.length;
  for (int i=t;i<len;i+=blockDim.x) column[i]=x[i*pitch];
  __syncthreads();
  for (int k=0;k<steps;++k) {
    const double2 r=rot[k];
    if (r.y==0.) continue;
    for (int j=t;j<spin.count;j+=blockDim.x) {
      const auto p=spin.pairs[k*spin.count+j];
      const double a=column[p.i],b=column[p.j],s=p.sign*r.y;
      column[p.i]=r.x*a+s*b;
      column[p.j]=r.x*b-s*a;
    }
    __syncthreads();
  }
  for (int i=t;i<len;i+=blockDim.x) {
    double value=column[i];
    if (beta && (__popc((b.bits[i]^alpha.bits[fixed]) & *neg)&1)) value=-value;
    x[i*pitch]=value;
  }
}

__global__ void phase(CiStrings alpha,CiStrings beta,int count,const uint32_t* neg,double* vectors) {
  const int k=blockIdx.x*blockDim.x+threadIdx.x;
  if (k<count && (__popc((beta.bits[k%beta.length]^alpha.bits[k/beta.length%alpha.length]) & *neg)&1))
    vectors[k]=-vectors[k];
}

// Copy a Dvec (a list of independently allocated state columns) via a
// single reusable device buffer. No CPU BLAS or sparse operations.
template<class T>
void upload_columns(Buffer<double>& buf,T ptrs,int rows,int count) {
  buf.resize(size_t(rows)*count);
  for (int i=0;i<count;++i)
    check(cudaMemcpy(buf.p+size_t(i)*rows,ptrs[i],rows*sizeof(double),cudaMemcpyHostToDevice));
  device_traffic().h2d+=size_t(count)*rows*sizeof(double);
}
void download_columns(const Buffer<double>& buf,double* const* ptrs,int rows,int count) {
  for (int i=0;i<count;++i)
    check(cudaMemcpy(ptrs[i],buf.p+size_t(i)*rows,rows*sizeof(double),cudaMemcpyDeviceToHost));
  device_traffic().d2h+=size_t(count)*rows*sizeof(double);
}
} // namespace ci_rdm

struct UnsupportedStreamedTable {};

struct StreamedGenerators final : CasGenerators {
  WideSigma sigma;
  size_t bytes() const override { return sigma.graph.bytes; }
  void ordered(const double* c,double* out) const override {
    sigma.walk<wide::Task::ordered>(c,out,cudaStreamPerThread);
  }
  void project(const double* c,double* out) const override {
    sigma.walk<wide::Task::project>(c,out,cudaStreamPerThread);
  }
  void reduce(const double* w,double* scratch,double* out) const override {
    sigma.walk<wide::Task::back>(w,scratch,cudaStreamPerThread);
    wide::reduce<<<(sigma.rows+127)/128,128,0,cudaStreamPerThread>>>(sigma.rows,sigma.pairs,scratch,w+sigma.rp,out);
    check(cudaGetLastError());
  }
};

template<class Operator=CasCiSigma>
struct DeviceCI final : CasCI {
  static constexpr bool per_root=std::is_same_v<Operator,WideSigma>;
  static constexpr bool compact_maps=per_root;
  csf_blocks::Device maps;
  int n,rows,ndet,states;
  const size_t spectrum_budget;
  const plan::CiPlan ci_plan;
  Blas blas;
  Operator sigma;
  CasCiGram gram;
  ci_dav::State dav;
  std::unique_ptr<CasCISchurImpl> response;
  std::unique_ptr<CasCIDenomImpl> denom_impl;
  ci_rdm::Map first,to_csf,to_det;
  Buffer<double> csf,det,d,product,one,two,tmp,weights,u,orb,out;
  Buffer<CiPair> pairs[2];
  Buffer<uint32_t> bits[2],negative;
  CiStrings strings[2]{};
  Buffer<double2> rotations;
  Buffer<int> valid;
  int rotation_threads=0;
  size_t solves=0,iterations=0,images=0,audits=0,rdms=0,transports=0,natural_count=0,mo_count=0,semi_count=0;
  size_t direct_solves=0;
  DeviceCI(int a,int m,int det_count,int roots,const uint32_t* off,const uint32_t* col,
           const double* val,CiCsr ex,CiCsr compress_map,CiCsr expand_map,size_t budget,const plan::CiPlan& config)
    : n(a),rows(m),ndet(det_count),states(roots),spectrum_budget(budget),ci_plan(config) {
    check(cublasCreate(&blas.h));
    denom_impl.reset(new CasCIDenomImpl(blas.h));
    dav.hardware=config.device;
    dav.strict_fp64=config.strict_fp64;
    gram.hardware=config.device;
    if constexpr (per_root) {
      if (!sigma.setup_verified(n,m,states,ex))
        throw UnsupportedStreamedTable{};
      std::printf("  GUGA_GRAPH rows=%d edges=%zu bytes=%zu coefficients=%zu verified=1\n",
                  rows,ex.nnz,sigma.graph.bytes,sigma.graph.lut.count);
    } else {
      sigma.setup(m,n*(n+1)/2,states,off,col,val,budget,config);
      first.upload(rows*n*n,ex);
    }
    dav.recycle=per_root;
    if (!compact_maps || !maps.upload(rows,ndet,compress_map,expand_map)) {
      to_csf.upload(rows,compress_map);
      to_det.upload(ndet,expand_map);
    }
    csf.resize(size_t(rows)*states);
    det.resize(size_t(ndet)*states);

    response.reset(new CasCISchurImpl(sigma,blas.h,config));
    response->coupled=!per_root;
  }
  ~DeviceCI() override {
    if (dav.recycle) std::cout<<"  DAV_RECYCLE stored="<<dav.stored<<" carried="<<dav.carried
             <<" blocks="<<dav.accepted<<" reused="<<dav.reused
             <<" discarded="<<dav.discarded<<std::endl;
    if (!ci_plan.strict_fp64)
      std::cout << "  CUDA_CI_PRECISION dav_trials=" << dav.trials
                << " truncated=" << response->truncated
                << " cg_steps=" << response->cg_steps << std::endl;
    std::cout << "  CUDA_CI rows=" << rows << " states=" << states << " solves=" << solves
              << " iterations=" << iterations << " davidson_images=" << images
              << " model_audit_images=" << audits << " rdm=" << rdms << " natural=" << natural_count
              << " schur_calls=" << response->calls << " schur_images=" << response->products
              << " mo=" << mo_count << " semi=" << semi_count
              << " denominator=" << denom_impl->calls << " transport=" << transports << " peak_bytes=" << device_traffic().peak
              << " dense_solves=" << direct_solves << " spectral_schur=" << response->spectral_calls
              << " davidson_restarts=" << dav.restarts << std::endl;
  }
  CasCIDenom& denom() override { return *denom_impl; }
  CasCISchur& schur() override { return *response; }
  void integrals(const double* h,const double* v) override {
    response->spectrum_valid=false;
    sigma.integrals(h,v);
  }
  bool direct_roots(size_t ncsf,size_t det_count,int nroots,int subspace,double tol,
                    double* vectors,double* energies,double& rms,double& audit_sec) override {
    if (ncsf!=size_t(rows) || det_count!=size_t(ndet) || states!=nroots ||
        per_root || sigma.matrix.nnz || !ci_plan.prefer_spectrum(rows,states,subspace,sigma.columns.count,spectrum_budget))
      return false;
    if (!dav.solver) ci_dav::State::require(cusolverDnCreate(&dav.solver));
    int required=0;
    ci_dav::State::require(cusolverDnDsyevd_bufferSize(dav.solver,CUSOLVER_EIG_MODE_VECTOR,
                             CUBLAS_FILL_MODE_LOWER,rows,nullptr,rows,nullptr,&required));
    const size_t cells=size_t(rows)*rows,block=size_t(rows)*states;
    const size_t need=cells+rows+required+block;
    size_t free,total;
    check(cudaMemGetInfo(&free,&total));
    if (required<=0 || need>std::min(free,spectrum_budget)/sizeof(double)) return false;
    auto& q=response->eigenvectors;
    auto& lambda=response->spectrum;
    q.resize(cells);
    lambda.resize(rows);
    dav.work.resize(required);
    dav.status.resize(1);
    dav.rms.resize(states);
    dav.active.resize(states);
    product.resize(block);
    ci_schur::assemble_dense<<<rows,128>>>(rows,sigma.pairs,sigma.horizontal(),sigma.h.p,sigma.v.p,q.p);
    check(cudaGetLastError());
    ci_dav::State::require(cusolverDnDsyevd(dav.solver,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,
                            rows,q.p,rows,lambda.p,dav.work.p,required,&dav.status.p->info));
    ci_dav::Status status;
    dav.status.download(&status,1);
    if (status.info) return false;
    // Check the eigenvectors with a fresh, independent implicit sigma
    // before accepting the roots or using the complementary eigenspace.
    const auto start=Clock::now();
    sigma.apply(blas.h,states,q.p,product.p);
    ci_dav::residuals<<<states,256>>>(q.p,product.p,lambda.p,nullptr,rows,double(ndet),
                                      dav.rms.p,nullptr,nullptr);
    ci_dav::select_trials<<<1,1>>>(states,tol,dav.rms.p,nullptr,dav.active.p,dav.status.p);
    const auto result=dav.read_status();
    if (result.active) return false;
    rms=result.max_rms;
    audit_sec=std::chrono::duration<double>(Clock::now()-start).count();
    q.download(vectors,block);
    lambda.download(energies,states);
    if (rows>states) {
      check(cudaMemcpy(&response->first_external,lambda.p+states,sizeof(double),cudaMemcpyDeviceToHost));
      device_traffic().d2h+=sizeof(double);
    }
    response->spectrum_valid=true;
    ++direct_solves;
    ++solves;
    audits+=states;
    return true;
  }
  void diagonal(double* dst) override {
    dav.diagonal.resize(rows);
    sigma.diagonal(dav.diagonal.p);
    if (dst) dav.diagonal.download(dst,rows);
  }
  void model(int count,const size_t* indices,double* dst) override {
    if (count<=0 || count>rows) throw runtime_error("Invalid CUDA CI model size");
    for (int i=0;i<count;++i)
      if (indices[i]>=size_t(rows)) throw runtime_error("Invalid CUDA CI model index");
    Buffer<size_t> selected;
    selected.upload(indices,count);
    product.resize(size_t(rows)*states);
    tmp.resize(size_t(count)*states);
    for (int start=0;start<count;) {
      const int width=std::min(states,count-start);
      ci_rdm::units<<<dim3((rows+255)/256,width),256>>>(rows,selected.p+start,csf.p);
      sigma.apply(blas.h,width,csf.p,product.p);
      ci_rdm::gather<<<dim3((count+255)/256,width),256>>>(rows,count,selected.p,product.p,tmp.p);
      check(cudaGetLastError());
      tmp.download(dst+size_t(start)*count,size_t(width)*count);
      start+=width;
    }
    audits+=count;
  }
  bool sampled_sigma=false;
  void select_occupation(const double* in,double* dst,int count) {
    if (!sigma.off_pairs || !sigma.sparse.tiled || ci_tuning().tiled_gemm) return;
    // CI setup already charged the full Davidson/Schur workspace against
    // the configured cap. Recheck currently free memory and the DF reserve.
    const size_t cells=sigma.cache_cells(),bytes=cells*sizeof(double);
    size_t free,total;
    check(cudaMemGetInfo(&free,&total));
    if (bytes>std::min(spectrum_budget,ci_plan.matrix_budget(free))) return;
    auto& cache=sigma.occupation;
    const auto status=cudaMalloc(&cache.p,bytes);
    if (status==cudaErrorMemoryAllocation) {
      cudaGetLastError();
      cache.p=nullptr;
      return;
    }
    check(status);
    cache.count=cells;
    auto& traffic=device_traffic();
    traffic.live+=bytes;
    traffic.peak=std::max(traffic.peak,traffic.live);
    // Time both complete actions in opposite orders on the first real
    // Davidson block. Reuse the idle CSF and current image buffers.
    auto run=[&](bool compact) {
      sigma.apply(blas.h,count,in,compact ? dst : csf.p,compact);
    };
    run(false);
    run(true);
    ci_probe::SampleEvent t[5];
    t[0].record(); run(false); t[1].record(); run(true);
    t[2].record(); run(true); t[3].record(); run(false); t[4].record();
    ci_probe::errors<<<count,256>>>(rows,csf.p,dst,sigma.b());
    check(cudaGetLastError());
    vector<double> errors(count);
    sigma.panels.download(errors.data(),count);
    double error=0.;
    for (double x:errors) error=std::isfinite(x) ? std::max(error,x) : INFINITY;
    const double base=std::min(t[1].us(t[0]),t[4].us(t[3]));
    const double compact=std::max(t[2].us(t[1]),t[3].us(t[2]));
    // Require at least 5% to amortize refreshing F and G at each new H.
    if (compact>.95*base || !plan::prefer_trial(ci_plan.device,base,compact,error<=1.e-12))
      cache.clear();
    std::printf("  CUDA_CI_OCCUPATION rows=%d roots=%d pairs=%d off=%d full_us=%.3f "
                "compact_us=%.3f error=%.3g selected=%s\n",rows,count,sigma.pairs,
                sigma.off_pairs,base,compact,error,cache.p ? "compact" : "full");
  }
  void select_sigma(const double* in) {
    sampled_sigma=true;
    const auto& hw=ci_plan.device;
    const int p=sigma.pairs;
    if (sigma.matrix.nnz || !sigma.sparse.specialize || sigma.sparse.tiled ||
        hw.sm<=0 || !plan::valid_rate(hw.fp64)) return;
    // Sample a real Davidson vector with the actual leading dimension.
    // Two disjoint outputs fit in W. Skip small, launch-bound panels.
    const int m=std::min(rows/2,hw.sm*256)/128*128;
    if (!m || 2.*m*p*(p+1)/hw.fp64<=1000.*plan::launch_margin(hw)) return;
    sigma.prepare(1,in,sigma.b());
    auto candidate=sigma.sparse;
    candidate.tiled=true;
    const int len=m*(p+1);
    double* ref=sigma.w();
    double* test=ref+len;
    auto run=[&](const ci_sigma::SparsePlan& path,double* dst) {
      path.multiply(blas.h,m,p,sigma.b(),sigma.v.p,dst,rows);
    };
    run(sigma.sparse,ref);
    run(candidate,test);
    ci_probe::SampleEvent t[5];
    t[0].record(); run(sigma.sparse,ref); t[1].record(); run(candidate,test);
    t[2].record(); run(candidate,test); t[3].record(); run(sigma.sparse,ref); t[4].record();
    ci_probe::errors<<<1,256>>>(len,ref,test,sigma.b());
    check(cudaGetLastError());
    double error;
    sigma.panels.download(&error,1);
    const double native=std::min(t[1].us(t[0]),t[4].us(t[3]));
    const double tiled=std::max(t[2].us(t[1]),t[3].us(t[2]));
    sigma.sparse.tiled=plan::prefer_trial(hw,native,tiled,error<=1.e-12);
    std::printf("  CUDA_CI_SIGMA sample_m=%d n=%d k=%d blas_us=%.3f strip_us=%.3f "
                "error=%.3g selected=%s\n",m,p+1,p,native,tiled,error,
                sigma.sparse.tiled?"strip":"cublas");
  }
  bool davidson(int roots,int limit,int subspace,size_t det_count,double tol,
                const double* guess,double* vectors,double* energies,
                double& rms,double& audit_sec,int& it,size_t& calls) override {
    if (per_root && subspace>plan::streamed_subspace) {
      std::printf("  CUDA_CI_DAVIDSON_FALLBACK subspace=%d\n",subspace);
      return false;
    }
    const auto apply=[&](const double* in,double* dst,int count,bool expansion=false) {
      if (!sampled_sigma) {
        select_sigma(in);
        if (expansion) select_occupation(in,dst,count);
      }
      // Independent audits and generalized fallback use the original
      // pair contraction, including all diagonal generators.
      sigma.apply(blas.h,count,in,dst,expansion && sigma.occupation.p);
    };
    const bool ok=dav.solve(blas.h,rows,apply,roots,limit,subspace,det_count,tol,
                            guess,vectors,energies,rms,audit_sec,it,calls);
    if (ok) { ++solves; iterations+=it; images+=calls; audits+=roots; }
    return ok;
  }

  void project(int count,const double* input,double* output) {
    if (maps.rows.p) maps.apply<true>(count,rows,ndet,input,output);
    else to_csf.apply(count,ndet,input,output);
  }
  void lift(int count,const double* input,double* output) {
    if (maps.rows.p) maps.apply<false>(count,rows,ndet,input,output);
    else to_det.apply(count,rows,input,output);
  }

  bool compress(const double* const* input,double* roots,bool normalized) override {
    ci_rdm::upload_columns(det,input,ndet,states);
    project(states,det.p,csf.p);
    for (int s=0;s<states;++s) {
      double sq;
      double* x=csf.p+size_t(s)*rows;
      check(cublasDdot(blas.h,rows,x,1,x,1,&sq));
      if (!std::isfinite(sq) || (normalized ? std::abs(sq-1.)>1.e-8 : sq<.25)) return false;
    }
    csf.download(roots,size_t(states)*rows);
    return true;
  }
  void expand(const double* roots,double* const* output) override {
    csf.upload(roots,size_t(states)*rows);
    lift(states,csf.p,det.p);
    ci_rdm::download_columns(det,output,ndet,states);
  }
  bool transport_ready() const override { return strings[1].length!=0; }
  void prepare_transport(CiStrings alpha,CiStrings beta) override {
    const int nr=n*(n-1)/2;
    if (size_t(alpha.length)*beta.length!=size_t(ndet)) throw runtime_error("CUDA CI transport dimensions");
    const auto prepare=[&](int s,CiStrings src) {
      bits[s].upload(src.bits,src.length);
      if (src.count) pairs[s].upload(src.pairs,size_t(src.count)*nr);
      return CiStrings{src.length,src.count,bits[s].p,pairs[s].p};
    };
    strings[0]=prepare(0,alpha);
    strings[1]=alpha.bits==beta.bits ? strings[0] : prepare(1,beta);
    // Fall back to the streaming kernels if a string cannot fit in a CTA.
    int device=0,shared=0,warp=0;
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&shared,cudaDevAttrMaxSharedMemoryPerBlock,device));
    check(cudaDeviceGetAttribute(&warp,cudaDevAttrWarpSize,device));
    const int pair_count=std::max(alpha.count,beta.count);
    rotation_threads=pair_count && std::max(alpha.length,beta.length)*sizeof(double)<=size_t(shared)
        ? std::min(256,((pair_count+warp-1)/warp)*warp) : 0;
    rotations.resize(nr);
    valid.resize(1);
    negative.resize(1);
  }
  bool transport(double* const* vectors,int nstates,int len,const double* rotation) override {
    const auto a=strings[0],b=strings[1];
    if (nstates!=states || len!=a.length) return false;
    u.upload(rotation,n*n);
    ci_rdm::factor<<<1,32>>>(n,u.p,rotations.p,negative.p,valid.p);
    int status;
    valid.download(&status,1);
    if (status<0) { dav.saved=0; dav.gauged=false; return false; }
    if (dav.saved) dav.gauged=true;
    if (status==0) return true;
    ci_rdm::upload_columns(det,vectors,ndet,states);
    auto rotate_panel=[&](int width) {
      const int steps=n*(n-1)/2;
      if (rotation_threads) {
        ci_rdm::rotate_strings<false><<<dim3(b.length,width),rotation_threads,a.length*sizeof(double)>>>(
            a,b,steps,rotations.p,negative.p,det.p);
        ci_rdm::rotate_strings<true><<<dim3(a.length,width),rotation_threads,b.length*sizeof(double)>>>(
            a,b,steps,rotations.p,negative.p,det.p);
      } else {
        for (int spin=0;spin<2;++spin) {
          const auto map=strings[spin];
          if (!map.count) continue;
          const int size=strings[1-spin].length*map.count;
          for (int k=0;k<steps;++k)
            ci_rdm::givens<<<dim3((size+127)/128,width),128>>>(
              a.length,b.length,map.count,spin!=0,map.pairs+size_t(k)*map.count,rotations.p+k,det.p);
        }
        ci_rdm::phase<<<(ndet*width+127)/128,128>>>(a,b,ndet*width,negative.p,det.p);
      }
      check(cudaGetLastError());
    };
    rotate_panel(states);
    ci_rdm::download_columns(det,vectors,ndet,states);
    if (dav.saved) {
      lift(dav.saved,dav.products.p,det.p);
      rotate_panel(dav.saved);
      project(dav.saved,det.p,dav.products.p);
      check(cudaGetLastError());
      dav.carried+=dav.saved;
    }
    ++transports;
    return true;
  }
  void step_stats(int length,const double* step,double& norm,double& largest) override {
    tmp.upload(step,length);
    int index=0;
    check(cublasDnrm2(blas.h,length,tmp.p,1,&norm));
    check(cublasIdamax(blas.h,length,tmp.p,1,&index));
    largest=index ? std::abs(step[index-1]) : 0.;
  }
  void audit(const double* roots,double* overlap,double* energies,double* rms) override {
    const double alpha=1.,zero=0.;
    csf.upload(roots,size_t(states)*rows);
    tmp.resize(states*states);
    product.resize(size_t(states)*rows);
    dav.values.resize(states);
    dav.rms.resize(states);
    check(cublasDgemm(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,states,states,rows,&alpha,csf.p,rows,csf.p,rows,
                      &zero,tmp.p,states));
    tmp.download(overlap,states*states);
    sigma.apply(blas.h,states,csf.p,product.p);
    check(cublasDgemmStridedBatched(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,1,1,rows,&alpha,csf.p,rows,rows,
                                    product.p,rows,rows,&zero,dav.values.p,1,1,states));
    ci_dav::residuals<<<states,256>>>(csf.p,product.p,dav.values.p,nullptr,rows,ndet,dav.rms.p,nullptr,nullptr);
    dav.values.download(energies,states);
    dav.rms.download(rms,states);
    audits+=states;
  }

  void rdm(const double* roots,const double* weight,double* const* h1,double* const* h2,
           double* avg1,double* avg2) override {
    const int p=n*n;
    const size_t stride=size_t(rows)*p;
    if (stride*(per_root ? 1 : states)>sigma.panels.count) throw runtime_error("CUDA CI RDM panel overflow");
    double* ordered=sigma.panels.p;
    one.resize(p*(states+1));
    two.resize(p*p*(states+1));
    tmp.resize(p*p*(states+1));
    csf.upload(roots,size_t(rows)*states);
    const double alpha=1.,zero=0.;
    if constexpr (per_root) {
      for (int s=0;s<states;++s) {
        const double* c=csf.p+size_t(s)*rows;
        sigma.ordered(1,c,ordered);
        check(cublasDgemm(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,p,1,rows,&alpha,
                          ordered,rows,c,rows,&zero,one.p+p*s,p));
        gram.apply(blas.h,p,p,rows,ordered,stride,ordered,stride,tmp.p+s*p*p,1);
      }
    } else {
      first.apply(states,rows,csf.p,ordered);
      check(cublasDgemmStridedBatched(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,p,1,rows,&alpha,
          ordered,rows,stride,csf.p,rows,rows,&zero,one.p,p,p,states));
      gram.apply(blas.h,p,p,rows,ordered,stride,ordered,stride,tmp.p,states);
    }
    ci_rdm::assemble<<<dim3((p*p+127)/128,states),128>>>(n,tmp.p,one.p,two.p);
    if (states>1) {
      weights.upload(weight,states);
      ci_rdm::average<<<(p+127)/128,128>>>(p,states,weights.p,one.p);
      ci_rdm::average<<<(p*p+127)/128,128>>>(p*p,states,weights.p,two.p);
    }
    ci_rdm::download_columns(one,h1,p,states);
    ci_rdm::download_columns(two,h2,p*p,states);
    if (states>1) {
      check(cudaMemcpy(avg1,one.p+p*states,p*sizeof(double),cudaMemcpyDeviceToHost));
      check(cudaMemcpy(avg2,two.p+p*p*states,p*p*sizeof(double),cudaMemcpyDeviceToHost));
      device_traffic().d2h+=(p+p*p)*sizeof(double);
    }
    ++rdms;
  }

  void rotate(int count,const double* trans,double* const* h1,double* const* h2) override {
    u.upload(trans,n*n);
    auto rotate_tensor=[&](int rank,int size,Buffer<double>& buf,double* const* host) {
      const int extent=size*count;
      ci_rdm::upload_columns(buf,host,size,count);
      tmp.resize(extent);
      for (int j=0,stride=1;j<rank;++j,stride*=n)
        ci_rdm::rotate_axis<<<(extent+127)/128,128>>>(n,stride,extent,u.p,
            j%2?tmp.p:buf.p,j%2?buf.p:tmp.p);
      ci_rdm::download_columns(buf,host,size,count);
    };
    rotate_tensor(2,n*n,one,h1);
    rotate_tensor(4,n*n*n*n,two,h2);
  }

  int active_size() const override { return n; }
  void core_mo(int nao,const double* active,const double* core,double* h) override {
    const double alpha=1.,zero=0.;
    orb.upload(active,size_t(nao)*n);
    tmp.upload(core,size_t(nao)*nao);
    out.resize(size_t(nao)*n);
    u.resize(n*n);
    check(cublasDgemm(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,n,nao,nao,&alpha,orb.p,nao,tmp.p,nao,&zero,out.p,n));
    check(cublasDgemm(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,n,n,nao,&alpha,out.p,n,orb.p,nao,&zero,u.p,n));
    u.download(h,n*n);
  }
  void pack_mo(const double* h,const double* eri,double* hp,double* vp) override {
    const int p=n*(n+1)/2;
    one.upload(h,n*n);
    two.upload(eri,n*n*n*n);
    u.resize(p);
    tmp.resize(p*p);
    ci_rdm::pack_mo<<<(p*p+127)/128,128>>>(n,one.p,two.p,u.p,tmp.p);
    u.download(hp,p);
    tmp.download(vp,p*p);
    ++mo_count;
  }

  // At convergence the MO Fock blocks already exist for this very
  // density. Diagonalize each block separately, retaining the active
  // rotation for the final CI audit and the occupations for Reference.
  void semicanonical(int nao,int c,int v,const double* coeff,const double* fc,const double* fa,
                     const double* rdm,double* rotated,double* eig,double* occup,double* trans) override {
    const int m=c+n+v;
    const double alpha=1.,zero=0.;
    one.upload(fc,size_t(m)*m);
    two.upload(fa,size_t(m)*m);
    orb.upload(coeff,size_t(nao)*m);
    out.resize(size_t(nao)*m);
    tmp.upload(rdm,n*n);
    std::fill_n(eig,m,0.);
    std::fill_n(occup,c,2.);
    std::fill_n(occup+c+n,v,0.);
    auto block=[&](int start,int b) {
      if (!b) return;
      u.resize(size_t(b)*b);
      ci_rdm::fock_block<<<(b*b+127)/128,128>>>(m,b,start,one.p,two.p,u.p);
      diagonalize(b);
      dav.values.download(eig+start,b);
      const size_t off=size_t(start)*nao;
      check(cublasDgemm(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,nao,b,b,&alpha,orb.p+off,nao,u.p,b,
                        &zero,out.p+off,nao));
    };
    block(0,c);
    if (trans) {
      block(c,n);
      u.download(trans,n*n);
      d.resize(n);
      ci_rdm::active_occupations<<<1,32>>>(n,u.p,tmp.p,d.p);
      d.download(occup+c,n);
    } else {
      check(cudaMemcpyAsync(out.p+size_t(c)*nao,orb.p+size_t(c)*nao,
                            size_t(nao)*n*sizeof(double),cudaMemcpyDeviceToDevice));
      for (int i=0;i<n;++i) occup[c+i]=rdm[(n+1)*i];
    }
    block(c+n,v);
    out.download(rotated,size_t(nao)*m);
    ++semi_count;
  }
  void diagonalize(int b) {
    if (!dav.solver) ci_dav::State::require(cusolverDnCreate(&dav.solver));
    dav.values.resize(b);
    dav.status.resize(1);
    dav.diagonalize(u.p,b);
    dav.read_status();
  }
  void natural(const double* rdm,double* trans,double* occ,int nao,const double* old,double* active) override {
    u.upload(rdm,n*n);
    ci_rdm::holes<<<(n*n+127)/128,128>>>(n,u.p);
    diagonalize(n);
    orb.upload(old,nao*n);
    out.resize(nao*n);
    const double alpha=1.,zero=0.;
    check(cublasDgemm(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,nao,n,n,&alpha,orb.p,nao,u.p,n,&zero,out.p,nao));
    u.download(trans,n*n);
    dav.values.download(occ,n);
    out.download(active,nao*n);
    ++natural_count;
  }
};
#endif

std::unique_ptr<CasGenerators> make_cas_generators(int n,int rows,int roots,CiCsr ex) {
#ifdef BAGEL_CAS_SOLVER
  auto result=std::make_unique<StreamedGenerators>();
  if (result->sigma.setup_verified(n,rows,roots,ex,true)) return result;
#endif
  return {};
}

std::unique_ptr<CasCI> make_cas_ci(int n,int rows,int ndet,int states,double fraction,
                                  const uint32_t* offsets,const uint32_t* columns,const double* values,
                                  CiCsr ex,CiCsr compress,CiCsr expand,const plan::CiPlan& config) {
#ifdef BAGEL_CAS_SOLVER
  // Budget all roots, Davidson and recycled Schur workspaces in addition to DF.
  if (!(fraction>0. && fraction<=1.) || !offsets || !columns || !values ||
      n<2 || n>32 || rows<states || states<1 || states>32 || ndet<rows ||
      size_t(rows)*n*n*states>size_t(INT_MAX) || size_t(ndet)*states>size_t(INT_MAX)) return {};
  size_t free=0,total=0;
  check(cudaMemGetInfo(&free,&total));
  // The implicit diagonal caches one structural flag per CSF row.
  const size_t est=plan::batched_bytes(n,rows,ndet,states,offsets[size_t(rows)*n*(n+1)/2],
                                       ex.nnz,compress.nnz,expand.nnz);
  const size_t available=MemoryBudget{free,total}.remaining(fraction,device_traffic().live);
  const size_t streamed=plan::streamed_bytes(n,rows,ndet,states,ex.nnz,compress.nnz,expand.nnz);
  const auto route=plan::ci_route(available,est,streamed);
  std::printf("  CUDA_CI_ROUTE selected=%s available=%zu batched=%zu streamed=%zu\n",
              route==plan::CiRoute::batched ? "batched" :
              route==plan::CiRoute::streamed ? "streamed" : "host",available,est,streamed);
  if (route==plan::CiRoute::batched)
    return std::make_unique<DeviceCI<>>(n,rows,ndet,states,offsets,columns,values,ex,compress,expand,
                                         config.matrix_budget(available-est),config);
  if (route==plan::CiRoute::streamed) {
    try {
      return std::make_unique<DeviceCI<WideSigma>>(n,rows,ndet,states,offsets,columns,values,ex,compress,expand,
                                                  config.matrix_budget(available-streamed),config);
    } catch (const UnsupportedStreamedTable&) {
      std::printf("  CUDA_CI_ROUTE selected=host reason=incompatible_table\n");
    }
  }
  return {};
#else
  return {};
#endif
}

} }

// Include outside bagel::gpu. The template graph also serves SMITH's
// higher-density kernels, without linking any Davidson code into SMITH.
#include "table_free.cuh"
