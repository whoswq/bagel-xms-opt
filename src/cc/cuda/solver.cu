// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/util/cuda/runtime.cuh>
#include <src/util/cuda/resources.h>
#include <src/cc/iterate.h>
#include <src/cc/cuda/cc3_search.cuh>
#include <src/cc/eom.h>
#include <src/cc/triples_plan.h>
#include <src/cc/cuda/precision.cuh>
#include <src/cc/cuda/z.cuh>

namespace bagel { namespace cc {
namespace {
using gpu::check;
constexpr int threads=256, max_blocks=256;

template<class Op> __global__ void apply(size_t n, Op fn) {
  for (size_t i=size_t(blockDim.x)*blockIdx.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x)
    fn(i);
}

__device__ double warp_sum(double a) {
  for (int i=16;i>0;i/=2) a+=__shfl_down_sync(0xffffffff,a,i);
  return a;
}

// A single warp owns a row, with at most 32 loads per lane and term.
// Avoid dispatching five GEMVs and the intermediate [ki,lc] permutation.
__global__ void short_fock(int x,const double* spin,const double* t1,const double* fov,double* f) {
  const int row=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
  if (row>=x) return;
  double dot=0.;
  for (int j=lane;j<x;j+=32) dot+=spin[row*x+j]*t1[j];
  dot=warp_sum(dot);
  if (!lane) f[row]=4.*dot+fov[row];
}

__global__ void short_singles(int o,int v,const double* ovoo,const double* ovov,
    const double* foo,const double* t1,const double* u,const double* f,double* loo,double* r1) {
  const int row=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32,x=o*v;
  double a=0.,b=0.;
  if (row<x) {
    for (int j=lane;j<x;j+=32) {
      a+=ovov[row*x+j]*t1[j];
      b+=u[row*x+j]*f[j];
    }
    a=warp_sum(a); b=warp_sum(b);
    if (!lane) r1[row]=(r1[row]+2.*a)+b;
  } else if (row<x+o*o) {
    const int ki=row-x,k=ki/o,i=ki%o;
    for (int j=lane;j<x;j+=32) {
      a+=ovoo[j*o*o+ki]*t1[j];
      b+=ovoo[((k*v+j%v)*o+j/v)*o+i]*t1[j];
    }
    a=warp_sum(a); b=warp_sum(b);
    if (!lane) loo[ki]=((loo[ki]+foo[ki])+2.*a)-b;
  }
}
__device__ void reduce_block(double a,double* out) {
  __shared__ double sums[threads/32];
  a=warp_sum(a);
  if (!(threadIdx.x%32)) sums[threadIdx.x/32]=a;
  __syncthreads();
  if (threadIdx.x<32) {
    a=warp_sum(threadIdx.x<threads/32 ? sums[threadIdx.x] : 0.);
    if (!threadIdx.x) *out=a;
  }
}

// Small DIIS spaces share one traversal for the Jacobi defect, energy,
// and newest Gram column. Keep the previous vector in FP64. The single
// precision reciprocal scales only the residual, never the amplitude.
constexpr int fused_depth=8;
constexpr int reductions=(1+fused_depth)*max_blocks;
template<bool Seed,int Depth>
__global__ void jacobi(int o,int v,int x,int n,const double* eps,const double* eri,const double* t,
                       const double* r,double* next,double* errors,double* partial,int slot,int size) {
  double e=0.;
  double dots[Depth ? Depth : 1]={};
  for (unsigned k=blockIdx.x*blockDim.x+threadIdx.x;k<n;k+=gridDim.x*blockDim.x) {
    double d;
    if (k<x) d=eps[k/v]-eps[o+k%v];
    else {
      int z=k-x, b=z%v, a=z/v%v, j=z/(v*v)%o, i=z/(v*v*o);
      d=eps[i]+eps[j]-eps[o+a]-eps[o+b];
      // Pair symmetry keeps both accesses contiguous along b.
      e+=(2*eri[(i*v+a)*x+j*v+b]-eri[(j*v+a)*x+i*v+b])*(t[k]+t[i*v+a]*t[j*v+b]);
    }
    const double old=t[k];
    double value;
    if (Seed && fabs(d)>0x1p-120 && fabs(d)<0x1p120) {
      const double scale=__frcp_rn(__double2float_rn(d));
      value=fma(fma(-d,old,r[k]),scale,old);
    } else {
      value=r[k]/d;
    }
    const double err=value-old;
    next[k]=value;
    errors[size_t(slot)*n+k]=err;
    #pragma unroll
    for (int i=0;i<Depth;++i)
      if (i<size) dots[i]+=err*(i==slot ? err : errors[size_t(i)*n+k]);
  }
  // Each warp contributes one row of the reduction table. A second
  // warp pass writes all columns without any device atomics.
  __shared__ double table[Depth+1][threads/32];
  const int lane=threadIdx.x%32,warp=threadIdx.x/32;
  e=warp_sum(e);
  if (!lane) table[0][warp]=e;
  #pragma unroll
  for (int i=0;i<Depth;++i) {
    if (i<size) {
      const double p=warp_sum(dots[i]);
      if (!lane) table[i+1][warp]=p;
    }
  }
  __syncthreads();
  for (int col=warp;col<=min(Depth,size);col+=threads/32) {
    const double total=warp_sum(lane<threads/32 ? table[col][lane] : 0.);
    if (!lane) partial[col*gridDim.x+blockIdx.x]=total;
  }
}

__global__ void finish(int count,const double* partial,double* out) {
  const int col=blockIdx.x;
  reduce_block(threadIdx.x<count ? partial[col*count+threadIdx.x] : 0.,out+col);
}

struct Weights { double w[16]; };

// B.update already waits for the DIIS column. Read the previous pair of
// events after that barrier, without a per-stage stream synchronization.
struct FeedbackTimer {
  cudaEvent_t start{},stop{};
  ~FeedbackTimer() {
    if (start) cudaEventDestroy(start);
    if (stop) cudaEventDestroy(stop);
  }
  void collect(Solution& sol) const {
    if (!stop) return;
    float ms=0;
    check(cudaEventElapsedTime(&ms,start,stop));
    sol.feedback_seconds+=ms*.001;
  }
  void begin(Solution& sol) {
    if (start) collect(sol);
    else {
      check(cudaEventCreate(&start));
      check(cudaEventCreate(&stop));
    }
    check(cudaEventRecord(start));
  }
};

__global__ void extrapolate(size_t n,int size,const double* history,Weights weights,double* t) {
  for (size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x) {
    double y=0.;
    for (int j=0;j<size;++j) y+=weights.w[j]*history[j*n+i];
    t[i]=y;
  }
}

struct Device {
  static constexpr bool device=true;
  const Layout& l;
  const double* g;
  const LadderPlan& plan;
  double* work;
  double* scalars;
  cublasHandle_t handle;
  Precision& precision;
  bool used_z_pairs=false,used_z_group=false,used_z_batch=false;
  cc3::Search search;
  void start_iterations() { precision.start_iterations(); }

  void start_action(eom::Pass pass,EomResult& result) {
    // All fixed products and the final acceptance residual use FP64.
    // No route is active for projections, corrections or orthogonalization.
    if (pass==eom::Pass::verify) {
      if (precision.route && precision.route->stats.ozaki_calls) result.moduli=precision.moduli;
      precision.finish();
    } else if (!precision.eom) {
      precision.eom=true;
      if (precision.opt.eom.threshold>=1.e-10) precision.select(precision.opt.iteration_moduli);
    }
    precision.in_action=true;
  }
  void end_action() { precision.in_action=false; }

  void short_f(const double* spin,const double* t1,const double* fov,double* f) {
    short_fock<<<(l.x+7)/8,256>>>(l.x,spin,t1,fov,f);
    check(cudaGetLastError());
  }
  void short_r(const double* ovoo,const double* ovov,const double* foo,const double* t1,
               const double* u,const double* f,double* loo,double* r1) {
    short_singles<<<(l.x+l.o*l.o+7)/8,256>>>(l.o,l.v,ovoo,ovov,foo,t1,u,f,loo,r1);
    check(cudaGetLastError());
  }
  bool refine(double norm,double tol,bool done) {
    const bool check_triples=search.refine(norm,tol,done);
    return precision.refine(norm,tol,done) || check_triples;
  }

  static cublasOperation_t op(char c) { return c=='N' ? CUBLAS_OP_N : CUBLAS_OP_T; }
  void gemm(char a,char b,int m,int n,int k,double alpha,const double* A,const double* B,double beta,double* C) {
    auto native=[&] {
      check(cublasDgemm(handle,op(b),op(a),n,m,k,&alpha,B,b=='N'?n:k,A,a=='N'?k:m,&beta,C,n));
    };
    if (!precision.eligible(m,n,k,alpha)) return native();
    auto& route=*precision.route;
#ifdef BAGEL_GEMMUL8
    // A row panel of the particle-hole product still uses the entire
    // right operand. Keep its encoding only for adjacent equal panels.
    if (precision.opt.eom.roots && a=='N' && b=='N' && m==n && n==k && size_t(m)==l.x) {
      const size_t square=size_t(m)*m;
      const size_t full=square*(6*precision.moduli+8);
      const int cuts=full<=precision.budget ? 1 : 2;
      if (cuts>1 && m>=1024 && precision.budget>=square*(4*precision.moduli+4)) {
        const int width=(m+1)/2;
        for (int i=0;i<m;i+=width) {
          const int take=std::min(width,m-i);
          const double* panel=A+size_t(i)*k;
          double* output=C+size_t(i)*n;
          route.gemm_with_native(handle,CUBLAS_OP_N,n,take,k,B,panel,output,beta!=0,
                                 i!=0 && take==width,precision.budget,[&] {
            check(cublasDgemm(handle,CUBLAS_OP_N,CUBLAS_OP_N,n,take,k,&alpha,
                              B,n,panel,k,&beta,output,n));
          });
        }
        return;
      }
    }
#endif
    if (a=='T') route.gemm_with_native<true>(handle,op(b),n,m,k,B,A,C,beta!=0,false,precision.budget,native);
    else route.gemm_with_native(handle,op(b),n,m,k,B,A,C,beta!=0,false,precision.budget,native);
  }
  void batch(char a,char b,int m,int n,int k,double alpha,const double* A,const double* B,double beta,double* C,
             size_t count,size_t stride_a,size_t stride_b) {
    if (precision.eligible(m,n,k,alpha)) {
      for (size_t i=0;i<count;++i)
        gemm(a,b,m,n,k,alpha,A+stride_a*i,B+stride_b*i,beta,C+size_t(m)*n*i);
      return;
    }
    check(cublasDgemmStridedBatched(handle,op(b),op(a),n,m,k,&alpha,B,b=='N'?n:k,stride_b,
                                   A,a=='N'?k:m,stride_a,&beta,C,n,size_t(m)*n,count));
  }
  template<class F> void map(size_t n, F fn) {
    const int blocks=std::min<size_t>(65535,(n+threads-1)/threads);
    apply<<<blocks,threads>>>(n,fn);
    check(cudaGetLastError());
  }
  void contract_z(const double* tau,const double* ovvv,double* z,double* panel,double* result,bool pairs) {
    const size_t o=l.o,v=l.v,offset=2*l.P*l.P;
    // Splitting into two small channels can exclude both from the
    // mixed-precision route. In that case prefer the wider grouped Z.
    if (pairs && (!precision.route ||
        (l.P>=512 && precision.eligible(l.I,paired::z_width(*this),l.P,1.)))) {
      paired::z(*this,ovvv,z,panel,result);
      used_z_pairs=true;
      return;
    }
    if (precision.route && plan.cached &&
        z_detail::contract<false>(*this,o,v,plan.words-offset,precision.budget,
                                  tau,ovvv,z,work+offset)) {
      used_z_group=true;
      return;
    }
    used_z_batch=true;
    batch('N','N',o*o,v,v*v,1.,tau,ovvv,0.,z,o,0,v*v*v);
  }
  void ladder(double* dst,const double* tau) {
    // In a wide basis P x P can fit, but recoding a whole channel may
    // not. Stream rows on device and scatter a compact output per tile.
#ifdef BAGEL_GEMMUL8
    const size_t p=l.P,h=l.I;
    if (plan.cached && precision.route && h>=64 && p>=8192 && p<=65536 &&
        precision.budget>=size_t(1024)*p*32) {
      const size_t stripe=std::min<size_t>(2048,precision.budget/(p*32)/256*256);
      double* x=work+2*p*p;
      double* y=x+2*h*p;
      map(h*p,PackTau{int(l.o),int(l.v),int(p),h*p,tau,x});
      // Process the remainder first. A cold first shape cannot disqualify
      // all full stripes just because the library was loaded on demand.
      for (size_t off=0;off<p;) {
        const size_t rows=(!off && p%stripe) ? p%stripe : stripe;
        for (int c=0;c<2;++c) {
          const double* channel=work+(c*p+off)*p;
          const double* amplitudes=x+c*h*p;
          double* result=y+c*h*rows;
          const double one=1., zero=0.;
          auto native=[&] {
            check(cublasDgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,rows,h,p,&one,
                              channel,p,amplitudes,p,&zero,result,rows));
          };
          precision.route->gemm_with_native<false,64>(handle,CUBLAS_OP_T,rows,h,p,channel,
              amplitudes,result,false,false,precision.budget,native);
        }
        map(h*rows,Scatter{int(l.o),int(l.v),int(rows),int(off),h*rows,y,dst});
        off+=rows;
      }
      return;
    }
#endif
    ladder_product(*this,l,plan,g+l.vv,work,dst,tau);
  }

  double update(const double* t,const double* r,double* candidate,double* errors,int slot,int size,double* column) {
    const int blocks=std::min<size_t>(max_blocks,(l.n+threads-1)/threads);
    double* partial=scalars+17;
    const bool fused=size<=fused_depth;
    if (precision.seed) {
      ++precision.seed_steps;
      if (fused) jacobi<true,fused_depth><<<blocks,threads>>>(l.o,l.v,l.x,l.n,g,g+l.ovov,t,r,candidate,errors,partial,slot,size);
      else jacobi<true,0><<<blocks,threads>>>(l.o,l.v,l.x,l.n,g,g+l.ovov,t,r,candidate,errors,partial,slot,size);
    } else {
      if (fused) jacobi<false,fused_depth><<<blocks,threads>>>(l.o,l.v,l.x,l.n,g,g+l.ovov,t,r,candidate,errors,partial,slot,size);
      else jacobi<false,0><<<blocks,threads>>>(l.o,l.v,l.x,l.n,g,g+l.ovov,t,r,candidate,errors,partial,slot,size);
    }
    check(cudaGetLastError());
    finish<<<fused ? size+1 : 1,threads>>>(blocks,partial,scalars);
    check(cudaGetLastError());
    if (!fused) {
      const double one=1., zero=0.;
      check(cublasDgemv(handle,CUBLAS_OP_T,l.n,size,&one,errors,l.n,errors+l.n*slot,1,&zero,scalars+1,1));
    }
    double summary[17];
    check(cudaMemcpy(summary,scalars,(size+1)*sizeof(double),cudaMemcpyDeviceToHost));
    gpu::device_traffic().d2h+=(size+1)*sizeof(double);
    std::copy_n(summary+1,size,column);
    return summary[0];
  }
  void mix(const double* history,int size,const double* weights,double* t) {
    Weights w{};
    std::copy_n(weights,size,w.w);
    const int blocks=std::min<size_t>(65535,(l.n+threads-1)/threads);
    extrapolate<<<blocks,threads>>>(l.n,size,history,w,t);
    check(cudaGetLastError());
  }
};

struct EomTransfer {
  void zero(double* d,size_t n) { check(cudaMemsetAsync(d,0,n*sizeof(double))); }
  void copy(double* d,const double* s,size_t n) {
    check(cudaMemcpyAsync(d,s,n*sizeof(double),cudaMemcpyDeviceToDevice));
  }
  void put(double* d,const double* s,size_t n) {
    check(cudaMemcpy(d,s,n*sizeof(double),cudaMemcpyHostToDevice));
    gpu::device_traffic().h2d+=n*sizeof(double);
  }
  void get(double* d,const double* s,size_t n) {
    check(cudaMemcpy(d,s,n*sizeof(double),cudaMemcpyDeviceToHost));
    gpu::device_traffic().d2h+=n*sizeof(double);
  }
};

// cuBLAS loads FP64 kernels lazily, independently of cublasCreate. Warm
// the operation families used in the fixed residual while the CPU builds
// the reference. Scratch is zeroed, private, and released before sizing
// the solve. 768 KiB is below the minimum positive device_mib (1 MiB).
void prime_products(cublasHandle_t handle) {
  constexpr int n=128, stride=n*n, words=6*stride;
  gpu::Buffer<> tmp;
  try { tmp.resize(words); }
  catch (const std::runtime_error&) {
    if (cudaGetLastError()==cudaErrorMemoryAllocation) return;
    throw;
  }
  check(cudaMemsetAsync(tmp.p,0,words*sizeof(double)));
  double *a=tmp.p, *b=a+2*stride, *c=b+2*stride;
  const double one=1., zero=0.;
  auto products=[&] {
    check(cublasDgemm(handle,CUBLAS_OP_N,CUBLAS_OP_N,n,n,n,&one,a,n,b,n,&zero,c,n));
    check(cublasDgemm(handle,CUBLAS_OP_N,CUBLAS_OP_T,n,n,n,&one,a,n,b,n,&zero,c,n));
    check(cublasDgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,n,n,n,&one,a,n,b,n,&zero,c,n));
    check(cublasDgemmStridedBatched(handle,CUBLAS_OP_T,CUBLAS_OP_N,n,n,n,
          &one,a,n,stride,b,n,stride,&zero,c,n,stride,2));
  };
  products();
  check(cudaStreamSynchronize(nullptr));
}
} // namespace

// Initialize on an independent thread during MPI, CPU RHF and the MO
// transform. The future transfers exclusive ownership before first use.
std::shared_ptr<gpu::Blas> prepare_cuda(int device) {
  check(cudaSetDevice(device));
  auto blas=std::make_shared<gpu::Blas>();
  check(cublasCreate(&blas->h));
  cudaFuncAttributes attr{};
  check(cudaFuncGetAttributes(&attr,jacobi<false,fused_depth>));
  prime_products(blas->h);
  return blas;
}

// A packed Gram can otherwise grow its transient panel until virtually
// no workspace remains for mixed products. Reserve at most the storage
// of the two encodings, residues and a full validation result. Never
// evict an integral cache or reduce Davidson depth to fund a trial.
static size_t trial_words(const Layout& l,const Options& opt) {
#ifdef BAGEL_GEMMUL8
  if (opt.eom.roots && opt.iteration_moduli && double(l.x)*l.x*l.x>=gpu::ozaki::Route::default_min_work)
    return (l.x*l.x*(6*opt.iteration_moduli+8)+7)/8+131072;
#endif
  return 0;
}

bool dense_eom_fits_gpu(const Layout& l,const Options& opt) {
  check(cudaSetDevice(opt.device));
  gpu::MemoryBudget memory{};
  check(cudaMemGetInfo(&memory.free,&memory.total));
  return dense_eom_fits(l,opt,memory.available(opt.fraction,opt.device_bytes)/sizeof(double),17+reductions);
}

bool solve_gpu(const Layout& l,const Options& opt,const double* g,Solution& sol,bool do_t,gpu::Blas* prepared) {
  check(cudaSetDevice(opt.device));
  gpu::Blas local;
  auto& blas=prepared ? *prepared : local;
  if (!blas.h) check(cublasCreate(&blas.h));
  gpu::MemoryBudget memory{};
  check(cudaMemGetInfo(&memory.free,&memory.total));
  const auto limit=memory.available(opt.fraction,opt.device_bytes)/sizeof(double);
  const size_t base=l.n+l.count+17+reductions;
  const auto available=limit>base ? limit-base : 0;
  const bool fast=opt.iteration_moduli==14;
  Workspace w=ground_workspace(l,opt,available,[fast](const Layout& dims,size_t budget) {
    return cc3::feedback_words(dims,budget,fast);
  });
  const size_t trial=trial_words(l,opt);
  if (!opt.cc3 && trial && w.plan.gram_words && trial<available) {
    Workspace candidate(l,opt.history,available-trial,true);
    if (candidate.plan.gram_words) w=candidate;
  }
  if (!w.plan.tile) {
    std::cout << "CC_FALLBACK stage=" << (opt.cc3?"cc3":"ccsd") << " reason=device_capacity budget=" << limit*sizeof(double) << std::endl;
    return false;
  }
  const auto initial=gpu::device_traffic();
  // A setup using mixed products must not feed the FP64 Jacobian cache.
  const size_t ram=opt.host_bytes/sizeof(double);
  const size_t extra=ram-ram/8>base ? ram-ram/8-base : 0;
  const auto shared=eom::response_plan(l,opt.eom,opt.setup_moduli ? 0 : limit-base,extra,
                                       cc3::gpu_sigma_words);
  bool reuse=shared.shares_ladder(w.plan);
  size_t arena=reuse ? std::max(w.words,shared.words) : w.words;
  size_t predictor=fast && w.feedback && l.x>=512 && available-arena>=8*l.n ? 4*l.n : 0;
  size_t split=0;
  if (predictor && cc3::tensor::available(l.v)) {
    const int slots=cc3::device_detail::Plan(l,w.feedback-cc3::panel_words(l)).slots;
    const size_t need=l.n+cc3::tensor::words(l.v,slots);
    if (need<= (available-arena-predictor)/2) split=need;
  }
  gpu::Buffer<> integrals, t, mem;
  try {
    integrals.resize(l.count);
    t.resize(l.n);
    try { mem.resize(arena+17+reductions+predictor+split); }
    catch (const std::runtime_error&) {
      if ((arena==w.words && !predictor) || cudaGetLastError()!=cudaErrorMemoryAllocation) throw;
      reuse=false;
      predictor=split=0;
      arena=w.words;
      mem.resize(arena+17+reductions);
    }
  } catch (const std::runtime_error&) {
    if (cudaGetLastError()!=cudaErrorMemoryAllocation) throw;
    std::cout << "CC_FALLBACK stage=" << (opt.cc3?"cc3":"ccsd") << " reason=device_allocation" << std::endl;
    return false;
  }
  integrals.upload(g,l.count);
  t.upload(sol.t);
  Precision precision(opt,(limit-base-arena-predictor-split)*sizeof(double));
  bool compact=false,split_used=false;
  {
    Device backend{l,integrals.p,w.plan,mem.p+arena-w.plan.words,mem.p+arena,blas.h,precision};
    if (predictor) backend.search.anchor=mem.p+arena+17+reductions;
    if (split) backend.search.integer=backend.search.anchor+predictor;
    FeedbackTimer timer;
    iterate(backend,opt,l,w,integrals.p,t.p,mem.p,sol,
        [&](const double* amps,double* r,double* work,size_t words,bool first) {
          timer.begin(sol);
          cc3::Panels p(l,work);
          if (!backend.search.predict(blas.h,l,amps,r,work,opt.norm_threshold)) {
            cc3::dress(backend,l,integrals.p,amps,p);
            backend.search.apply(blas.h,l,integrals.p,amps+l.x,p,r,words-cc3::panel_words(l),first,fast);
          }
          check(cudaEventRecord(timer.stop));
        });
    timer.collect(sol);
    compact=backend.search.route.compact;
    split_used=backend.search.split_steps!=0;
    if (w.feedback)
      std::cout<<"CC3_SEARCH fp32_steps="<<backend.search.steps<<" fp64_steps="<<backend.search.native_steps
               <<" reused_steps="<<backend.search.reused<<" tensor_steps="<<backend.search.split_steps
               <<" rechecks="<<backend.search.rechecks<<" rejected="<<backend.search.rejected
               <<" verification=fp64"<<std::endl;
    std::cout<<"CC_Z pairs="<<backend.used_z_pairs<<" group="<<backend.used_z_group
             <<" batch="<<backend.used_z_batch<<std::endl;
  }
  // Release DIIS, ladder and residual storage before sizing the triples
  // batch. Keep the immutable integrals and amplitudes on this device.
  precision.finish();
  std::cout << "CC_UPDATE fp32_steps=" << precision.seed_steps << " fused_depth=" << fused_depth
            << " kept_history=" << precision.kept << std::endl;
  const auto peak=gpu::device_traffic().live-initial.live+precision.peak;
  if (!reuse) mem.clear();
  if (opt.eom.roots) {
    const auto begin=gpu::Clock::now();
    check(cudaMemGetInfo(&memory.free,&memory.total));
    const size_t live=(l.count+l.n)*sizeof(double);
    const size_t bytes=memory.remaining(opt.fraction,live,opt.device_bytes);
    const size_t budget=bytes/sizeof(double);
    eom::Plan p=reuse ? shared : eom::response_plan(l,opt.eom,budget,extra,cc3::gpu_sigma_words);
    if (!opt.cc3 && !reuse && trial && p.words && p.plan.gram_words && trial<budget) {
      const eom::Plan candidate(l,opt.eom,budget-trial,extra);
      if (candidate.words && candidate.plan.gram_words && candidate.space==p.space &&
          candidate.host==p.host && candidate.ladder==p.ladder) p=candidate;
    }
    if (!reuse && p.words) {
      try { mem.resize(p.words); }
      catch (const std::runtime_error&) {
        if (cudaGetLastError()!=cudaErrorMemoryAllocation) throw;
      }
    }
    if (!mem.p) {
      std::cout<<"CC_FALLBACK stage=eom reason="<<(p.words?"device_allocation":"device_capacity")
               <<" budget="<<bytes<<std::endl;
      t.download(sol.t.data(),l.n);
    } else {
      precision.peak=0;
      cc3::ResponseSearch search;
      if (split_used && !reuse && p.feedback && opt.eom.threshold>=1.e-10)
        search.prepare(l,(budget-p.words)/2,p.feedback);
      const size_t spare=reuse ? limit-(l.count+l.n+mem.count) : budget-p.words-search.storage.count;
      if (p.feedback) search.ground.prepare(l,spare/2);
      precision.budget=reuse ? 0 : (spare-search.ground.data.count)*sizeof(double);
      const size_t offset=reuse ? arena-p.plan.words : p.ladder;
      Device backend{l,integrals.p,p.plan,mem.p+offset,nullptr,blas.h,precision};
      const auto before=gpu::device_traffic();
      eom::solve(backend,EomTransfer{},p,opt.eom,g,t.p,mem.p,sol.eom,reuse,
        [&](const double* u,double omega,double* s,double* work,size_t words,eom::Evaluation mode) {
          search.apply(backend,blas.h,l,integrals.p,t.p,u,omega,s,work,words,compact,mode.verify,mode.model_residual);
        });
      if (search.actions || search.single_actions) sol.eom.moduli=14;
      const auto after=gpu::device_traffic();
      sol.eom.seconds=std::chrono::duration<double>(gpu::Clock::now()-begin).count();
      const size_t cache=search.ground.data.count;
      std::cout<<"EOM_CUDA device="<<opt.device<<" bytes="<<(mem.count+search.storage.count+cache)*sizeof(double)+live+precision.peak
               <<" ground_cache_bytes="<<cache*sizeof(double)
               <<" tensor_actions="<<search.actions<<" fp32_actions="<<search.single_actions
               <<" h2d="<<after.h2d-before.h2d<<" d2h="<<after.d2h-before.d2h<<std::endl;
    }
  }
  if (do_t) {
    const auto begin=gpu::Clock::now();
    const double* d=integrals.p;
    const triples_detail::Arrays input{int(l.o),int(l.v),d,t.p,t.p+l.x,d+l.ovov,d+l.ovoo,d+l.ovvv,nullptr};
    sol.triples_done=triples_detail::cuda_energy(input,opt.device_bytes,opt.fraction,opt.device,sol.triples_energy,
                                                (l.count+l.n)*sizeof(double),opt.setup_moduli != 0);
    sol.triples_seconds=std::chrono::duration<double>(gpu::Clock::now()-begin).count();
    if (!sol.triples_done) t.download(sol.t.data(),l.n);
  }
  const auto now=gpu::device_traffic();
  std::cout << "CC_CUDA device=" << opt.device << " ccsd_bytes=" << peak << " handoff=" << sol.triples_done
            << " h2d=" << now.h2d-initial.h2d << " d2h=" << now.d2h-initial.d2h << std::endl;
  return true;
}
} }
