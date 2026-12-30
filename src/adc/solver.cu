// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/adc/action.h>
#include <src/adc/accelerate.cuh>
#include <src/adc/transform.cuh>
#include <src/adc/search.cuh>

namespace bagel { namespace adc {
namespace {
using gpu::check;
using gpu::Buffer;
using gpu::device_traffic;
constexpr int blocks=pairs::blocks,threads=256;
template<class Op>
__global__ void elements(size_t n,Op f) {
  for (size_t k=blockIdx.x*blockDim.x+threadIdx.x;k<n;k+=blockDim.x*gridDim.x) f(k);
}

// Panels run on the same stream. Carry partial sums through the entire
// action without atomics or per-panel transfers to the host.
__global__ void resolvent(size_t n,Fold f,double* partial) {
  __shared__ double a[threads];
  const int t=threadIdx.x;
  double sum=0;
  for (size_t k=blockIdx.x*blockDim.x+t;k<n;k+=blockDim.x*gridDim.x) sum+=f(k);
  a[t]=sum;
  __syncthreads();
  for (int j=threads/2;j>0;j/=2) {
    if (t<j) a[t]+=a[t+j];
    __syncthreads();
  }
  if (!t) partial[blockIdx.x]=a[0]+(f.start ? partial[blockIdx.x]:0.);
}

__global__ void reduce_norm(double* partial) {
  __shared__ double a[blocks];
  const int t=threadIdx.x;
  a[t]=partial[t];
  __syncthreads();
  for (int j=blocks/2;j>0;j/=2) {
    if (t<j) a[t]+=a[t+j];
    __syncthreads();
  }
  if (!t) partial[0]=a[0];
}

struct Device {
  cublasHandle_t h;
  Buffer<int> index{256};
  Buffer<> partial{2*blocks};
  search::Products products;
  std::unique_ptr<Accelerate> accel;
  size_t capacity=0,scratch=0,accel_peak=0;
  int exact_actions=0;
  PairMode mode=PairMode::single;
  size_t pairs_done=0;
  static constexpr bool has_block=true;
  bool block() const { return mode!=PairMode::single; }
  bool bundle_vv() const { return mode==PairMode::factors || mode==PairMode::dense; }
  void four(bool trans,int rows,int cols,int x,const double* t,const double* a,const double* b,
            double* c,double* d,bool add) {
    if (trans) search::apply_t<true,2><<<(rows+31)/32,256>>>(rows,cols,x,t,a,b,c,d,add);
    else search::apply_t<false,2><<<rows,256>>>(rows,cols,x,t,a,b,c,d,add);
    check(cudaGetLastError());
  }
  void fold_pair(int o,int v,int q,int tile,const double* d,const double* ov,
                 double* w,double* u,double* p,double w0,double w1,double& n0,double& n1) {
    ++pairs_done;
    // On narrow panels both oo permutations overlap the packed B_ov.
    const bool overlap=4*tile*v<3*q;
    if (overlap) products.encoded=false;
    if (mode==PairMode::dense) {
      products.pair(h,o,v,q,d,ov,w,u,w0,w1,partial.p);
    } else {
      double* second=w+size_t(o)*v*q;
      if (!products.direct(h,o,v,q,tile,d,ov,w,u,p,w,w0,partial.p) ||
          !products.direct(h,o,v,q,tile,d,ov,second,u,p,second,w1,partial.p+blocks))
        throw std::logic_error("ADC pair layout");
    }
    reduce_norm<<<1,blocks>>>(partial.p);
    check(cudaGetLastError());
    reduce_norm<<<1,blocks>>>(partial.p+blocks);
    check(cudaGetLastError());
    download(&n0,partial.p,1);
    download(&n1,partial.p+blocks,1);
    if (overlap) products.encoded=false;
  }
  bool refine(bool enable) {
    if (enable && capacity) {
      products.buf.clear();
      accel.reset(new Accelerate(capacity));
    } else if (!enable && accel) {
      accel->report("refine");
      accel_peak=std::max(accel_peak,accel->bytes());
      accel.reset();
    }
    return bool(accel);
  }
  void begin(bool exact) {
    if (!exact) {
      refine(false);
      products.buf.resize(scratch/sizeof(float));
    }
    products.active=!exact && products.buf.count;
    if (!products.active && !accel) ++exact_actions;
  }
  void copy(double* dst,const double* src,size_t n) {
    check(cudaMemcpyAsync(dst,src,n*8,cudaMemcpyDeviceToDevice));
  }
  explicit Device(cublasHandle_t handle) : h(handle) {}
  bool paired(int n,const double* t,const double* a,const double* b,double* x,double* y) {
    if (n<1024) return false;
    search::apply_t<false,1><<<n,256>>>(n,n,n,t,a,b,x,y,false);
    check(cudaGetLastError());
    return true;
  }
  void upload(double* dst,const double* src,size_t n) {
    check(cudaMemcpy(dst,src,n*8,cudaMemcpyHostToDevice));
    device_traffic().h2d+=n*8;
  }
  void download(double* dst,const double* src,size_t n) {
    check(cudaMemcpy(dst,src,n*8,cudaMemcpyDeviceToHost));
    device_traffic().d2h+=n*8;
  }
  template<class Op> void each(size_t n,Op f) {
    elements<<<std::min<size_t>(65535,(n+threads-1)/threads),threads>>>(n,f);
    check(cudaGetLastError());
  }
  void cis(Cis op) {
    index.upload(op.ix,op.n);
    op.ix=index.p;
    each(op.n*op.n,op);
  }
  double norm() {
    reduce_norm<<<1,blocks>>>(partial.p);
    check(cudaGetLastError());
    double sum;
    partial.download(&sum,1);
    return sum;
  }
  bool direct(int o,int v,int q,int tile,const double* d,const double* ov,double* w,
              double* u,double* p,double* out,double omega,double& result) {
    if (!products.direct(h,o,v,q,tile,d,ov,w,u,p,out,omega,partial.p)) return false;
    result=norm();
    return true;
  }
  double fold(size_t n,Fold op,size_t total) {
    if (op.start+op.rows!=op.cols) throw std::logic_error("Invalid ADC(2) occupied block");
    if (op.v>=32 && n>=262144)
      pairs::launch(op.v,op.rows,op.cols,op.start,op.d,op.u,op.p,op.omega,op.full,partial.p);
    else {
      resolvent<<<blocks,threads>>>(n,op,partial.p);
      check(cudaGetLastError());
    }
    return op.cols<total ? 0.:norm();
  }
  void mm(char ta,char tb,int m,int n,int k,double alpha,const double* a,
          const double* b,double beta,double* c) {
    if (accel) return accel->mm(h,ta,tb,m,n,k,alpha,a,ta=='N'?k:m,b,tb=='N'?n:k,beta,c);
    if (products.run(h,ta,tb,m,n,k,alpha,a,ta=='N'?k:m,b,tb=='N'?n:k,beta,c)) return;
    auto trans=[](char t) {return t=='N' ? CUBLAS_OP_N:CUBLAS_OP_T;};
    check(cublasDgemm(h,trans(tb),trans(ta),n,m,k,&alpha,b,tb=='N'?n:k,
                      a,ta=='N'?k:m,&beta,c,n));
  }
  void back(int r,int q,int n,int ld,const double* p,const double* ov,double* h_out) {
    if (accel) return accel->mm(h,'T','N',r,q,n,1,p,ld,ov,q,1,h_out);
    if (products.run(h,'T','N',r,q,n,1,p,ld,ov,q,1,h_out)) return;
    const double one=1.;
    check(cublasDgemm(h,CUBLAS_OP_N,CUBLAS_OP_T,q,r,n,&one,ov,q,p,ld,&one,h_out,q));
  }
  double dot(int n,const double* a,const double* b) {
    double x;
    check(cublasDdot(h,n,a,1,b,1,&x));
    return x;
  }
  void add(int n,double f,const double* a,double* b) {
    check(cublasDaxpy(h,n,&f,a,1,b,1));
  }
};
}

// Only used for a capacity rejection with a device-only RHF handoff.
// Copy consecutive triangle rows, then fill the missing half on the host.
void restore_ao(const Input& s,double* dst) {
  if (!s.lease || !s.lease->owner || !s.lease->raw || s.lease->whitened)
    throw std::logic_error("Cannot restore ADC(2) AO tensor");
  const size_t n=s.nao,q=s.q;
  for (size_t i=0;i<n;++i) {
    check(cudaMemcpy(dst+i*n*q,s.lease->raw+i*(i+1)/2*q,(i+1)*q*8,cudaMemcpyDeviceToHost));
    device_traffic().d2h+=(i+1)*q*8;
    for (size_t j=0;j<i;++j) std::copy_n(dst+(i*n+j)*q,q,dst+(j*n+i)*q);
  }
}

bool solve_gpu(const Input& s,Result& result) {
  const auto start=gpu::Clock::now();
  check(cudaSetDevice(s.device));
  gpu::Blas handle;
  check(cublasCreate(&handle.h));
  auto& traffic=device_traffic();
  const auto previous=traffic;
  const size_t o=s.o,v=s.v,q=s.q;
  const size_t factors=(o*o+o*v+v*v)*q;
  const bool reuse=s.lease && bool(s.lease->owner);
  if (reuse && (s.lease->device!=s.device || s.lease->whitened || !s.lease->raw ||
      !s.lease->metric || size_t(s.lease->n)!=s.nao || size_t(s.lease->q)!=q))
    throw std::logic_error("Invalid ADC(2) DF handoff");
  // Only the transform competes with the inherited AO triangle. Check
  // both phases before relinquishing the last copy of the raw integrals.
  const size_t live=reuse ? 8*(s.nao*(s.nao+1)/2+q)*q : 0;
  gpu::MemoryBudget mem;
  check(cudaMemGetInfo(&mem.free,&mem.total));
  mem.free+=std::min(live,mem.total-mem.free);
  const size_t bytes=mem.available(s.fraction,s.device_cap,size_t(8)<<20);
  if (bytes<8*factors+live || (!s.dump.empty() && s.host/8<factors)) return false;
  Plan l;
  // Shrink optional FP32 scratch before moving a resident T to the host.
  size_t scratch=0;
  auto fit=[&](size_t spill_words) {
    const size_t limit=s.fast ? std::min({size_t(512)<<20,bytes/24,8*o*v*(o*v+2*q)}) : 0;
    for (scratch=limit;scratch>=(size_t(2)<<20);scratch/=2)
      if (l.fit(s,(bytes-scratch)/8,spill_words)) return true;
    scratch=0;
    return l.fit(s,bytes/8,spill_words);
  };
  if (!fit(0) && !fit(s.host/8)) return false;
  Buffer<> df(factors);
  auto oo=df.p,ov=oo+o*o*q,vv=ov+o*v*q;
  if (!transform_gpu(handle.h,bytes-live-8*factors,s.nao,o,v,q,s.ao,s.metric,s.coeff,oo,ov,vv,
                     reuse ? s.lease:nullptr)) return false;
  if (s.lease) *s.lease={};
  result.transform=std::chrono::duration<double>(gpu::Clock::now()-start).count();
  if (!s.dump.empty()) {
    Vector host(factors);
    df.download(host.data(),factors);
    write_factors(s,host.data(),host.data()+(ov-oo),host.data()+(vv-oo));
  }
  Buffer<> work(l.work);
  Device engine(handle.h);
  engine.scratch=scratch;
#ifdef BAGEL_GEMMUL8
  if (scratch && double(o*v)*(o*v)*q>=2.e10) {
    engine.capacity=std::min(size_t(1536)<<20,bytes-8*(l.factors+l.work));
    engine.accel.reset(new Accelerate(engine.capacity));
  }
#endif
  Action<Device> op(engine,s,l,df.p,work.p);
  result.corr=op.prepare();
  if (engine.accel) {
    engine.accel->report("mp2");
    engine.accel_peak=engine.accel->bytes();
    engine.accel.reset();
  }
  const size_t fixed=8*(l.factors+l.work);
  auto& products=engine.products;
  if (scratch && o>=16 && double(o)*v*v*q>=2.e8 && v*v*q<=size_t(std::numeric_limits<int>::max())
      && v*v*q*sizeof(float)<=bytes-fixed-std::max(scratch,engine.capacity)) {
    try {
      products.cache.resize(v*v*q);
    } catch (const std::runtime_error&) {
      if (cudaGetLastError()!=cudaErrorMemoryAllocation) throw;
    }
    if (products.cache.count) {
      products.pack(v,v*q,v*q,vv,products.cache.p);
      products.vv=vv;
    }
  }
  const size_t cache_bytes=products.cache.count*sizeof(float);
  engine.mode=pairing(s,l,scratch,products.vv!=nullptr);
  const size_t reserve=cache_bytes+std::max(scratch,engine.capacity);
  std::cout<<"ADC_PLAN backend=gpu tile="<<l.tile<<" bytes="<<fixed<<" packed="<<l.packed
           <<" scratch="<<reserve<<" spill_bytes="<<8*l.spill<<" reuse_df="<<reuse<<std::endl;
  Input search=s;
  search.fast=scratch>0;
  try {
    davidson(search,op,result);
  } catch (const SearchBreakdown& error) {
    if (!engine.products.calls || result.iterations+2>s.limit) throw;
    std::cout<<"ADC_FALLBACK stage=search reason=unstable_projection backend=gpu precision=fp64"
             <<" iteration="<<result.iterations<<" detail="<<error.what()<<std::endl;
    search.fast=false;
    davidson(search,op,result);
  }
  result.mixed=engine.products.calls>0;
  std::cout<<"ADC_CUDA device="<<s.device<<" bytes="<<fixed+reserve
           <<" vv_cache="<<cache_bytes<<" vv_hits="<<products.hits<<" ozaki_peak="<<engine.accel_peak
           <<" block_pairs="<<engine.pairs_done<<" df_pairs="<<(engine.bundle_vv() ? engine.pairs_done:0)
           <<" t_pairs="<<engine.pairs_done<<" dense_pairs="<<(engine.mode==PairMode::dense ? engine.pairs_done:0)
           <<" compressed="<<engine.products.folds<<" encoded_reuse="<<engine.products.reused
           <<" fp32_products="<<engine.products.calls<<" exact_actions="<<engine.exact_actions<<" h2d="<<traffic.h2d-previous.h2d
           <<" d2h="<<traffic.d2h-previous.d2h<<" reuse_df="<<reuse<<std::endl;
  return true;
}
} }
