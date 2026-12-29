// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/cc/wide.h>
#include <src/cc/cuda/wide_device.cuh>
#include <src/util/cuda/runtime.cuh>
#include <src/util/cuda/resources.h>
#include <cstring>
#include <climits>
#include <iostream>
#include <sstream>

namespace bagel { namespace cc { namespace wide {
namespace {
using gpu::check;

void copy(double* dst,size_t ld,const double* src,size_t stride,size_t rows,size_t cols) {
  if (ld==cols && stride==cols) std::memcpy(dst,src,rows*cols*sizeof(double));
  else for (size_t i=0;i<rows;++i)
    std::memcpy(dst+i*ld,src+i*stride,cols*sizeof(double));
}

// A lane owns one complete output tile through the K sweep. A host page
// from mmap is never registered with CUDA or referenced asynchronously.
struct Lane {
  cudaStream_t stream{};
  cudaEvent_t uploaded{};
  gpu::Blas blas;
  std::unique_ptr<Product> product;
  gpu::Buffer<> device;
  double *host=nullptr,*out=nullptr;
  size_t rows=0,cols=0,stride=0;
  const double* left=nullptr;

  ~Lane() {
    if (stream) cudaStreamSynchronize(stream);
    if (host) cudaFreeHost(host);
    if (uploaded) cudaEventDestroy(uploaded);
    if (stream) cudaStreamDestroy(stream);
  }
  void init(size_t area) {
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    check(cudaEventCreateWithFlags(&uploaded,cudaEventDisableTiming));
    check(cublasCreate(&blas.h));
    check(cublasSetStream(blas.h,stream));
    device.resize(3*area);
    check(cudaMallocHost(&host,3*area*sizeof(double)));
  }
  void drain() {
    if (!out) return;
    check(cudaStreamSynchronize(stream));
    copy(out,stride,host,cols,rows,cols);
    out=nullptr;
  }
};

struct Cuda final : Engine {
  Lane lanes[2];
  size_t side,room;
  size_t released=0;
  int moduli=0;
  bool eom_search=false;
  std::unique_ptr<DeviceResidual> resident;
  Cuda(size_t width,size_t words) : side(width),room(words-staging(width)) {
    for (auto& l:lanes) {
      l.init(side*side);
      l.product.reset(new Product{l.blas.h,stats,nullptr,0});
    }
  }
  bool device_residual() const override {
    return resident && resident->kind!=DeviceResidual::Kind::none && resident->group;
  }
  void select(int m) {
    moduli=m;
    const size_t bonus=device_residual() ? released : 0;
    const size_t bytes=(room+bonus-resident->arena.count)*sizeof(double);
    for (int i=0;i<2;++i) {
      const size_t share=device_residual() ? (i ? 0:bytes) : bytes/2;
      lanes[i].product->select(m,std::min<size_t>(share,2ul<<30));
    }
  }
  void begin_ccsd(const Data& d,int m) override {
    eom_search=false;
    auto& l=lanes[0];
    resident=std::make_unique<DeviceResidual>(*l.product,l.stream,l.host,3*side*side);
    // Leave space for input encoding and the per-shape FP64 comparison.
    const auto reserve=m ? std::min<size_t>(room/3,1ul<<28) : 0;
    resident->prepare(d,room,reserve);
    // A resident residual still stages host transfers but no longer uses
    // the transform's two device tile buffers. Under pressure return them
    // to the encoding budget until the next nonresident product.
    if (m && device_residual() && room-resident->arena.count<(1ul<<28)) {
      for (auto& lane:lanes) lane.device.clear();
      released=staging(side);
    }
    select(m);
  }
  gpu::ozaki::Stats summary() const {
    gpu::ozaki::Stats s{};
    for (auto& l:lanes) if (l.product->route) {
      const auto& p=l.product->route->stats;
      s.ozaki_calls+=p.ozaki_calls;
      s.fp64_calls+=p.fp64_calls;
      s.ozaki_probes+=p.ozaki_probes;
      s.ozaki_rejected+=p.ozaki_rejected;
      s.ozaki_abs_fallback+=p.ozaki_abs_fallback;
      s.ozaki_error=std::max(s.ozaki_error,p.ozaki_error);
    }
    return s;
  }
  void report() const {
    if (!moduli) return;
    auto s=summary();
    size_t bytes=0;
    for (auto& l:lanes) if (l.product->route) bytes+=l.product->route->bytes();
    std::ostringstream line;
    line<<"CC_WIDE_PRECISION moduli="<<moduli<<" probes="<<s.ozaki_probes
             <<" rejected="<<s.ozaki_rejected<<" int8_calls="<<s.ozaki_calls
             <<" native_calls="<<s.fp64_calls<<" max_error="<<std::scientific<<s.ozaki_error
             <<" scratch="<<bytes<<" released_bytes="<<released*sizeof(double)
             <<" row_splits="<<lanes[0].product->splits+lanes[1].product->splits;
    if (eom_search) line<<" stage=eom";
    std::cout<<line.str()<<std::endl;
  }
  bool refine(double norm,double tol,bool done) override {
    if (!moduli || (!done && (moduli!=14 || norm>32*tol))) return false;
    const auto s=summary();
    if (!s.ozaki_calls) return false;
    const int next=moduli==14 ? gpu::ozaki::Policy::correction:0;
    const bool keep=next && !done && !s.ozaki_rejected && !s.ozaki_abs_fallback &&
                    s.ozaki_error<1.e-13;
    report();
    select(next);
    std::cout<<(keep ? "CC_PROMOTE moduli=":"CC_RECHECK moduli=")<<next
             <<(keep ? " history=keep":" history=reset")<<std::endl;
    return !keep;
  }
  void end_ccsd() override {
    report();
    select(0);
    resident.reset();
  }
  void begin_eom(const Data& d,int m) override {
    // The full nonlinear residual has a different arena layout. Reserve
    // only the bare particle ladder and reuse its DF factors across trials.
    auto& l=lanes[0];
    resident=std::make_unique<DeviceResidual>(*l.product,l.stream,l.host,3*side*side);
    // The tiled Jacobian uses both lanes again. Do not count released
    // staging memory twice in the Ozaki workspace budget.
    if (released) {
      try {
        for (auto& lane:lanes) lane.device.resize(3*side*side);
        released=0;
      } catch (const std::runtime_error&) {
        if (cudaGetLastError()!=cudaErrorMemoryAllocation) throw;
        // gemm() can retry after memory pressure subsides. Reserve
        // both lanes in the plan even if only one was restored.
        std::cout<<"CC_FALLBACK stage=eom_staging reason=device_capacity"<<std::endl;
      }
    }
    const auto reserve=m ? std::min<size_t>(room/3,1ul<<28) : 0;
    resident->prepare(d,room,reserve,true);
    eom_search=true;
  }
  int search_precision(int m) override {
    const int previous=moduli && summary().ozaki_calls ? moduli : 0;
    report();
    select(m);
    return previous;
  }
  void evaluate(const Data&,const double* t,double* r) override {
    resident->evaluate(t,r);
  }
  bool ladder(const Data&,const double* tau,double* dst) override {
    if (!resident || resident->kind==DeviceResidual::Kind::none ||
        resident->kind==DeviceResidual::Kind::host_pack || device_residual()) return false;
    auto& b=*resident;
    b.transfer(b.tmp,tau,b.x*b.x,true);
    b.ladder(b.tmp,b.tmp);
    b.transfer(dst,b.tmp,b.x*b.x,false);
    return true;
  }
  bool packed_ladder(const double* tau,double* out) override {
    return resident && resident->packed_ladder(tau,out);
  }
  bool mixed(const Data& d,const double* t1,const double* tau,double* z,double* p,double* q) override {
    if (!resident || !resident->mixed_host(d,t1,tau,z,p,q)) return false;
    stats.mixed_panels+=d.o;
    return true;
  }
  void gemm(char ta,char tb,size_t m,size_t n,size_t k,double alpha,
            const double* a,const double* b,double beta,double* c,
            size_t lda,size_t ldb,size_t ldc) override {
    if (!lda) lda=ta=='N'? k:m;
    if (!ldb) ldb=tb=='N'? n:k;
    if (!ldc) ldc=n;
    // Retain sub-launch-sized work on the host. Never describe an
    // all-host stage as GPU solely because a queue was created.
    if (double(m)*n*k<131072 && std::max({lda,ldb,ldc,m,n,k})<=size_t(INT_MAX))
      return Engine::gemm(ta,tb,m,n,k,alpha,a,b,beta,c,lda,ldb,ldc);
    const bool at=ta=='T',bt=tb=='T';
    const size_t area=side*side;
    if (released) {
      try {
        for (auto& lane:lanes) lane.device.resize(3*area);
        released=0;
      } catch (const std::runtime_error&) {
        if (cudaGetLastError()!=cudaErrorMemoryAllocation) throw;
        return Engine::gemm(ta,tb,m,n,k,alpha,a,b,beta,c,lda,ldb,ldc);
      }
    }
    int queue=0;
    for (size_t i=0;i<m;i+=side) {
      const size_t im=std::min(side,m-i);
      // For a long row of output tiles trade some N width for retaining
      // all of K in each lane. The C, A, B partition is constant through
      // the row (even on the tail). Both buffers still use 3*area words.
      size_t nk=std::min(k,side), width=side;
      if (n>2*side && k>side && k<=2*area/im) {
        const size_t cols=(3*area-im*k)/(im+k);
        if (cols>=side/3) {
          nk=k;
          width=std::min(side,cols);
        }
      }
      const size_t a0=im*width,b0=a0+im*nk;
      for (auto& l:lanes) l.left=nullptr;
      for (size_t j=0;j<n;j+=width) {
        const size_t jn=std::min(width,n-j);
        auto& l=lanes[queue];
        queue^=1;
        l.drain();
        auto upload=[&](const double* from,size_t step,size_t off,size_t h,size_t w) {
          copy(l.host+off,w,from,step,h,w);
          check(cudaMemcpyAsync(l.device.p+off,l.host+off,h*w*sizeof(double),cudaMemcpyHostToDevice,l.stream));
          stats.h2d+=h*w*sizeof(double);
        };
        double* dst=c+i*ldc+j;
        if (beta) upload(dst,ldc,0,im,jn);
        for (size_t s=0;s<k;s+=nk) {
          const size_t sk=std::min(nk,k-s);
          // Refill pinned input buffers as soon as DMA is done, while
          // the GPU is still consuming the previous device tiles.
          if (s) check(cudaEventSynchronize(l.uploaded));
          const double* lhs=a+(at ? s*lda+i : i*lda+s);
          if (l.left==lhs && k==nk) ++stats.reuse;
          else upload(lhs,lda,a0,at ? sk:im,at ? im:sk);
          l.left=lhs;
          upload(b+(bt ? j*ldb+s : s*ldb+j),ldb,b0,bt ? jn:sk,bt ? sk:jn);
          check(cudaEventRecord(l.uploaded,l.stream));
          const double scale=s ? 1. : beta;
          l.product->gemm(ta,tb,im,jn,sk,alpha,l.device.p+a0,l.device.p+b0,scale,l.device.p);
        }
        check(cudaMemcpyAsync(l.host,l.device.p,im*jn*sizeof(double),cudaMemcpyDeviceToHost,l.stream));
        stats.d2h+=im*jn*sizeof(double);
        l.out=dst;
        l.rows=im; l.cols=jn; l.stride=ldc;
      }
    }
    for (auto& l:lanes) l.drain();
  }
};
} // namespace

std::unique_ptr<Engine> make_cuda(int device,double fraction,size_t cap,size_t side) {
  check(cudaSetDevice(device));
  gpu::MemoryBudget memory{};
  check(cudaMemGetInfo(&memory.free,&memory.total));
  const size_t limit=memory.available(fraction,cap)/sizeof(double);
  for (;side>=64;side/=2) {
    if (staging(side)>limit) continue;
    try {
      auto impl=std::make_unique<Cuda>(side,limit);
      std::cout << "CC_WIDE_CUDA side=" << side << " streams=2 pinned_bytes=" << staging(side)*8 << std::endl;
      return impl;
    } catch (const std::runtime_error&) {
      if (cudaGetLastError()!=cudaErrorMemoryAllocation) throw;
    }
  }
  return {};
}
} } }
