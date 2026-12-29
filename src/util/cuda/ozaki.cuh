// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/util/cuda/ozaki.h>
#include <src/util/cuda/runtime.cuh>
#include <cmath>
#ifdef BAGEL_GEMMUL8
#include <gemmul8.hpp>
#endif

namespace bagel { namespace gpu { namespace ozaki {

#ifdef BAGEL_GEMMUL8
namespace detail {
constexpr unsigned blocks=128, threads=256;
constexpr size_t validation_bytes=3*blocks*sizeof(double);

// Scaling squares row norms. Keep unusual exponent ranges on DGEMM and
// never let a NaN pass through integer quantization undetected.
static __global__ void screen(size_t n,const double* data,int* bad) {
  bool invalid=false;
  for (size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x) {
    const double v=fabs(data[i]);
    invalid|=!(v<=0x1p400) || (v!=0. && v<0x1p-400);
  }
  if (__syncthreads_or(invalid) && !threadIdx.x) atomicExch(bad,1);
}

// Compare all entries of the first product for each distinct shape.
// A fixed reduction order keeps diagnostics reproducible.
static __global__ void compare(size_t n,const double* ref,const double* test,double* out) {
  double x=0.,y=0.,d=0.;
  const unsigned t=threadIdx.x;
  for (size_t i=blockIdx.x*blockDim.x+t;i<n;i+=blockDim.x*gridDim.x) {
    const double a=ref[i],b=test[i];
    x+=a*a; y+=b*b; d+=(a-b)*(a-b);
  }
  __shared__ double sum[3][threads];
  sum[0][t]=x; sum[1][t]=y; sum[2][t]=d;
  __syncthreads();
  for (unsigned r=threads/2;r;r/=2) {
    if (t<r) {
#pragma unroll
      for (int j=0;j<3;++j) sum[j][t]+=sum[j][t+r];
    }
    __syncthreads();
  }
  if (!t)
    for (int j=0;j<3;++j) out[3*blockIdx.x+j]=sum[j][0];
}

// The host must see the flag and the complete reduction before choosing a
// route. The producer can be running on a nonblocking or per-thread stream.
inline void read_back(cudaStream_t stream,void* dst,const void* src,size_t bytes) {
  check(cudaMemcpyAsync(dst,src,bytes,cudaMemcpyDeviceToHost,stream));
  check(cudaStreamSynchronize(stream));
  device_traffic().d2h+=bytes;
}

inline bool safe(cudaStream_t stream,void* work,const double* a,size_t na,
                 const double* b=nullptr,size_t nb=0) {
  auto flag=static_cast<int*>(work);
  check(cudaMemsetAsync(flag,0,sizeof(int),stream));
  if (na) screen<<<blocks,threads,0,stream>>>(na,a,flag);
  if (nb) screen<<<blocks,threads,0,stream>>>(nb,b,flag);
  check(cudaGetLastError());
  int bad;
  read_back(stream,&bad,flag,sizeof(bad));
  return !bad;
}

struct Comparison {
  double error, scale;
  bool finite;
};

inline Comparison validate(cudaStream_t stream,void* work,size_t count,
                           const double* ref,const double* test) {
  compare<<<blocks,threads,0,stream>>>(count,ref,test,static_cast<double*>(work));
  check(cudaGetLastError());
  double sums[3*blocks];
  read_back(stream,sums,work,sizeof(sums));
  double x=0.,y=0.,d=0.;
  for (unsigned i=0;i<blocks;++i) {
    x+=sums[3*i]; y+=sums[3*i+1]; d+=sums[3*i+2];
  }
  return {std::sqrt(d),std::sqrt(std::max(x,y)),std::isfinite(x+y+d)};
}

struct Event {
  cudaEvent_t e{};
  Event() { check(cudaEventCreate(&e)); }
  Event(const Event&)=delete;
  Event& operator=(const Event&)=delete;
  ~Event() { cudaEventDestroy(e); }
  void record(cudaStream_t stream) { check(cudaEventRecord(e,stream)); }
  float since(const Event& start) const {
    float ms;
    check(cudaEventElapsedTime(&ms,start.e,e));
    return ms;
  }
};
} // namespace detail
#endif

// One route per CUDA invocation. Inputs and outputs are dense, column major,
// with alpha=1, beta=0 or 1. Keep one handle stream and
// host scalars throughout. Budget excludes the caller's permanent buffers.
class Route {
  int mode_, moduli_;
  size_t budget_;
  double min_work_;
  Buffer<unsigned char> work_;
#ifdef BAGEL_GEMMUL8
  struct Shape {
    int m,n,k;
    cublasOperation_t op;
    bool transpose_b,enabled;
  };
  vector<Shape> shapes_;
  const double* saved_=nullptr;
  size_t saved_shape_=0;
  bool supported_=false;

  bool valid(cudaStream_t stream,size_t count,const double* ref,const double* test) {
    const auto diff=detail::validate(stream,work_.p,count,ref,test);
    if (!diff.finite) return false;
    const double err=diff.error/std::max(1.,diff.scale);
    stats.ozaki_error=std::max(stats.ozaki_error,err);
    if (err>1.e-12) return false;
    stats.ozaki_abs_fallback+=diff.error>1.e-12*diff.scale;
    return true;
  }
#endif

public:
  static constexpr double default_min_work=5.e8;
  Stats stats;
  Route(int mode,size_t scratch_bytes,int moduli=18,double min_work=default_min_work)
    : mode_(mode),moduli_(moduli),budget_(scratch_bytes),min_work_(min_work) {
    if (moduli<12 || moduli>20) throw runtime_error("invalid Ozaki modulus count");
    if (mode<0 || mode>2) throw runtime_error("invalid Ozaki mode");
#ifdef BAGEL_GEMMUL8
    if (mode && scratch_bytes) {
      int device,major,minor;
      check(cudaGetDevice(&device));
      check(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device));
      check(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,device));
      supported_=(10*major+minor>=75);
    }
#endif
  }
  size_t bytes() const { return work_.count; }

  // same_left is an explicit lifetime guarantee. Pointer identity alone is
  // insufficient because streamed tiles overwrite the same storage.
  void gemm(cublasHandle_t h,cublasOperation_t op,int m,int n,int k,
            const double* a,const double* b,double* c,bool add=false,bool same_left=false) {
    const double one=1.,beta=add ? 1. : 0.;
    const int lda=op==CUBLAS_OP_N ? m : k;
    gemm_with_native(h,op,m,n,k,a,b,c,add,same_left,budget_,[&] {
      check(cublasDgemm(h,op,CUBLAS_OP_N,m,n,k,&one,a,lda,b,k,&beta,c,m));
    });
  }

  // A structured operand may admit a cheaper native implementation than
  // a dense DGEMM. Use that implementation for *both* the trial and fallback.
  // The caller may tighten the workspace bound as other panels grow.
  template<bool TransposeB=false,int MinSide=128,class Native>
  void gemm_with_native(cublasHandle_t h,cublasOperation_t op,int m,int n,int k,
                        const double* a,const double* b,double* c,bool add,bool same_left,
                        size_t available,Native run_native) {
    auto native=[&] {
      run_native();
      ++stats.fp64_calls;
    };
#ifdef BAGEL_GEMMUL8
    const size_t budget=std::min(available,budget_);
    const double one=1.,beta=add ? 1. : 0.;
    const int lda=op==CUBLAS_OP_N ? m : k;
    const bool reuse=same_left && saved_==a;
    saved_=nullptr;
    const size_t count=size_t(m)*n;
    // Avoid the probe cost on skinny contractions and small edge panels.
    // An INT8 dot of length <= 65536 fits in INT32 even at magnitude 128.
    if (!supported_ || k>65536 || std::max(m,n)>65535 ||
        (mode_==1 && (std::min(m,n)<MinSide || k<512 || double(count)*k<min_work_)))
      return native();

    size_t s=0;
    for (;s<shapes_.size();++s) {
      const auto& t=shapes_[s];
      if (t.m==m && t.n==n && t.k==k && t.op==op && t.transpose_b==TransposeB) break;
    }
    const bool trial=s==shapes_.size();
    if (trial) shapes_.push_back({m,n,k,op,TransposeB,false});
    else if (!shapes_[s].enabled) return native();

    // The alignment of the GEMMul8 region is invariant across all calls.
    // The trial output lives after it and can be recycled for other shapes.
    auto candidate=[&](void* work,double* out,bool loaded) {
      return gemmul8::gemm<double>(h,op,TransposeB ? CUBLAS_OP_T : CUBLAS_OP_N,m,n,k,&one,a,lda,b,TransposeB ? n : k,&beta,
                                   out,m,moduli_,true,work,nullptr,nullptr,true,false,loaded,false);
    };
    const double query=candidate(nullptr,c,false).at(0);
    const size_t tail=detail::validation_bytes+(trial ? count*sizeof(double) : 0);
    if (!(query>0. && query<1.e12) || tail>budget || query>budget-tail) return native();
    const size_t aligned=(size_t(query)+255)&~size_t(255);
    if (aligned>budget-tail) return native();
    const size_t need=tail+aligned;
    const bool loaded=reuse && s==saved_shape_ && need<=work_.count;
    cudaStream_t stream;
    check(cublasGetStream(h,&stream));
    try {
      work_.resize(need);
    } catch (const std::runtime_error&) {
      // The memory query is a snapshot. The product has not started,
      // so the original beta*C is still intact for a native retry.
      if (cudaGetLastError()!=cudaErrorMemoryAllocation) throw;
      shapes_[s].enabled=false;
      return native();
    }
    auto ws=work_.p+detail::validation_bytes;
    if (!trial) {
      if (!detail::safe(stream,work_.p,a,loaded ? 0 : size_t(m)*k,b,size_t(n)*k)) return native();
      candidate(ws,c,loaded);
      check(cudaGetLastError());
      stats.ozaki_reuse+=loaded;
    } else {
      auto tmp=reinterpret_cast<double*>(work_.p+work_.count-count*sizeof(double));
      if (add) check(cudaMemcpyAsync(tmp,c,count*sizeof(double),cudaMemcpyDeviceToDevice,stream));
      detail::Event start,middle,stop;
      start.record(stream);
      if (!detail::safe(stream,work_.p,a,size_t(m)*k,b,size_t(n)*k)) return native();
      candidate(ws,tmp,false);
      check(cudaGetLastError());
      middle.record(stream);
      native();
      stop.record(stream);
      const bool pass=valid(stream,count,c,tmp); // synchronous, includes the stop event
      const float ozaki=middle.since(start),fp64=stop.since(middle);
      if (!stats.ozaki_probes && ozaki>0) stats.ozaki_ratio=fp64/ozaki;
      ++stats.ozaki_probes;
      if (!pass) ++stats.ozaki_rejected;
      if (!pass || (mode_==1 && !(ozaki>0 && ozaki<fp64))) return;
      // Commit only a validated product. Keep the FP64 result on rejection.
      check(cudaMemcpyAsync(c,tmp,count*sizeof(double),cudaMemcpyDeviceToDevice,stream));
      --stats.fp64_calls;
      shapes_[s].enabled=true;
    }
    ++stats.ozaki_calls;
    saved_=a;
    saved_shape_=s;
#else
    (void)same_left;
    native();
#endif
  }
};

} } } // namespace bagel::gpu::ozaki
