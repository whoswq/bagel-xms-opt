// SPDX-License-Identifier: GPL-3.0-or-later
// Exercise SM80+ direct kernels independent of timing and cache decisions.
// Compare the complete padded output with the staged computation.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <gemmul8.hpp>
#include <src/gpu/packed_encode.cuh>
#include <src/multi/casscf/cuda/ozaki/source.cuh>
#include <src/multi/casscf/cuda/ozaki/epilogue.cuh>
#include <src/multi/casscf/cuda/ozaki/mma.cuh>
#include <src/multi/casscf/cuda/ozaki/orbital.cuh>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace oz=bagel::gpu::oz2;
static void check(cudaError_t status) {
  if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
// Exhaust the complete signed dot-product interval, including both
// endpoints and all ties of modulus 256. Use integer division as oracle.
constexpr int max_dot=1<<24;
__global__ void check_short(oz::imul::Divisors div,int* mismatch) {
#if __CUDA_ARCH__ >= 800
  static_assert(oz::imul::short_pitch*128*128==max_dot);
  int v=int(blockIdx.x*blockDim.x+threadIdx.x)-max_dot;
  if (v>max_dot) return;
  auto d=oz::imul::rounded(div.table[blockIdx.y]);
  const int p=int(d.x);
  int expected=((v+p/2)%p+p)%p-p/2;
  if (oz::imul::centered_short(v,d)!=unsigned(expected)) atomicExch(mismatch,1);
#endif
}
template<class T> struct Array {
  T* p=nullptr;
  explicit Array(size_t count) { check(cudaMalloc(&p,count*sizeof(T))); }
  Array(const Array&)=delete;
  Array& operator=(const Array&)=delete;
  ~Array() { cudaFree(p); }
  void upload(const std::vector<T>& x) {
    check(cudaMemcpy(p,x.data(),x.size()*sizeof(T),cudaMemcpyHostToDevice));
  }
};

// Exercise both signs of the one-modulus correction, including the
// positive M/2 convention, and all binary64 rounding transitions.
template<int Mods> __global__ void crt_values(const int8_t* x,int n,double* values) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i<n) values[i]=oz::BalancedCRT<Mods>::reconstruct(x+i,n);
}
template<int Mods> static void check_crt() {
  using Impl=oz::BalancedCRT<Mods>;
  using Wide=typename Impl::Wide;
  using Moduli=typename Impl::Moduli;
  constexpr Wide modulus=Impl::modulus;
  const Wide h=modulus/2;
  std::vector<Wide> cases;
  auto add=[&](Wide x) {
    if (x>h) x-=modulus;
    if (x<=-h) x+=modulus;
    cases.push_back(x);
  };
  for (int i=-2048;i<=2048;++i) {
    add(i); add(h+i); add(-h+i);
  }
  for (int bit=0;bit<Impl::power;++bit) {
    const Wide p=Wide(1)<<bit;
    const Wide half=bit<53 ? 0 : (Wide(1)<<(bit-53));
    for (int j=-3;j<=3;++j) for (int e=-1;e<=1;++e)
      for (int sign:{-1,1}) add(sign*(p+j*half+e));
  }
  std::mt19937_64 gen(25511);
  for (int i=0;i<(1<<20);++i) {
    const Wide x=(Wide(gen()&((1ULL<<39)-1))<<64)|gen();
    add((x%modulus)-h);
  }
  const int n=int(cases.size());
  std::vector<int8_t> x(Mods*n);
  for (int j=0;j<Mods;++j) {
    const int m=Moduli::get(j);
    for (int i=0;i<n;++i) {
      const int r=int(cases[i]%m);
      x[i+j*n]=((r+m+m/2)%m)-m/2;
    }
  }
  Array<int8_t> in(x.size());
  in.upload(x);
  Array<double> out(n);
  crt_values<Mods><<<(n+255)/256,256>>>(in.p,n,out.p);
  check(cudaGetLastError());
  std::vector<double> values(n);
  check(cudaMemcpy(values.data(),out.p,n*sizeof(double),cudaMemcpyDeviceToHost));
  for (int i=0;i<n;++i) {
    const double ref=static_cast<double>(cases[i]);
    if (std::memcmp(&values[i],&ref,sizeof(ref))) {
      std::fprintf(stderr,"CRT index=%d expected=%a got=%a\n",i,ref,values[i]);
      throw std::runtime_error("linear CRT mismatch");
    }
  }
  std::printf("IMMA CRT integer checks=%d failed=0 abs_fallback=0 mods=%d\n",n,Mods);
}

template<class F> static float median_ms(F run) {
  cudaEvent_t start,end;
  check(cudaEventCreate(&start));
  check(cudaEventCreate(&end));
  std::vector<float> ms(7);
  for (int i=0;i<7;++i) run();
  for (auto& dt:ms) {
    check(cudaEventRecord(start));
    for (int i=0;i<11;++i) run();
    check(cudaEventRecord(end));
    check(cudaEventSynchronize(end));
    check(cudaEventElapsedTime(&dt,start,end));
  }
  check(cudaEventDestroy(start));
  check(cudaEventDestroy(end));
  std::sort(ms.begin(),ms.end());
  return ms[3]/11;
}
static void product(cublasHandle_t h,const oz::epilogue::Layout& l,int cols,int pitch,
                    const void* a,const void* b,void* c) {
  const int one=1,zero=0;
  auto status=cublasGemmStridedBatchedEx(h,CUBLAS_OP_T,CUBLAS_OP_N,int(l.ld),cols,pitch,&one,
      a,CUDA_R_8I,pitch,l.a,b,CUDA_R_8I,pitch,l.b,&zero,c,CUDA_R_32I,int(l.ld),l.c,13,
      CUBLAS_COMPUTE_32I,CUBLAS_GEMM_DEFAULT);
  if (status!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error("INT8 timing unsupported");
}

// Vary M and N independently, including wider hypothetical blocks of
// trial vectors. No chemistry or additional trial is evaluated here.
static void shape(cublasHandle_t h,int n,int aux,int cols) {
  const int pitch=(n+31)/32*32;
  const oz::epilogue::Layout l(n,aux,cols,pitch);
  Array<int8_t> a(13*l.a),b(13*l.b);
  Array<int> c(13*l.c);
  check(cudaMemset(a.p,1,13*l.a));
  check(cudaMemset(b.p,1,13*l.b));
  float ms=median_ms([&]{product(h,l,cols,pitch,a.p,b.p,c.p);});
  for (int i=0;i<13;++i) {
    int x;
    check(cudaMemcpy(&x,c.p+(i+1)*l.c-1,sizeof(x),cudaMemcpyDeviceToHost));
    if (x!=pitch) throw std::runtime_error("INT8 plane check failed");
  }
  std::printf("IMMA_SHAPE n=%d aux=%d cols=%d ld=%zu pitch=%d logical_bytes=%zu "
              "gemm_ms=%.6f gemm_useful_TOPS=%.3f\n",n,aux,cols,l.ld,pitch,
              13*(l.a+l.b+4*l.c),ms,26.*n*aux*cols*n*1.e-9/ms);
}

template<int N,bool Async,int Prefetch=0,bool Profile=false,bool Shared=false,int Strip=0>
static size_t compare(cublasHandle_t h,int n,int b,int cols,int full_q=0) {
  const int pitch=(n+31)/32*32, q=b+5, stride=n*(n+1)/2;
  oz::epilogue::Layout layout(n,b,cols,pitch);
  size_t count=size_t(n)*cols*q;
  std::mt19937 rng(924+n+b+cols);
  std::vector<double> tri(stride*b),trial(n*cols),x(count),y(count);
  std::vector<int> map(n*n);
  for (int i=0;i<n;++i) for (int j=0;j<n;++j) {
    int m=std::max(i,j);
    map[i*n+j]=m*(m+1)/2+std::min(i,j);
  }
  for (auto& v:tri) v=std::ldexp(std::uniform_real_distribution<double>(-1.,1.)(rng),-int(rng()%64));
  std::fill_n(tri.begin(),std::min(stride,33),0.);
  for (auto& v:trial) v=std::uniform_real_distribution<double>(-1.,1.)(rng);
  Array<double> in(tri.size()),t(trial.size()),ref(count),got(count);
  Array<int> index(map.size());
  Array<int16_t> shifts(n*b);
  Array<unsigned char> code(13*layout.a+layout.ld*2),stage(layout.bytes()),
      scratch(Strip ? layout.c_offset+size_t(13)*pitch*N : oz::load_mma::scratch(n,b,cols,pitch,N)+(Profile ? 0 : 13*layout.c));
  index.upload(map); t.upload(trial);
  for (int pass=0;pass<2;++pass) {
    // Vary A but keep the trial encoding across two auxiliary panels.
    if (pass) for (auto& v:tri) v=-v;
    in.upload(tri);
    check(cudaMemset(ref.p,0,count*sizeof(double)));
    check(cudaMemset(got.p,0,count*sizeof(double)));
    oz::encode(in.p,stride,index.p,n,n*b,pitch,13,code.p,shifts.p,false);
    if (!oz::fused_half(h,n,q,b,cols,pitch,code.p,stage.p,layout.bytes(),t.p,ref.p+2,8,pass))
      throw std::runtime_error("reference product unsupported");
    if (Strip && pass && b>=3) {
      const int width=b/3;
      for (int j=0;j<b;j+=width)
        oz::load_mma::launch<N,Async,Prefetch,Shared,Strip>(n,q,std::min(width,b-j),cols,pitch,
            in.p+size_t(j)*stride,shifts.p+j*n,stride,scratch.p,t.p,got.p+2+j,true);
    } else if (!Profile && pass && b>=3) {
      // Reuse the packed trial, wrap the slots, then drain a short tail.
      oz::load_mma::Pipeline pipe(13*layout.c);
      if (!pipe.open()) throw std::runtime_error("pipeline unavailable");
      const int width=b/3;
      for (int j=0;j<b;j+=width)
        oz::load_mma::launch<N,Async,Prefetch,Shared>(n,q,std::min(width,b-j),cols,pitch,
            in.p+size_t(j)*stride,shifts.p+j*n,stride,scratch.p,t.p,got.p+2+j,true,&pipe);
      pipe.finish();
    } else {
      oz::load_mma::launch<N,Async,Prefetch,Shared,Strip>(n,q,b,cols,pitch,in.p,shifts.p,stride,scratch.p,t.p,got.p+2,pass);
    }
    check(cudaGetLastError());
    // Verify the full pipeline on both sides of the timed region.
    if constexpr (Profile) if (!pass) {
      const auto op=oz::load_mma::multiply<32,N,Async,Prefetch,Shared>;
      cudaFuncAttributes attr{};
      check(cudaFuncGetAttributes(&attr,op));
      const auto packed=scratch.p+layout.c_offset;
      auto run=[&] {
        op<<<(n*b+31)/32,416,Shared ? oz::load_mma::rhs_bytes(N) : 0>>>(in.p,shifts.p,reinterpret_cast<uint2*>(packed),
            reinterpret_cast<unsigned*>(packed+size_t(13)*pitch*N),
            n,n*b,cols,pitch,stride,layout.ld,oz::imul::Divisors{});
      };
      const float direct_ms=median_ms(run);
      std::printf("IMMA_PREFETCH n=%d aux=%d cols=%d async=%d fragments=%d shared=%d regs=%d local_bytes=%zu median_ms=%.6f\n",
          n,b,cols,int(Async),Prefetch,int(Shared),attr.numRegs,attr.localSizeBytes,direct_ms);
      if (full_q) {
        // Compare the same logical contraction, excluding packing B and CRT.
        // The library gets pre-encoded A and B and writes INT32. The
        // direct kernel reads triangular FP64 and writes signed residues.
        auto encode_a=[&] {
          oz::fast_encode13(in.p,stride,index.p,n,n*b,pitch,code.p,shifts.p,true);
        };
        auto gemm=[&] {
          product(h,layout,cols,pitch,code.p,stage.p,stage.p+layout.c_offset);
        };
        const float encode_ms=median_ms(encode_a), gemm_ms=median_ms(gemm);
        const float staged_ms=median_ms([&]{encode_a(); gemm();});
        const double useful=26.*n*b*cols*n*1.e-9;
        std::printf("IMMA_COMPARISON encode_ms=%.6f gemm_ms=%.6f staged_ms=%.6f direct_ms=%.6f "
                    "gemm_useful_TOPS=%.3f direct_useful_TOPS=%.3f\n",
                    encode_ms,gemm_ms,staged_ms,direct_ms,useful/gemm_ms,useful/direct_ms);
        // Match the output leading dimension of the actual response.
        // Leave reference and guard arrays at the smaller panel size.
        Array<double> out(size_t(n)*cols*full_q);
        auto time_tile=[&]<int T>() {
          auto restore=[&] {
            oz::imul::restore<T><<<dim3((n+31)/32,(b+T-1)/T,cols),dim3(32,8)>>>(
                reinterpret_cast<int8_t*>(packed+size_t(13)*pitch*N),shifts.p,
                reinterpret_cast<int16_t*>(scratch.p+13*layout.b),out.p,n,full_q,b,layout.ld);
          };
          const float ms=median_ms(restore);
          check(cudaMemcpy2D(got.p+2,q*sizeof(double),out.p,size_t(full_q)*sizeof(double),
                             b*sizeof(double),size_t(n)*cols,cudaMemcpyDeviceToDevice));
          check(cudaMemcpy(x.data(),ref.p,count*sizeof(double),cudaMemcpyDeviceToHost));
          check(cudaMemcpy(y.data(),got.p,count*sizeof(double),cudaMemcpyDeviceToHost));
          if (x!=y) throw std::runtime_error("CRT mismatch");
          std::printf("IMMA_RESTORE tile=%d q=%d median_ms=%.6f\n",T,full_q,ms);
        };
        time_tile.template operator()<8>();
        time_tile.template operator()<16>();
        time_tile.template operator()<32>();
        if constexpr (Shared) {
          auto time_strip=[&]<int S>() {
            if (!oz::load_mma::supported<N,true,N/8,true,S>()) return;
            auto trial_run=[&]<int Width>() {
              oz::load_mma::launch<N,true,N/8,true,Width>(n,full_q,b,cols,pitch,in.p,shifts.p,
                  stride,scratch.p,t.p,out.p,true);
            };
            auto original=[&] { trial_run.template operator()<0>(); };
            auto fused=[&] { trial_run.template operator()<S>(); };
            const float old=median_ms(original);
            check(cudaMemset(out.p,0,size_t(n)*cols*full_q*sizeof(double)));
            const float ms=median_ms(fused);
            check(cudaMemcpy2D(got.p+2,q*sizeof(double),out.p,size_t(full_q)*sizeof(double),
                               b*sizeof(double),size_t(n)*cols,cudaMemcpyDeviceToDevice));
            check(cudaMemcpy(y.data(),got.p,count*sizeof(double),cudaMemcpyDeviceToHost));
            if (std::memcmp(x.data(),y.data(),count*sizeof(double))) throw std::runtime_error("on-chip CRT mismatch");
            std::printf("IMMA_CRT strip=%d q=%d separate_ms=%.6f fused_ms=%.6f\n",S,full_q,old,ms);
          };
          time_strip.template operator()<2>();
          time_strip.template operator()<4>();
        }
      }
    }
    check(cudaMemcpy(x.data(),ref.p,count*sizeof(double),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(y.data(),got.p,count*sizeof(double),cudaMemcpyDeviceToHost));
    for (size_t i=0;i<count;++i) if (std::memcmp(&x[i],&y[i],sizeof(double)) || !std::isfinite(y[i])) {
      std::fprintf(stderr,"n=%d b=%d cols=%d pass=%d i=%zu %.17g %.17g\n",n,b,cols,pass,i,x[i],y[i]);
      throw std::runtime_error("IMMA mismatch");
    }
  }
  return 2*count;
}

template<bool Async,int Prefetch,bool Shared=false>
static size_t exercise(cublasHandle_t h,int n) {
  return compare<32,Async,Shared ? 4 : Prefetch,false,Shared>(h,n,1,7)
       + compare<32,Async,Shared ? 4 : Prefetch,false,Shared>(h,n,3,32)
       + compare<64,Async,Shared ? 8 : Prefetch,false,Shared>(h,n,7,33)
       + compare<64,Async,Shared ? 8 : Prefetch,false,Shared>(h,n,9,64)
       + compare<96,Async,Shared ? 12 : Prefetch,false,Shared>(h,n,8,65)
       + compare<96,Async,Shared ? 12 : Prefetch,false,Shared>(h,n,17,92)
       + compare<96,Async,Shared ? 12 : Prefetch,false,Shared>(h,n,19,96);
}
#ifdef BAGEL_CAS_ORBITAL_IMMA
// Exercise each direct tile even if the device would prefer another
// implementation. Compare with GEMMul8 using its own packed-A encoder.
template<int Count> static size_t orbital(cublasHandle_t h,int n,int cols) {
  constexpr int b=9,q=b+5;
  const int stride=n*(n+1)/2,rows=n*b;
  std::mt19937 rng(813+n+cols);
  std::vector<double> tri(stride*b),trial(n*cols),x(rows*cols),y(n*cols*q);
  std::vector<int> map(n*n);
  for (int i=0;i<n;++i) for (int j=0;j<n;++j) {
    const int m=std::max(i,j);
    map[i*n+j]=m*(m+1)/2+std::min(i,j);
  }
  for (auto& v:tri) v=std::ldexp(std::uniform_real_distribution<double>(-1.,1.)(rng),-int(rng()%64));
  std::fill_n(tri.begin(),stride,0.);
  for (auto& v:trial) v=std::uniform_real_distribution<double>(-1.,1.)(rng);
  Array<double> in(tri.size()),rhs(trial.size()),ref(x.size()),out(y.size());
  Array<int> index(map.size());
  Array<int16_t> shifts(rows);
  index.upload(map);
  rhs.upload(trial);
  const double one=1.,zero=0.;
  auto library=[&](void* work,void* code) {
    return gemmul8::gemm<double>(h,CUBLAS_OP_T,CUBLAS_OP_N,rows,cols,n,&one,
        in.p,n,rhs.p,n,&zero,ref.p,rows,Count,true,work,code,nullptr,true,false,code!=nullptr,false);
  };
  const auto sizes=library(nullptr,nullptr);
  const auto bytes=size_t(sizes.at(0))+256;
  const int pitch=oz::encoding_stride(n,rows,Count,size_t(sizes.at(1)),true);
  if (!pitch) throw std::runtime_error("incompatible GEMMul8 panel");
  const auto select=oz::orbital::select<Count>;
  if (select(n,b,cols,0) || select(255,b,cols,bytes) || select(n,b,97,bytes))
    throw std::runtime_error("orbital guard failed");
  auto run=select(n,b,cols,bytes);
  if (!run) return 0;
  Array<unsigned char> stage(bytes),scratch(bytes);
  for (int pass=0;pass<2;++pass) {
    if (pass) for (auto& v:tri) v=-v;
    in.upload(tri);
    oz::encode(in.p,stride,index.p,n,rows,pitch,Count,stage.p,shifts.p,false);
    library(stage.p+((size_t(sizes.at(1))+255)&~size_t(255)),stage.p);
    check(cudaMemset(out.p,0,y.size()*sizeof(double)));
    // On the second pass keep the encoded RHS across a short final panel.
    const int step=pass ? 7 : b;
    for (int j=0;j<b;j+=step)
      run(n,q,std::min(step,b-j),cols,in.p+j*stride,shifts.p+j*n,stride,scratch.p,
          rhs.p,out.p+2+j,pass!=0);
    check(cudaGetLastError());
    check(cudaMemcpy(x.data(),ref.p,x.size()*sizeof(double),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(y.data(),out.p,y.size()*sizeof(double),cudaMemcpyDeviceToHost));
    for (int mu=0;mu<n;++mu) for (int i=0;i<cols;++i) for (int p=0;p<q;++p) {
      const double expected=p<2 || p>=b+2 ? 0. : x[mu+n*(p-2+b*i)];
      if (!std::isfinite(expected) || y[p+q*(i+cols*mu)]!=expected)
        throw std::runtime_error("orbital half transform mismatch");
    }
  }
  return 2*y.size();
}
#endif

int main(int argc,char** argv) try {
  const bool profile=argc>=2 && std::string(argv[1])=="--profile";
  const bool split=argc==6 && std::string(argv[1])=="--split";
  const bool shapes=argc==5 && std::string(argv[1])=="--shape";
  if (argc!=1 && !split && !shapes && (!profile || (argc!=2 && argc!=5)))
    throw std::runtime_error("usage: check_mma [--profile [n aux cols] | --split n aux cols q | --shape n aux cols]");
  cublasHandle_t h{};
  if (cublasCreate(&h)!=CUBLAS_STATUS_SUCCESS) return 2;
  if (shapes) {
    const int n=std::stoi(argv[2]),aux=std::stoi(argv[3]),cols=std::stoi(argv[4]);
    if (n<32 || n>4096 || aux<1 || aux>1048576/n || cols<1 || cols>4096)
      throw std::runtime_error("expect n=32..4096, aux=1..1048576/n and cols=1..4096");
    shape(h,n,aux,cols);
    cublasDestroy(h);
    return 0;
  }
  if (!oz::load_mma::supported<32>() || !oz::load_mma::supported<64>() ||
      !oz::load_mma::supported<96>()) return 77;
  if (oz::load_mma::columns(97)!=0) return 1;
  if (profile || split) {
    const int n=argc>=5 ? std::stoi(argv[2]) : 778;
    const int aux=argc>=5 ? std::stoi(argv[3]) : 84;
    const int cols=argc>=5 ? std::stoi(argv[4]) : 92;
    if (n<32 || n>4096 || aux<1 || aux>524288/n || cols<1 || cols>96)
      throw std::runtime_error("expect n=32..4096, aux=1..524288/n and cols=1..96");
    if (split) {
      const int q=std::stoi(argv[5]);
      if (q<aux) throw std::runtime_error("expect q>=aux");
      auto run=[&]<int N>() {
        if (!oz::load_mma::supported<N,true,N/8,true>()) return false;
        compare<N,true,N/8,true,true>(h,n,aux,cols,q);
        return true;
      };
      if (!(cols<=32 ? run.template operator()<32>() :
            cols<=64 ? run.template operator()<64>() : run.template operator()<96>())) return 77;
      cublasDestroy(h);
      std::puts("failed=0 abs_fallback=0");
      return 0;
    }
    // Keep a fixed 96-column tile to isolate the prefetch depth.
    compare<96,false,0,true>(h,n,aux,cols);
    compare<96,true,0,true>(h,n,aux,cols);
    compare<96,true,1,true>(h,n,aux,cols);
    compare<96,true,2,true>(h,n,aux,cols);
    compare<96,true,3,true>(h,n,aux,cols);
    compare<96,true,4,true>(h,n,aux,cols);
    compare<96,true,8,true>(h,n,aux,cols);
    compare<96,true,12,true>(h,n,aux,cols);
    if (oz::load_mma::supported<96,true,12,true>())
      compare<96,true,12,true,true>(h,n,aux,cols);
    cublasDestroy(h);
    std::puts("failed=0 abs_fallback=0");
    return 0;
  }
  const bool shared=oz::load_mma::supported<32,true,4,true>() &&
                    oz::load_mma::supported<64,true,8,true>() &&
                    oz::load_mma::supported<96,true,12,true>();
#ifdef BAGEL_CAS_ORBITAL_IMMA
  for (int count:{14,18}) {
    size_t values=0;
    int skipped=0;
    for (int cols:{1,32,33,64,65,96}) {
      const int n=cols%2 ? 257 : 1025;
      const auto size=count==14 ? orbital<14>(h,n,cols) : orbital<18>(h,n,cols);
      if (!size) ++skipped;
      values+=size;
    }
    std::printf("IMMA orbital mods=%d outputs_with_guards=%zu skipped=%d\n",count,values,skipped);
  }
#endif
  check_crt<12>();
  check_crt<13>();
  Array<int> flag(1);
  check(cudaMemset(flag.p,0,sizeof(int)));
  check_short<<<dim3(2*max_dot/256+1,13),256>>>(oz::imul::Divisors{},flag.p);
  check(cudaGetLastError());
  int mismatch=0;
  check(cudaMemcpy(&mismatch,flag.p,sizeof(int),cudaMemcpyDeviceToHost));
  if (mismatch) throw std::runtime_error("short INT8 dot mismatch");
  std::printf("IMMA centered checks=%d failed=0\n",13*(2*max_dot+1));
  size_t checked=0;
  int panels=0;
  auto strips=[&]<int N,int S>() {
    if (!oz::load_mma::supported<N,true,N/8,true,S>()) return;
    for (int n:{37,128,193,279,778,1024,1025}) {
      for (int b:{1,3,8,17}) {
        const int cols=N-(b==1 ? 0 : b==3 ? 31 : 4);
        checked+=compare<N,true,N/8,false,true,S>(h,n,b,cols);
        panels+=2;
      }
    }
  };
  strips.template operator()<32,2>();
  strips.template operator()<32,4>();
  strips.template operator()<64,2>();
  strips.template operator()<64,4>();
  strips.template operator()<96,2>();
  strips.template operator()<96,4>();
  for (int n:{37,128,193,279,778}) {
    checked+=exercise<false,0>(h,n);
    checked+=exercise<true,0>(h,n);
    checked+=exercise<true,3>(h,n);
    if (shared) checked+=exercise<true,0,true>(h,n);
  }
  for (int n:{1024,1025}) checked+=compare<96,true,3>(h,n,3,92);
  // Narrow products with enough work to fill several waves. The full
  // residue cache fits and the final auxiliary strip has a short tail.
  checked+=compare<32,true,3>(h,191,253,16);
  panels+=2;
  if (shared) {
    checked+=compare<32,true,4,false,true>(h,191,253,16);
    panels+=2;
  }
  cublasDestroy(h);
  std::printf("IMMA panels=%d outputs_with_guards=%zu failed=0 abs_fallback=0\n",panels+(shared ? 284 : 214),checked);
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr,"failed=1 %s\n",e.what());
  return 1;
}
