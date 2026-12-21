// SPDX-License-Identifier: GPL-3.0-or-later
// Optional nvcc flags for a native build. Do not bake current free memory
// into a binary. Only the hardware capacity is a prior for the planner.
#include <src/util/cuda/runtime.cuh>
#include <cmath>
#include <iostream>

using namespace bagel::gpu;

__global__ void marker() {}

template<class F>
double elapsed(F op,int repeats) {
  cudaEvent_t start{},stop{};
  check(cudaEventCreate(&start));
  check(cudaEventCreate(&stop));
  op();
  std::vector<float> samples;
  for (int i=0;i<7;++i) {
    check(cudaEventRecord(start));
    for (int j=0;j<repeats;++j) op();
    check(cudaEventRecord(stop));
    check(cudaEventSynchronize(stop));
    float ms;
    check(cudaEventElapsedTime(&ms,start,stop));
    samples.push_back(ms/repeats);
  }
  check(cudaEventDestroy(start));
  check(cudaEventDestroy(stop));
  std::sort(samples.begin(),samples.end());
  return samples[samples.size()/2];
}

int main() {
  cudaDeviceProp d{};
  check(cudaGetDeviceProperties(&d,0));
  Blas blas;
  check(cublasCreate(&blas.h));
  const int n=1024;
  Buffer<> a(n*n),b(n*n);
  check(cudaMemset(a.p,0,n*n*sizeof(double)));
  double one=1.,zero=0.;
  double launch=elapsed([]{ marker<<<1,32>>>(); },1024);
  double gemm=elapsed([&]{
    check(cublasDgemm(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,n,n,n,&one,a.p,n,a.p,n,&zero,b.p,n));
  },4);
  if (!(gemm>launch && launch>0.)) return 1;
  // A warp in the fused kernel owns 256 FP64 elements plus a partial
  // reduction. Leave space for at least two resident CTAs per SM.
  int threads=256;
  while (threads>64 && (threads/32)*288*8>std::min(d.sharedMemPerBlock,d.sharedMemPerMultiprocessor/2))
    threads/=2;
  std::cerr << "launch_us=" << 1000*launch << " fp64_ms=" << gemm
            << " sm=" << d.multiProcessorCount << " L2=" << d.l2CacheSize
            << " total=" << d.totalGlobalMem << '\n';
  std::cout << "-DBAGEL_NEVPT2_THREADS=" << threads
            << " -DBAGEL_NEVPT2_GPU_LAUNCH_MACS=" << std::llround(launch/(gemm-launch)*n*n*n)
            << " -DBAGEL_NEVPT2_GPU_L2=" << d.l2CacheSize
            << " -DBAGEL_NEVPT2_GPU_SM=" << d.multiProcessorCount
            << " -DBAGEL_NEVPT2_GPU_MIB=" << d.totalGlobalMem/(1024*1024) << '\n';
}
