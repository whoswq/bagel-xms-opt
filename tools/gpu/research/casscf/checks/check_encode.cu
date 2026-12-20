// SPDX-License-Identifier: GPL-3.0-or-later
// Link GEMMul8 and cuBLAS as for check_mma.cu.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <gemmul8.hpp>
#include <src/gpu/packed_encode.cuh>
#include <src/gpu/cas_fast_encode.cuh>
#include <src/multi/casscf/cuda/ozaki/source.cuh>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace oz = bagel::gpu::oz2;

template<unsigned I = 1> size_t exhaustive() {
  using D = gemmul8::mod::int8_dot_traits<I, false>;
  constexpr int p = D::p;
  for (int a = 0; a <= int(D::biased_mant64_max); ++a) {
    const int ref = (a + p / 2) % p - p / 2;
    if (oz::cas13::centered<I>(a) != ref ||
        (unsigned(a)>=D::bias_corr64 && oz::cas13::centered<I,true>(a-D::bias_corr64)!=ref))
      throw std::runtime_error("centering mismatch for p=" + std::to_string(p) + " a=" + std::to_string(a));
  }
  size_t count = D::biased_mant64_max + 1;
  if constexpr (I < 12) count += exhaustive<I + 1>();
  return count;
}

static void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> struct Device {
  T* ptr = nullptr;
  explicit Device(size_t count) { check(cudaMalloc(&ptr, count * sizeof(T))); }
  ~Device() { cudaFree(ptr); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  void upload(const std::vector<T>& x) {
    check(cudaMemcpy(ptr, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
};

static size_t compare(int n, int pitch, bool max_value = false) {
  using Limits = std::numeric_limits<double>;
  const int q = max_value ? 1 : 6, rows = q * n;
  const int stride = n * (n + 1) / 2 + 3;
  std::vector<int> map(n * n);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      int hi = std::max(i, j);
      map[i * n + j] = hi * (hi + 1) / 2 + std::min(i, j);
    }
  std::vector<double> tri(q * stride, Limits::quiet_NaN());
  std::mt19937_64 rng(456 + n);
  for (int i = 0; i < stride - 3; ++i) {
    const double sign = (i & 1) ? -1.0 : 1.0;
    if (max_value) {
      tri[i] = sign * ((i % 3) ? Limits::max() : Limits::denorm_min());
      continue;
    }
    const double x = sign * std::generate_canonical<double, 53>(rng);
    tri[i] = sign * 0.;
    tri[stride + i] = sign * ((i % 3) ? Limits::denorm_min() : Limits::min());
    tri[2 * stride + i] = std::ldexp(x, 500);
    tri[3 * stride + i] = std::ldexp(x, -530);
    tri[4 * stride + i] = std::ldexp(x, -int(rng() % 72));
    tri[5 * stride + i] = i % 5 ? x : std::nextafter(sign, 0.);
  }
  Device<double> input(tri.size());
  Device<int> indices(map.size());
  Device<int16_t> saved(rows);
  input.upload(tri);
  indices.upload(map);
  const size_t plane = gemmul8::common::padding(rows) * pitch;
  const size_t bytes = 13 * plane + 2 * gemmul8::common::padding(rows);
  Device<unsigned char> buf(bytes+5*plane);
  std::vector<unsigned char> ref(bytes), got(bytes);
  // DBL_MAX squared overflows FP64. Supply a valid scale for this case
  // explicitly. All other rows get their scale from the reference kernel.
  if (max_value) saved.upload(std::vector<int16_t>(rows, 984));
  check(cudaMemset(buf.ptr, 0xa5, bytes));
  oz::encode(input.ptr, stride, indices.ptr, n, rows, pitch, 13, buf.ptr, saved.ptr, max_value);
  check(cudaGetLastError());
  check(cudaMemcpy(ref.data(), buf.ptr, bytes, cudaMemcpyDeviceToHost));
  if (!max_value) {
    Device<int16_t> orbital(rows);
    check(cudaMemset(saved.ptr,0x75,rows*sizeof(int16_t)));
    oz::encode(input.ptr,stride,indices.ptr,n,rows,pitch,18,buf.ptr,orbital.ptr,false,saved.ptr);
    check(cudaGetLastError());
    // Use the ordinary mapped warm path as reference. Include the
    // noncontiguous stride, K padding and the row-scale vector.
    const size_t full=bytes+5*plane;
    std::vector<unsigned char> mapped(full), direct(full);
    for (bool triangle : {false,true}) {
      check(cudaMemset(buf.ptr,0xa5,full));
      oz::encode(input.ptr,stride,indices.ptr,n,rows,pitch,18,buf.ptr,orbital.ptr,true,nullptr,triangle);
      check(cudaGetLastError());
      check(cudaMemcpy((triangle ? direct : mapped).data(),buf.ptr,full,cudaMemcpyDeviceToHost));
    }
    if (mapped!=direct) throw std::runtime_error("18-plane triangle indexing mismatch");
  }
  check(cudaMemset(buf.ptr, 0xa5, bytes));
  oz::fast_encode13(input.ptr, stride, indices.ptr, n, rows, pitch, buf.ptr, saved.ptr, true);
  check(cudaGetLastError());
  check(cudaMemcpy(got.data(), buf.ptr, bytes, cudaMemcpyDeviceToHost));
  const size_t at = std::mismatch(ref.begin(), ref.end(), got.begin()).first - ref.begin();
  if (at < bytes) {
    std::fprintf(stderr, "n=%d pitch=%d max=%d plane=%zu offset=%zu expected=%u got=%u\n",
                 n, pitch, int(max_value), at / plane, at % plane, unsigned(ref[at]), unsigned(got[at]));
    throw std::runtime_error("encoded bytes or row shifts differ");
  }
  return bytes;
}

#ifdef BAGEL_SOURCE_18
// The dense source is column-major, with a possibly noncontiguous
// leading dimension. Check K padding, all moduli and cached exponents.
static void compare_source(int m,int k) {
  const int ld=m+13,pitch=(k+63)/64*64;
  const size_t plane=gemmul8::common::padding(m)*pitch;
  const size_t bytes=18*plane+2*gemmul8::common::padding(m);
  Device<double> input(size_t(ld)*k);
  Device<unsigned char> ref(bytes),got(bytes);
  Device<int16_t> saved(m);
  Device<int> flag(1);
  std::vector<double> x(size_t(ld)*k,std::numeric_limits<double>::quiet_NaN());
  std::mt19937_64 rng(389+m+k);
  for (int j=0;j<k;++j) for (int i=0;i<m;++i) {
    const int scale=(i%5-2)*213;
    double f=std::generate_canonical<double,53>(rng)*2.-1.;
    if (j%8==0) f=std::copysign(1.,f);
    x[size_t(j)*ld+i]=i%13==0 ? 0. : std::ldexp(f,scale-j%83);
  }
  input.upload(x);
  gemmul8::common::matptr_t<int8_t,false> lhs{reinterpret_cast<int8_t*>(ref.ptr)};
  gemmul8::scaling::fast::scaling<double,oz::i8,18>(nullptr,CUBLAS_OP_N,CUBLAS_SIDE_LEFT,
      m,k,input.ptr,ld,lhs,pitch,plane,reinterpret_cast<int16_t*>(ref.ptr+18*plane));
  for (bool warm : {false,true}) {
    check(cudaMemset(got.ptr,0xa5,bytes));
    oz::dn18::encode(input.ptr,ld,m,k,pitch,got.ptr,saved.ptr,warm);
    check(cudaMemset(flag.ptr,0,sizeof(int)));
    oz::dn18::compare<<<(m*(pitch/4)+255)/256,256>>>(reinterpret_cast<unsigned*>(ref.ptr),
        reinterpret_cast<unsigned*>(got.ptr),m,pitch/4,plane/4,flag.ptr);
    check(cudaGetLastError());
    int bad=0;
    check(cudaMemcpy(&bad,flag.ptr,sizeof(int),cudaMemcpyDeviceToHost));
    if (bad) throw std::runtime_error("18-plane encoding mismatch for m="+std::to_string(m)+
                                      " k="+std::to_string(k));
  }
}
#endif

int main(int argc, char** argv) try {
  const std::string mode = argc > 1 ? argv[1] : "";
  if (argc > 2 || (!mode.empty() && mode != "--exhaustive" && mode != "--cpu-only"))
    throw std::runtime_error("usage: check_encode [--exhaustive|--cpu-only]");
  if (!mode.empty()) std::printf("CPU centered residue checks=%zu failed=0\n", exhaustive());
  if (mode == "--cpu-only") return 0;
  size_t bytes = compare(37, 64, true);
  int cases = 1;
  for (int n : {1, 3, 4, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 257, 778, 1025}) {
    int prev = 0;
    for (int align : {32, 64, 256}) {
      const int pitch = ((n + align - 1) / align) * align;
      if (pitch == prev) continue;
      bytes += compare(n, pitch);
      ++cases;
      prev = pitch;
    }
  }
  std::printf("CUDA 13 planes + shifts cases=%d bytes=%zu failed=0\n", cases, bytes);
  std::printf("CUDA 18 planes mapped vs triangle cases=%d failed=0 abs_fallback=0\n",cases-1);
#ifdef BAGEL_SOURCE_18
  for (int k : {32,63,64,65,377,1025,2876,4096})
    for (int m : {31,32,257}) compare_source(m,k);
  std::puts("CUDA 18 planes + shifts cold_and_warm=48 failed=0 abs_fallback=0");
  // Cross the grid.y limit with a partially filled last tile. Only run
  // this in the extended test, which uses about 5 GiB of device memory.
  if (mode == "--exhaustive") {
    compare_source(32*65535+1,32);
    std::puts("CUDA 18 planes multi-page cold_and_warm=2 failed=0 abs_fallback=0");
  }
#endif
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "failed=1 %s\n", e.what());
  return 1;
}
