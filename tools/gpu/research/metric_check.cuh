// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/df/cuda/metric_subspace.cuh>
#include <fstream>

namespace bagel::gpu {
static thread_local Traffic& traffic = device_traffic();
__host__ __device__ inline size_t triangle(int i) { return size_t(i)*(i+1)/2; }
#include <src/gpu/ozaki2.cuh>

namespace metric_check {
inline void read(const char* file, vector<double>& x) {
  std::ifstream input(file, std::ios::binary);
  if (!input.read(reinterpret_cast<char*>(x.data()), sizeof(double)*x.size()) ||
      input.peek() != std::char_traits<char>::eof())
    throw runtime_error("Expected exactly n*n column-major doubles");
}

template<class Op> double median_ms(Op op) {
  vector<double> times;
  for (int j = 0; j < 9; ++j) {
    auto start = Clock::now();
    op();
    check(cudaStreamSynchronize(nullptr));
    if (j > 1) times.push_back(std::chrono::duration<double, std::milli>(Clock::now()-start).count());
  }
  std::sort(times.begin(), times.end());
  return times[times.size()/2];
}

inline Norms compare(const vector<double>& x, const vector<double>& ref) {
  if (x.size() != ref.size()) throw runtime_error("Incompatible metric dimensions");
  Norms norm;
  for (size_t i = 0; i < x.size(); ++i) {
    if (!std::isfinite(x[i]) || !std::isfinite(ref[i])) throw runtime_error("Nonfinite metric comparison");
    norm.add(x[i], ref[i]);
  }
  return norm;
}

inline bool accepted(const Norms& d) {
  return std::sqrt(d.diff) <= 1.e-12*std::max(1.,std::sqrt(std::max(d.a,d.b)));
}

inline double relative(const Norms& d) {
  return d.diff ? std::sqrt(d.diff/std::max(d.a,d.b)) : 0.;
}

struct Sample {
  cublasHandle_t h;
  const int n;
  const size_t nn;
  Buffer<> v, original, transpose, weights;
  int rank = 0;

  Sample(cublasHandle_t handle, int dim)
      : h(handle), n(dim), nn(size_t(n)*n), v(nn), original(nn), transpose(nn), weights(n) {}

  coulomb::SpectralCheck spectral(const vector<double>& raw, double cutoff,
                                   size_t refinement_budget = SIZE_MAX, double last_scale = 1.) {
    v.upload(raw);
    original.upload(raw);
    coulomb::complete_upper<<<dim3((n+31)/32, (n+31)/32), dim3(32,8)>>>(original.p, n);
    check(cudaGetLastError());
    coulomb::InverseHalf solver(h, n, MetricInverse::Spectral, v.p, SIZE_MAX);
    vector<double> eig;
    solver.diagonalize(v.p, eig);
    rank = eig.end() - std::upper_bound(eig.begin(), eig.end(), cutoff);
    if (!rank) throw runtime_error("Empty metric subspace");
    // A deliberate perturbation exercises the correction on well-conditioned inputs.
    if (last_scale != 1.) check(cublasDscal(h, n, &last_scale, v.p + nn - n, 1));
    oz2::Ops product;
    product.limit = refinement_budget;
    const auto result = coulomb::refine_spectral(h, solver, n, rank, cutoff, v, original,
                                                  transpose, weights, product);
    if (product.w != 20 || !(result.final <= 1.e-12)) throw runtime_error("Unexpected spectral correction");
    return result;
  }

  // W can differ by an orthogonal factor. Compare all entries of W^T W.
  vector<double> gram(const vector<double>* reference = nullptr) {
    if (reference)
      v.upload(*reference);
    else
      check(cublasDdgmm(h, CUBLAS_SIDE_LEFT, n, n, transpose.p, n, weights.p, 1, v.p, n));
    const double one = 1., zero = 0.;
    check(cublasDgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, v.p, n, v.p, n, &zero, original.p, n));
    vector<double> result(nn);
    original.download(result.data(), nn);
    return result;
  }
};
}  // namespace metric_check
}  // namespace bagel::gpu
