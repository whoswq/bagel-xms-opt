// SPDX-License-Identifier: GPL-3.0-or-later
// The Cholesky whitener need not be symmetric. Compare W^T W, including
// all off-diagonal entries, against the Gram of the reference whitener.
#include <src/df/cuda/metric_subspace.cuh>
#include <fstream>
#include <iomanip>
using namespace bagel::gpu;

namespace {
void read(const char* path, vector<double>& a) {
  std::ifstream f(path, std::ios::binary);
  if (!f.read(reinterpret_cast<char*>(a.data()), a.size() * sizeof(double)) ||
      f.peek() != std::char_traits<char>::eof())
    throw runtime_error("Invalid metric file size");
}

bool compare(cublasHandle_t h, int n, const vector<double>& cpu, Buffer<>& w, Buffer<>& scratch) {
  const size_t nn = cpu.size();
  vector<double> gram(nn), ref(nn);
  const double one = 1., zero = 0.;
  auto compute = [&](vector<double>& g) {
    check(cublasDgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, w.p, n, w.p, n, &zero, scratch.p, n));
    scratch.download(g.data(), nn);
  };
  compute(gram);
  w.upload(cpu);
  compute(ref);
  Norms d;
  for (size_t i = 0; i < nn; ++i) {
    if (!std::isfinite(gram[i]) || !std::isfinite(ref[i])) throw runtime_error("Nonfinite Gram matrix");
    d.add(gram[i], ref[i]);
  }
  const double scale = std::sqrt(std::max(d.a, d.b)), error = std::sqrt(d.diff);
  bool ok = error <= 1.e-12 * std::max(1., scale);
  std::cout << std::setprecision(12) << "rel_cpu_gram=" << error / scale
            << " abs_fallback=" << (ok && error > 1.e-12 * scale) << " failed=" << !ok << std::endl;
  return ok;
}

void analytic(cublasHandle_t h) {
  constexpr int n = 257;
  constexpr double cutoff = 0.125;
  const size_t nn = size_t(n) * n;
  vector<double> a(nn), ref(nn), copy(nn);
  Buffer<> x(nn), w(nn);
  for (int i = 0; i < n; ++i) {
    double v = 1. + i / 256.;
    a[i * (n + 1)] = v;
    ref[i * (n + 1)] = 1. / std::sqrt(v);
  }
  auto run = [&](const char* name, bool expect, size_t budget = SIZE_MAX) {
    x.upload(a);
    const bool accepted = coulomb::projected_cholesky(h, n, cutoff, x.p, w.p, budget, false, true, Clock::now());
    x.download(copy.data(), nn);
    if (copy != a) throw runtime_error("Metric modified before fallback");
    if (accepted != expect) throw runtime_error(std::string("Unexpected dispatch for ") + name);
    std::cout << name << " accepted=" << accepted << std::endl;
    if (accepted && !compare(h, n, ref, w, x)) throw runtime_error("Incorrect whitener");
  };
  run("full_rank", true);
  run("budget", false, device_traffic().live);
  // Two independent 45 degree rotations, each coupling an excluded
  // direction and an active one. Include the partial final CUDA tile.
  for (int i = 0; i < 2; ++i) {
    const int j = n - i - 1;
    const double low = (i + 1) / 32., high = 1.5 + i;
    a[i * (n + 1)] = a[j * (n + 1)] = (high + low) / 2;
    a[i * n + j] = a[j * n + i] = (high - low) / 2;
    ref[i * (n + 1)] = ref[j * (n + 1)] = ref[i * n + j] = ref[j * n + i] = 0.5 / std::sqrt(high);
  }
  run("rotated_rank_loss", true);
  a[2 * (n + 1)] = -1.;
  run("indefinite", false);
  a[2 * (n + 1)] = 0.;
  run("singular", false);
  a[2 * (n + 1)] = cutoff;
  run("exact_cutoff", false);
  a[2 * (n + 1)] = cutoff * 1.0001;
  run("near_cutoff", false);
  for (int i = 2; i < 17; ++i) a[i * (n + 1)] = 0.03125;
  run("block_exhausted", false);
}
}  // namespace

int main(int argc, char** argv) try {
  Blas h;
  check(cublasCreate(&h.h));
  if (argc == 1) {
    analytic(h.h);
    return 0;
  }
  if (argc != 5) throw runtime_error("check_metric_subspace [n cutoff raw.bin cpu_inverse_half.bin]");
  int n = std::stoi(argv[1]);
  double cutoff = std::stod(argv[2]);
  if (n <= 0 || n > 65535 || !(cutoff > 0.) || !std::isfinite(cutoff)) throw runtime_error("Invalid input");
  const size_t nn = size_t(n) * n;
  vector<double> a(nn), cpu(nn), times;
  read(argv[3], a);
  read(argv[4], cpu);
  Buffer<> x(nn), w(nn);
  for (int i = 0; i < 9; ++i) {
    auto start = Clock::now();
    x.upload(a);
    if (!coulomb::projected_cholesky(h.h, n, cutoff, x.p, w.p, SIZE_MAX, i == 0, true, start))
      throw runtime_error("Subspace rejected, full solver required");
    check(cudaStreamSynchronize(nullptr));
    if (i > 1) times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
  }
  std::sort(times.begin(), times.end());
  std::cout << "warm_projected_ms=" << times[times.size() / 2] << " ";
  return !compare(h.h, n, cpu, w, x);
} catch (const std::exception& e) {
  std::cerr << e.what() << std::endl;
  return 2;
}
