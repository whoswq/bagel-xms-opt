// SPDX-License-Identifier: GPL-3.0-or-later
// Compare cuSOLVER eigensolvers on a single raw BAGEL Coulomb matrix.
// Timings exclude matrix copies, workspace allocation and reconstruction.
#include <src/df/cuda/metric.cuh>
#include <fstream>
#include <iomanip>
#include <iostream>
using namespace bagel::gpu;
using coulomb::check_solver;

namespace {
struct Parameters {
  cusolverDnParams_t generic{};
  syevjInfo_t jacobi{};
  Parameters() {
    check_solver(cusolverDnCreateParams(&generic));
    check_solver(cusolverDnCreateSyevjInfo(&jacobi));
  }
  ~Parameters() {
    cusolverDnDestroySyevjInfo(jacobi);
    cusolverDnDestroyParams(generic);
  }
};

vector<double> read(const char* path, size_t count) {
  std::ifstream f(path, std::ios::binary);
  vector<double> v(count);
  if (!f.read(reinterpret_cast<char*>(v.data()), sizeof(double) * count) || f.peek() != std::char_traits<char>::eof())
    throw runtime_error("Incorrect metric file size");
  return v;
}

void test(cusolverDnHandle_t h, cublasHandle_t blas, int n, double cutoff, const vector<double>& raw,
          const vector<double>& cpu, const std::string& name, int repeat) {
  Parameters params;
  const auto mode = CUSOLVER_EIG_MODE_VECTOR;
  const auto part = name == "upper" ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;
  const int ld = name == "padded" ? (n + 31) / 32 * 32 : n;
  Buffer<> a(size_t(ld) * n), w(n), out(size_t(n) * n);
  Buffer<int> info(1);
  int count = 0, found = n;
  size_t bytes = 0, host_bytes = 0;
  if (name == "range")
    check_solver(cusolverDnDsyevdx_bufferSize(h, mode, CUSOLVER_EIG_RANGE_V, part, n, a.p, ld, cutoff,
                                              std::numeric_limits<double>::max(), 1, n, &found, w.p, &count));
  else if (name == "jacobi")
    check_solver(cusolverDnDsyevj_bufferSize(h, mode, part, n, a.p, ld, w.p, &count, params.jacobi));
  else if (name == "generic")
    check_solver(cusolverDnXsyevd_bufferSize(h, params.generic, mode, part, n, CUDA_R_64F, a.p, ld, CUDA_R_64F, w.p,
                                             CUDA_R_64F, &bytes, &host_bytes));
  else if (name == "lower" || name == "upper" || name == "padded")
    check_solver(cusolverDnDsyevd_bufferSize(h, mode, part, n, a.p, ld, w.p, &count));
  else
    throw runtime_error("Unknown solver");
  Buffer<> work(count ? size_t(count) : (bytes + 7) / 8);
  vector<unsigned char> host(host_bytes);
  vector<double> times;
  for (int i = 0; i <= repeat; ++i) {
    check(cudaMemcpy2D(a.p, size_t(ld) * 8, raw.data(), size_t(n) * 8, size_t(n) * 8, n, cudaMemcpyHostToDevice));
    check(cudaStreamSynchronize(nullptr));
    auto start = Clock::now();
    if (name == "range")
      check_solver(cusolverDnDsyevdx(h, mode, CUSOLVER_EIG_RANGE_V, part, n, a.p, ld, cutoff,
                                     std::numeric_limits<double>::max(), 1, n, &found, w.p, work.p, count, info.p));
    else if (name == "jacobi")
      check_solver(cusolverDnDsyevj(h, mode, part, n, a.p, ld, w.p, work.p, count, info.p, params.jacobi));
    else if (name == "generic")
      check_solver(cusolverDnXsyevd(h, params.generic, mode, part, n, CUDA_R_64F, a.p, ld, CUDA_R_64F, w.p, CUDA_R_64F,
                                    work.p, bytes, host.data(), host_bytes, info.p));
    else
      check_solver(cusolverDnDsyevd(h, mode, part, n, a.p, ld, w.p, work.p, count, info.p));
    int status;
    info.download(&status, 1);
    if (status || found < 1 || found > n) throw runtime_error(name + " failed, info=" + std::to_string(status));
    times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
  }
  vector<double> eig(found);
  w.download(eig.data(), found);
  if (!std::is_sorted(eig.begin(), eig.end()) ||
      !std::all_of(eig.begin(), eig.end(), [](double v) { return std::isfinite(v); }))
    throw runtime_error("Invalid spectrum");
  int first = int(std::upper_bound(eig.begin(), eig.end(), cutoff) - eig.begin());
  if (first == found) throw runtime_error("Empty active spectrum");
  // Rescale the selected vectors in a contiguous n by rank submatrix.
  int rank = found - first;
  Buffer<> x(size_t(n) * rank);
  check(cudaMemcpy2D(x.p, n * 8, a.p + size_t(ld) * first, ld * 8, n * 8, rank, cudaMemcpyDeviceToDevice));
  coulomb::weight_columns<<<dim3((n + 255) / 256, rank), 256>>>(x.p, w.p + first, n, cutoff);
  const double one = 1., zero = 0.;
  check(cublasDsyrk(blas, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, rank, &one, x.p, n, &zero, out.p, n));
  coulomb::complete_upper<<<dim3((n + 31) / 32, (n + 31) / 32), dim3(32, 8)>>>(out.p, n);
  vector<double> inverse(cpu.size());
  out.download(inverse.data(), inverse.size());
  Norms norm;
  for (size_t i = 0; i < cpu.size(); ++i) {
    if (!std::isfinite(inverse[i])) throw runtime_error("Nonfinite output");
    norm.add(inverse[i], cpu[i]);
  }
  std::sort(times.begin() + 1, times.end());
  const double rel = std::sqrt(norm.diff / std::max(norm.a, norm.b));
  std::cout << std::setprecision(10) << "solver=" << name << " first_ms=" << times[0]
            << " median_ms=" << times[1 + repeat / 2] << " removed=" << n - rank << " kept_min=" << eig[first]
            << " rel_cpu=" << rel << " device_bytes=" << work.count * 8 << " host_bytes=" << host_bytes << std::endl;
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc < 7) throw runtime_error("metric_eigh n cutoff raw.bin cpu.bin odd_repeats solver [solver ...]");
  int n = std::stoi(argv[1]), repeat = std::stoi(argv[5]);
  double cutoff = std::stod(argv[2]);
  if (n < 1 || n > 46340 || repeat < 1 || !(repeat % 2) || !std::isfinite(cutoff) || cutoff < 0)
    throw runtime_error("Invalid dimension, threshold or repeat count");
  auto raw = read(argv[3], size_t(n) * n), cpu = read(argv[4], size_t(n) * n);
  Blas b;
  check(cublasCreate(&b.h));
  coulomb::Solver s;
  for (int i = 6; i < argc; ++i) test(s.h, b.h, n, cutoff, raw, cpu, argv[i], repeat);
} catch (const std::exception& e) {
  std::cerr << e.what() << std::endl;
  return 2;
}
