// Exact CPU action on the occupied entries of each annihilator panel.
// The caller supplies CSR rows sorted by orbital and a signed, one-based
// determinant index. No concurrent updates, pruning, or approximate integrals.
#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

template<int fixed>
void apply(const double* x, double* y, const double* a, int width, int roots,
           int rows, const int32_t* start, const int32_t* col, const int32_t* det) {
  const int m = fixed ? fixed : roots;
  std::vector<double> source(static_cast<size_t>(width) * m);
  for (int r = 0; r < rows; ++r) {
    const int lo = start[r], hi = start[r+1];
    for (int j = lo; j < hi; ++j) {
      const auto off = static_cast<size_t>(std::abs(det[j])-1) * m;
      const double phase = det[j] < 0 ? -1.0 : 1.0;
      for (int k = 0; k < m; ++k)
        source[(j-lo)*m+k] = phase * x[off+k];
    }
    for (int i = lo; i < hi; ++i) {
      const auto off = static_cast<size_t>(std::abs(det[i])-1) * m;
      const double phase = det[i] < 0 ? -1.0 : 1.0;
      const auto* row = a + static_cast<size_t>(col[i]) * width;
      if (fixed) {
        double sum[fixed ? fixed : 1] = {};
        for (int j = lo; j < hi; ++j) {
          const double v = row[col[j]];
          for (int k = 0; k < fixed; ++k)
            sum[k] += v * source[(j-lo)*fixed+k];
        }
        for (int k = 0; k < fixed; ++k)
          y[off+k] += phase * sum[k];
      } else {
        for (int j = lo; j < hi; ++j) {
          const double v = phase * row[col[j]];
          for (int k = 0; k < m; ++k)
            y[off+k] += v * source[(j-lo)*m+k];
        }
      }
    }
  }
}
}

extern "C" int dyall_sparse(const double* x, double* y, const double* a, int width,
                             int m, int rows, const int32_t* start,
                             const int32_t* col, const int32_t* det) noexcept {
  try {
    using Kernel = decltype(&apply<0>);
    const Kernel f[] = {apply<0>,apply<1>,apply<2>,apply<3>,apply<4>,apply<5>,apply<6>};
    f[m <= 6 ? m : 0](x, y, a, width, m, rows, start, col, det);
    return 0;
  } catch (...) {
    return -1;
  }
}

// Integral derivative for fixed X. Weighted contains X W, with symmetric W.
extern "C" int dyall_density(const double* x, const double* weighted, double* a, int width,
                              int m, int rows, const int32_t* start,
                              const int32_t* col, const int32_t* det) noexcept {
  try {
    std::vector<double> source(static_cast<size_t>(width) * m);
    for (int r = 0; r < rows; ++r) {
      const int lo = start[r], hi = start[r+1];
      for (int j = lo; j < hi; ++j) {
        const auto off = static_cast<size_t>(std::abs(det[j])-1) * m;
        const double phase = det[j] < 0 ? -1.0 : 1.0;
        for (int k = 0; k < m; ++k)
          source[(j-lo)*m+k] = phase * x[off+k];
      }
      for (int i = lo; i < hi; ++i) {
        const auto off = static_cast<size_t>(std::abs(det[i])-1) * m;
        const double phase = det[i] < 0 ? -1.0 : 1.0;
        auto* row = a + static_cast<size_t>(col[i]) * width;
        for (int j = lo; j < hi; ++j) {
          double value = 0;
          for (int k = 0; k < m; ++k)
            value += weighted[off+k] * source[(j-lo)*m+k];
          row[col[j]] += phase * value;
        }
      }
    }
    return 0;
  } catch (...) {
    return -1;
  }
}
