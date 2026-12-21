// Single-block stand-ins for executing original SMITH Task_local::compute
// bodies. No tensor identities or generated MRPT IR are used here.
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace reference {

using Block = std::vector<double>;
using Data = std::map<std::string, Block>;
using Pointer = std::unique_ptr<double[]>;

struct Index {
  char space;
  int n;
  int size() const { return n; }
  bool operator==(const Index& b) const { return space == b.space; }
};

struct Tensor {
  Data& data;
  std::string name;

  template<class... Axes>
  std::size_t get_size(Axes... axes) const {
    std::size_t n = 1;
    for (auto x : std::initializer_list<Index>{axes...}) n *= x.size();
    return n;
  }

  template<class... Axes>
  std::string key(Axes... axes) const {
    return name + "_" + std::string{axes.space...};
  }

  template<class... Axes>
  Pointer get_block(Axes... axes) const {
    const Block& src = data.at(key(axes...));
    if (src.size() != get_size(axes...)) throw std::runtime_error("input shape");
    Pointer result(new double[src.size()]);
    std::copy(src.begin(), src.end(), result.get());
    return result;
  }

  template<class... Axes>
  void add_block(const Pointer& src, Axes... axes) {
    Block& out = data[key(axes...)];
    if (out.empty()) out.resize(get_size(axes...));
    if (out.size() != get_size(axes...)) throw std::runtime_error("output shape");
    for (std::size_t i = 0; i < out.size(); ++i) out[i] += src[i];
  }
};

template<int... Args, class... Dims>
void sort_indices(const Pointer& src, Pointer& dst, Dims... dims) {
  constexpr int rank = sizeof...(Dims);
  static_assert(sizeof...(Args) == rank + 4, "sort rank");
  const int args[] = {Args...};
  const int sizes[] = {dims...};
  int total = 1;
  for (int n : sizes) total *= n;
  for (int i = 0; i < total; ++i) {
    int x[rank], rem = i;
    for (int d = 0; d < rank; ++d) {
      x[d] = rem % sizes[d];
      rem /= sizes[d];
    }
    int j = 0;
    for (int d = rank - 1; d >= 0; --d) j = j * sizes[args[d]] + x[args[d]];
    const double old = args[rank] ? dst[j] * args[rank] / args[rank+1] : 0.0;
    dst[j] = old + src[i] * args[rank+2] / args[rank+3];
  }
}

inline void dscal_(int n, double scale, double* p, int stride) {
  for (int i = 0; i < n; ++i) p[i*stride] *= scale;
}

inline void dgemm_(const char* ta, const char* tb, int m, int n, int k,
                   double alpha, const Pointer& a, int lda, const Pointer& b, int ldb,
                   double beta, Pointer& c, int ldc) {
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      double dot = 0.0;
      for (int z = 0; z < k; ++z)
        dot += a[*ta == 'T' ? z + i*lda : i + z*lda] * b[*tb == 'N' ? z + j*ldb : j + z*ldb];
      c[i + j*ldc] = alpha * dot + beta * c[i + j*ldc];
    }
}

struct Task {
  double e0_;
  std::vector<Index>* range_[3];
  std::vector<Index> axes;
  std::vector<Tensor> tensors;

  Task(Data& data, double e0, std::vector<Index>* ranges, const std::string& shape,
       std::initializer_list<std::string> names) : e0_(e0) {
    for (int i = 0; i < 3; ++i) range_[i] = ranges + i;
    for (char x : shape) axes.push_back(ranges[std::string("cxa").find(x)][0]);
    for (auto name : names) tensors.push_back(Tensor{data, name});
  }
  Index b(int i) const { return axes.at(i); }
  Tensor* out() { return &tensors.at(0); }
  Tensor* in(int i) { return &tensors.at(i+1); }
  // Member declarations for the original SMITH bodies go here.
  /* DECLARATIONS */
};

// The old, real compute_hrdm() loop with the hrdm1 construction inlined.
inline Block holes(int n, const Block& one, const Block& two) {
  Block out(two);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      for (int k = 0; k < n; ++k) {
        out[k+n*(j+n*(i+n*j))] += 2 * (2 * (k==i) - one[k+n*i]);
        out[k+n*(j+n*(j+n*i))] += one[k+n*i];
        out[k+n*(j+n*(i+n*k))] -= 2 * (j==i) - one[j+n*i];
        out[k+n*(j+n*(k+n*i))] -= 2 * one[j+n*i];
      }
  return out;
}

inline void compare(const std::string& id, const Block& x, const Block& y, double& worst) {
  if (x.size() != y.size()) throw std::runtime_error(id + " size");
  for (std::size_t i = 0; i < x.size(); ++i) {
    double error = std::abs(x[i] - y[i]);
    if (!(error <= 1.e-11 * (1.0 + std::abs(y[i]))))
      throw std::runtime_error(id + " at " + std::to_string(i) + " differs by " + std::to_string(error));
    worst = std::max(worst, error);
  }
}

} // namespace reference
