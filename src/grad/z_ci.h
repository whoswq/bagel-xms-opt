// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstdint>
#include <memory>
#include <vector>

namespace bagel { namespace cas_response {

#ifdef BAGEL_CUDA
// One instance belongs to one NativeZAction. Excitation CSR and reference
// panels are immutable. trial() retains only a single pending batch.
class ZCI {
  struct Impl;
  std::unique_ptr<Impl> data_;
  bool disabled_=false;
 public:
  ZCI();
  ~ZCI();
  bool trial(int n, int rows, const std::vector<double>& weights,
             const std::vector<uint64_t>& offsets, const std::vector<uint32_t>& columns,
             const std::vector<double>& values, const std::vector<std::vector<double>>& pairs,
             const std::vector<std::vector<double>>& refs, const std::vector<const double*>& z,
             const double* h1, const double* h2, std::vector<double>& gram);
  bool finish(const std::vector<const double*>& h1, const std::vector<const double*>& h2,
              const std::vector<double>& shifts, double lambda, std::vector<double>& image);
  bool streamed() const;
  bool ordered_rdms(const double* z,const std::vector<double>& weights,
                    std::vector<double>& one,std::vector<double>& gram);
  bool checking() const;
  bool compare(const char* name, const double* candidate, const double* reference, std::size_t count);
};
#endif

} } // bagel::cas_response
