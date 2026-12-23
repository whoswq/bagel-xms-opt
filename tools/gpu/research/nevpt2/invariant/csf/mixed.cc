// SPDX-License-Identifier: GPL-3.0-or-later
// Standalone AO overlaps for displaced geometries, one call per process.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <src/global.h>
#include <src/wfn/geometry.h>
#include <src/integral/os/overlapbatch.h>
#include <src/mat1e/mixedbasis.h>
#include <src/util/namd/atomic_following_transport.h>

namespace {
std::shared_ptr<const bagel::Geometry> geometry(const char* path) {
  const auto blocks = std::make_shared<bagel::PTree>(std::string(path))->get_child("bagel");
  if (!blocks || !blocks->size() || (*blocks->begin())->get<std::string>("title") != "molecule")
    throw std::invalid_argument("expected a leading molecule block");
  // Only the original AO shells are needed. Avoid constructing two DF tensors.
  return std::make_shared<bagel::Geometry>(*blocks->begin(), bagel::Geometry::DFSetup::Defer, 0);
}
}

extern "C" int native_mixed(const char* left, const char* right, int n, double* out) try {
  if (!left || !right || !out || n <= 0)
    throw std::invalid_argument("invalid AO overlap arguments");
  bagel::static_variables();
  const auto bra = geometry(left);
  const auto ket = geometry(right);
  if (bra->nbasis() != n || ket->nbasis() != n ||
      !bagel::namd::geometries_atom_following_compatible(*bra, *ket))
    throw std::invalid_argument("incompatible AO dimensions, atom order or basis");

  // Respect the same guard as Reference::project_coeff. MixedBasis(g0,g1)
  // takes rows from g1 and columns from g0 in column-major storage.
  bagel::namd::record_cross_geometry_overlap_call("native_mixed");
  const bagel::MixedBasis<bagel::OverlapBatch> overlap(ket, bra);
  if (!std::all_of(overlap.data(), overlap.data() + overlap.size(),
                   [](double x) { return std::isfinite(x); }))
    throw std::runtime_error("non-finite cross-geometry AO overlap");
  std::copy_n(overlap.data(), overlap.size(), out);  // out[i + n*j] = <left i | right j>
  return 0;
} catch (const std::exception& e) {
  std::cerr << "CSF_MIXED_ERROR " << e.what() << std::endl;
  return 1;
} catch (...) {
  std::cerr << "CSF_MIXED_ERROR unknown exception" << std::endl;
  return 1;
}
