// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <memory>
#include <mutex>
#include <utility>

namespace bagel {
template<typename DataType> class Vector_;
class Reference;
class Matrix;
class Geometry;
class DFHalfDist;
class DFFullDist;
struct CPCASSCFSharedContext;

namespace caspt2grad_cache {

// Both compute_Y implementations share this entry for the lifetime of halfj.
// Take a snapshot under the lock, then build missing quantities outside it.
// Concurrent targets for one halfj must share the same reference keys.
struct YReference {
  std::shared_ptr<const DFFullDist> full, fullo;
  std::shared_ptr<const Matrix> hmo, fock_d0sa_mo, rdm1_occ;
  bool ready() const { return full && fullo && hmo && fock_d0sa_mo; }
};

struct TargetCache {
  std::mutex mu;
  YReference y;
  // The property solver can populate the active Fock before the first
  // Y lookup. Key it independently of the Y intermediates.
  template<typename Build>
  std::shared_ptr<const Matrix> averaged_fock(const std::shared_ptr<const Reference>& ref,
                                              const Build& build, bool& hit) {
    std::lock_guard<std::mutex> lock(mu);
    hit = active_fock && same_owner(active_ref, ref);
    if (!hit) {
      active_fock = build();
      active_ref = ref;
    }
    return active_fock;
  }

  std::shared_ptr<const DFFullDist> qij, qijd2;
  std::shared_ptr<const Matrix> d0mo;
  std::shared_ptr<const Vector_<double>> cd0;
  std::shared_ptr<CPCASSCFSharedContext> z_ctx;

  YReference lookup(const std::shared_ptr<const Matrix>& coeff,
                    const std::shared_ptr<const Reference>& ref,
                    const std::shared_ptr<const Geometry>& geom) {
    std::lock_guard<std::mutex> lock(mu);
    if (!same_owner(coeff_key, coeff) || !same_owner(ref_key, ref) || !same_owner(geom_key, geom)) {
      coeff_key = coeff;
      ref_key = ref;
      geom_key = geom;
      y = {};
      qij.reset();
      qijd2.reset();
      d0mo.reset();
      cd0.reset();
      last_fullks.reset();
      last_dfback.reset();
    }
    return y;
  }

  void store(const YReference& data) {
    std::lock_guard<std::mutex> lock(mu);
    y = data;
  }

  // Y5 hands a back transform to exactly one matching effective density.
  void handoff(const std::shared_ptr<const DFFullDist>& fullks,
               const std::shared_ptr<const DFHalfDist>& dfback) {
    std::lock_guard<std::mutex> lock(mu);
    last_fullks = fullks;
    last_dfback = dfback;
  }

  std::shared_ptr<const DFHalfDist> take(const std::shared_ptr<const DFFullDist>& fullks) {
    std::lock_guard<std::mutex> lock(mu);
    if (!same_owner(last_fullks, fullks)) return nullptr;
    last_fullks.reset();
    return std::move(last_dfback);
  }

 private:
  template<typename T>
  static bool same_owner(const std::weak_ptr<T>& a, const std::shared_ptr<T>& b) {
    return b && a.lock() == b && !a.owner_before(b) && !b.owner_before(a);
  }
  std::weak_ptr<const Reference> active_ref;
  std::shared_ptr<const Matrix> active_fock;
  std::weak_ptr<const Matrix> coeff_key;
  std::weak_ptr<const Reference> ref_key;
  std::weak_ptr<const Geometry> geom_key;
  std::weak_ptr<const DFFullDist> last_fullks;
  std::shared_ptr<const DFHalfDist> last_dfback;
};

std::shared_ptr<TargetCache> find(const DFHalfDist* halfj_key);

} } // namespace bagel::caspt2grad_cache
