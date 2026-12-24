// SPDX-License-Identifier: GPL-3.0-or-later
// c++ -std=c++17 -O2 -pthread -I. tools/gpu/research/caspt2/check_gradient_cache.cc -o check_gradient_cache
#include <src/smith/caspt2/gradient_cache.h>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace {
using namespace bagel;
using namespace bagel::caspt2grad_cache;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

// The cache inspects pointer identity only. Aliasing shared_ptrs let us vary
// the address and owner independently without allocating any integral data.
// The typed pointers are never dereferenced.
using Slot = std::max_align_t;
template<class T>
std::shared_ptr<T> token(const std::shared_ptr<Slot>& owner = std::make_shared<Slot>(), Slot* address = nullptr) {
  return {owner, reinterpret_cast<T*>(address ? address : owner.get())};
}

YReference filled() {
  return {token<const DFFullDist>(), token<const DFFullDist>(), token<const Matrix>(),
          token<const Matrix>(), token<const Matrix>()};
}

void check_invalidation() {
  TargetCache cache;
  auto coeff = token<const Matrix>();
  auto ref = token<const Reference>();
  auto geom = token<const Geometry>();
  const auto full = token<const DFFullDist>();
  const auto context = token<CPCASSCFSharedContext>();
  cache.z_ctx = context;
  auto lookup = [&] { return cache.lookup(coeff, ref, geom); };
  auto miss = [&] {
    const auto y = lookup();
    require(!y.full && !y.fullo && !y.hmo && !y.fock_d0sa_mo && !y.rdm1_occ, "stale Y reference");
    require(!cache.qij && !cache.qijd2 && !cache.d0mo && !cache.cd0, "stale density intermediates");
    require(!cache.take(full), "stale back transform");
    require(cache.z_ctx == context, "Y invalidation discarded the shared Z context");
  };
  auto fill = [&] {
    auto y = filled();
    cache.store(y);
    cache.qij = token<const DFFullDist>();
    cache.qijd2 = token<const DFFullDist>();
    cache.d0mo = token<const Matrix>();
    cache.cd0 = token<const Vector_<double>>();
    const auto back = token<const DFHalfDist>();
    cache.handoff(full, back);
    auto snapshot = lookup();
    require(snapshot.ready() && snapshot.full == y.full && snapshot.fullo == y.fullo &&
            snapshot.hmo == y.hmo && snapshot.fock_d0sa_mo == y.fock_d0sa_mo &&
            snapshot.rdm1_occ == y.rdm1_occ, "Y cache miss");
    snapshot.full.reset();
    require(!snapshot.ready() && lookup().ready(), "Y snapshot aliases the cache entry");
    require(cache.qij && cache.qijd2 && cache.d0mo && cache.cd0, "cache hit discarded density intermediates");
    require(cache.take(full) == back, "Y hit discarded a pending back transform");
    cache.handoff(full, back);
  };

  miss();
  fill();
  std::weak_ptr<const Matrix> old_coeff = coeff;
  auto owner = std::make_shared<Slot>();
  coeff = token<const Matrix>(owner);
  require(old_coeff.expired(), "coefficient key retained");
  miss();
  fill();
  Slot alias{};
  coeff = token<const Matrix>(owner, &alias);
  miss();  // one owner, distinct addresses
  fill();
  coeff = token<const Matrix>(std::make_shared<Slot>(), &alias);
  miss();  // distinct live owners, one address
  fill();
  std::weak_ptr<const Reference> old_ref = ref;
  ref = token<const Reference>();
  require(old_ref.expired(), "reference key retained");
  miss();
  fill();
  std::weak_ptr<const Geometry> old_geom = geom;
  geom = token<const Geometry>();
  require(old_geom.expired(), "geometry key retained");
  miss();
}

void check_handoff() {
  TargetCache cache;
  Slot address{};
  auto full = token<const DFFullDist>(std::make_shared<Slot>(), &address);
  const auto other = token<const DFFullDist>(std::make_shared<Slot>(), &address);
  auto back = token<const DFHalfDist>();
  cache.handoff(full, back);
  require(!cache.take(nullptr) && !cache.take(other), "unrelated target consumed a back transform");
  require(cache.take(full) == back && !cache.take(full), "back transform must be consumed exactly once");

  cache.handoff(full, back);
  std::weak_ptr<const DFFullDist> old_full = full;
  std::weak_ptr<const DFHalfDist> old_back = back;
  back.reset();
  require(!old_back.expired(), "pending back transform released early");
  full.reset();
  require(old_full.expired() && !cache.take(other), "reused address matched an expired target");
  back = token<const DFHalfDist>();
  cache.handoff(other, back);
  require(old_back.expired(), "replaced back transform retained");

  std::shared_ptr<const DFHalfDist> first;
  std::thread consumer([&] { first = cache.take(other); });
  const auto second = cache.take(other);
  consumer.join();
  require((first == back && !second) || (!first && second == back), "concurrent take must have one winner");
}

void check_prefilled_fock() {
  std::weak_ptr<const Matrix> previous;
  {
    TargetCache cache;
    int builds = 0;
    auto build = [&] {
      ++builds;
      return token<const Matrix>();
    };
    bool hit = true;
    Slot address{};
    auto ref = token<const Reference>(std::make_shared<Slot>(), &address);
    previous = cache.averaged_fock(ref, build, hit);
    require(!hit && builds == 1 && !previous.expired(), "initial Fock construction");
    const auto coeff = token<const Matrix>();
    const auto geom = token<const Geometry>();
    cache.lookup(coeff, ref, geom);
    cache.store(filled());
    require(cache.lookup(coeff, ref, geom).ready(), "Y lookup after Fock prefill");
    require(cache.averaged_fock(ref, build, hit) == previous.lock() && hit && builds == 1,
            "first Y lookup discarded the prefilled Fock");
    auto other = token<const Reference>(std::make_shared<Slot>(), &address);
    auto replacement = cache.averaged_fock(other, build, hit);
    require(!hit && builds == 2 && previous.expired(), "Fock matched a different live owner");
    previous = replacement;
    replacement.reset();
    std::weak_ptr<const Reference> old_ref = other;
    other.reset();
    require(old_ref.expired(), "Fock cache retained its reference");
    replacement = cache.averaged_fock(ref, build, hit);
    require(!hit && builds == 3 && previous.expired(), "Fock reused after reference expiry");
    previous = replacement;
  }
  require(previous.expired(), "Fock outlived the cache");
}
} // namespace

int main() try {
  check_invalidation();
  check_handoff();
  check_prefilled_fock();
  std::cout << "Gradient cache lifetime and handoff checks passed\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
