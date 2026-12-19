// SPDX-License-Identifier: GPL-3.0-or-later
// Exercise the single-rank deferred host DF independently of any downstream method.
#include <src/global.h>
#include <src/df/deferred_df.h>
#include <src/df/cuda/df_jk.h>

using namespace bagel;

template<class MatrixLike>
void compare(const char* name, const MatrixLike& a, const MatrixLike& b) {
  if (a.size() != b.size() || !a.size()) throw std::logic_error("Invalid DF size");
  gpu::Norms norms;
  for (size_t i = 0; i < a.size(); ++i) norms.add(a.data()[i], b.data()[i]);
  norms.report(name);
}

template<class Action>
void expect_inactive(Action action) {
  try { action(); }
  catch (const std::logic_error&) { return; }
  throw std::logic_error("Deferred DF remained active after failure or completion");
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  static_variables();
  auto blocks = PTree(std::string(argv[1])).get_child("bagel");
  auto molecule = *blocks->begin();
  auto ref = std::make_shared<Geometry>(molecule);
  auto geom = std::make_shared<Geometry>(molecule, Geometry::DFSetup::Defer, 0);
  if (!ref->df() || geom->df()) throw std::logic_error("Invalid initial DF state");

  {
    DeferredDF cancelled(*geom);
    struct Interrupted {};
    try {
      cancelled.run([] { throw Interrupted{}; });
      throw std::logic_error("Lost the primary thread exception");
    } catch (const Interrupted&) {}
    expect_inactive([&] { cancelled.finish(); });
    if (geom->df()) throw std::logic_error("Published a cancelled tensor");
  }

  DeferredDF pending(*geom);
  compare("metric_inverse_half", *ref->df()->data2(), *pending.metric());
  int calls = 0;
  pending.run([&] { ++calls; });
  pending.run([&] { ++calls; });
  if (calls != 2 || geom->df()) throw std::logic_error("Invalid deferred DF scheduling");
  pending.finish();
  if (!geom->df()) throw std::logic_error("Missing completed DF");
  compare("3c", *ref->df()->block(0), *geom->df()->block(0));
  expect_inactive([&] { pending.finish(); });
  expect_inactive([&] { pending.metric(); });
}
