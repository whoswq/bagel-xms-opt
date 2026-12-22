// SPDX-License-Identifier: GPL-3.0-or-later
// Link against a BAGEL build using its native Rys integrals.
#include <src/integral/rys/gradbatch.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
using Shell = std::shared_ptr<const bagel::Shell>;
using Quartet = std::array<Shell, 4>;

Shell basis(bool spherical, int l, int center) {
  const std::array<double, 3> xyz = {{0.31*center, 0.24-0.09*center*center, -0.15*center}};
  return std::make_shared<bagel::Shell>(spherical, xyz, l, std::vector<double>{0.8, 1.7},
      std::vector<std::vector<double>>{{0.9, -0.12}, {0.0, 0.8}},
      std::vector<std::pair<int, int>>{{0, 2}, {1, 2}});
}

double check(const Quartet& shells, const std::shared_ptr<bagel::StackMem>& stack) {
  // A unit s function with exponent zero is exactly the dummy function.
  // Marking it as an ordinary shell forces the four-center transform.
  Quartet full = shells;
  size_t size = 1;
  for (auto& s : full) {
    if (s->dummy())
      s = std::make_shared<bagel::Shell>(s->spherical(), s->position(), 0,
          std::vector<double>{0.0}, std::vector<std::vector<double>>{{1.0}},
          std::vector<std::pair<int, int>>{{0, 1}});
    size *= s->nbasis();
  }
  bagel::GradBatch ref(full, 0., 0., true, stack);
  ref.compute();
  bagel::GradBatch test(shells, 0., 0., true, stack);
  test.compute();
  long double aa = 0., bb = 0., diff = 0.;
  for (int coord = 0; coord < 12; ++coord)
    for (size_t i = 0; i < size; ++i) {
      const long double a = ref.data(coord)[i], b = test.data(coord)[i];
      aa += a*a;
      bb += b*b;
      diff += (a-b)*(a-b);
    }
  const double error = std::sqrt(diff / std::max({1.L, aa, bb}));
  if (!std::isfinite(error) || !(aa > 0.) || error > 1e-11) {
    std::cerr << "spherical=" << shells.front()->spherical() << " angular=";
    for (const auto& s : shells) std::cerr << (s->dummy() ? -1 : s->angular_number()) << ' ';
    std::cerr << "error=" << error << '\n';
    throw std::runtime_error("Rys derivative comparison failed");
  }
  return error;
}
} // namespace

int main() try {
  auto stack = std::make_shared<bagel::StackMem>();
  double worst = 0.;
  int count = 0;
  for (bool spherical : {false, true}) {
    const auto dummy = std::make_shared<bagel::Shell>(spherical);
    for (int a = 0; a <= 6; ++a)
      for (int c = 0; c <= 6; ++c) {
        const auto aux = basis(spherical, a, 1);
        const auto left = basis(spherical, c, 2);
        for (const auto& q : {Quartet{aux, dummy, left, dummy}, Quartet{dummy, aux, left, dummy},
                              Quartet{aux, dummy, dummy, left}, Quartet{dummy, aux, dummy, left}}) {
          worst = std::max(worst, check(q, stack));
          ++count;
        }
        for (int d = 0; d <= 6; ++d) {
          const auto right = basis(spherical, d, 3);
          for (const auto& q : {Quartet{dummy, aux, left, right}, Quartet{aux, dummy, left, right},
                                Quartet{left, right, dummy, aux}, Quartet{left, right, aux, dummy}}) {
            worst = std::max(worst, check(q, stack));
            ++count;
          }
        }
      }
  }
  std::cout << "Rys derivative blocks=" << count << " max_norm_error=" << worst << '\n';
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
