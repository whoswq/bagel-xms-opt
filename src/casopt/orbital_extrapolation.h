// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

namespace bagel {
namespace casopt {

// Let s(x) be the uncoupled AH correction after converging the CI at x.
// In a local orbital frame, J = I + ds/dx propagates a small correction
// to the next one. Estimate J on the span of recent accepted steps p:
//
//     J p_i = p_i + s(x_{i+1}) - s(x_i).
//
// A finite sum s + Js + ... accelerates slow relaxation without solving
// for a stationary point of a possibly indefinite linearization. The
// enclosing trust-region solver always re-evaluates the actual CI energy.
template<class Vector>
class OrbitalExtrapolation {
  using Ptr = std::shared_ptr<Vector>;
  struct Frame { Ptr raw, step; };
  struct Column { Ptr q, jq; };
  std::vector<Frame> history{};
  double indefinite_energy = 0.;
  bool indefinite = false;
  bool saw_negative = false;

  // Modified Gram-Schmidt, newest first. Apply the same transformation
  // to Jp. Reject nearly dependent directions and poorly resolved images.
  std::vector<Column> columns() const {
    std::vector<Column> basis;
    for (int i = int(history.size())-2; i >= 0; --i) {
      auto q = history[i].step->copy();
      auto jq = q->copy();
      jq->ax_plus_y(1., *history[i+1].raw);
      jq->ax_plus_y(-1., *history[i].raw);
      const double length = q->norm();
      for (const auto& b : basis) {
        const double h = b.q->dot_product(*q);
        q->ax_plus_y(-h, *b.q);
        jq->ax_plus_y(-h, *b.jq);
      }
      const double diag = q->norm();
      if (!(diag > .01*length && jq->norm() < 1.5*diag)) continue;
      q->scale(1./diag);
      jq->scale(1./diag);
      basis.push_back({q,jq});
    }
    return basis;
  }

public:
  double applied = 1.;
  bool disabled = false;

  void reset() {
    history.clear();
    applied = 1.;
  }
  void negative_curvature(double energy) {
    reset();
    indefinite = saw_negative = true;
    indefinite_energy = energy;
  }
  template<class Transport>
  int advance(Transport transport, const Vector& grad, double rms, double tolerance,
              double energy, double radius, std::shared_ptr<const Vector>& step, double& model) {
    applied = 1.;
    const double norm = step->norm();
    const double slope = grad.dot_product(*step);
    const double limit = std::min(.08, .5*radius);
    if (!(norm > 0. && norm < limit && slope < 0. && std::isfinite(slope))) {
      reset();
      return 1;
    }
    if (history.size() == 5) history.erase(history.begin());
    for (auto& x : history) {
      transport(*x.raw);
      transport(*x.step);
    }
    history.push_back({step->copy(), step->copy()});
    if (history.size() < 3) return 1;
    const auto& last = history[history.size()-2];
    const double old = last.raw->norm();
    const double cosine = last.raw->dot_product(*step)/(old*norm);
    const double r = 1. + (cosine*norm - old)/last.step->norm();
    if (!(cosine > .9 && r > .3 && r < 1.5)) return 1;

    // Near a known negative mode, only accelerate growth in the original
    // direction of descent. Avoid extrapolating a decaying saddle transient.
    if (indefinite && energy < indefinite_energy - 1.e-4) indefinite = false;
    if (indefinite && !(r > 1.02 && cosine > .98)) return 1;

    const auto basis = indefinite ? std::vector<Column>{} : columns();
    // A stable contracting mode can take a longer step. After encountering
    // a saddle, retain the more conservative cancellation bound even after
    // leaving the indefinite region. Slow modes can approach the stopping
    // tolerance more closely, but must still be verified by the next CI.
    const bool steady = !saw_negative && cosine > .998 && r < .85;
    const bool slow = !indefinite && cosine > .95 && r > .8 && r < 1.;
    const double retained = steady ? .125 : .2;
    const double floor = (slow ? 1. : steady ? 2. : 3.)*tolerance;
    const int maximum = cosine > .998 ? 12 : slow && cosine > .98 ? 8 : 5;
    int span = 1;
    auto trial = step->copy();
    auto term = step->copy();
    for (; span < maximum; ++span) {
      auto next = step->clone();
      if (indefinite) next->ax_plus_y(r,*term);
      else for (const auto& b : basis)
        next->ax_plus_y(term->dot_product(*b.q), *b.jq);
      // Avoid nearly complete cancellation when the local curvature changes.
      const double size = next->norm();
      if (!(next->dot_product(*step) > 0. && size < 1.5*term->norm() &&
            size*r > retained*norm && size*r*rms > floor*norm)) break;
      auto sum = trial->copy();
      sum->ax_plus_y(1., *next);
      const double length = sum->norm();
      const double predicted = grad.dot_product(*sum);
      if (!(length > norm && length < limit && length <= 8.*norm &&
            sum->dot_product(*step) > .9*length*norm &&
            predicted < slope && std::isfinite(predicted))) break;
      trial = sum;
      term = next;
    }
    if (span > 1) {
      applied = trial->norm()/norm;
      history.back().step = trial->copy();
      step = trial;
      // Estimate the decrease from a linear slope tending to zero.
      // Trust decisions also check the actual energy after the CI solve.
      model = .5 * grad.dot_product(*step);
    }
    return span;
  }
};
} // namespace casopt
} // namespace bagel
