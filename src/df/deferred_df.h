// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/wfn/geometry.h>
#include <src/integral/rys/eribatch.h>
#include <src/integral/libint/libint.h>
#include <src/util/parallel/thread_budget.h>
#include <src/util/timer.h>
#include <atomic>
#include <functional>
#include <sstream>

namespace bagel {

namespace detail {
#ifdef LIBINT_INTERFACE
using LocalFit = DFDist_ints<Libint>;
#else
using LocalFit = DFDist_ints<ERIBatch>;
#endif
class PendingFit final : public LocalFit {
 public:
  using LocalFit::Tasks;
  PendingFit(const Geometry& geom, Tasks& tasks)
      : LocalFit(geom.nbasis(), geom.naux(), geom.atoms(), geom.aux_atoms(),
                 geom.overlap_thresh(), true, 0., false, nullptr, false, &tasks) {}
};
}

// On a single rank, spare threads may evaluate host integrals while the
// caller is busy. Only the two-center metric is readable before finish().
class DeferredDF final : private detail::PendingFit::Tasks {
  const Geometry& geom_;
  std::shared_ptr<detail::PendingFit> fit_;
  std::atomic<size_t> next{0};

 public:
  explicit DeferredDF(const Geometry& geom)
      : geom_(geom), fit_(std::make_shared<detail::PendingFit>(geom, static_cast<detail::PendingFit::Tasks&>(*this))) {}

  std::shared_ptr<const Matrix> metric() const {
    if (!fit_) throw std::logic_error("Deferred DF is no longer active");
    return fit_->data2();
  }

  // Each claimed range is complete at the team barrier. An empty primary
  // operation lets all threads drain the queue even if HF converged early.
  void run(const std::function<void()>& launch = {}) {
    if (!fit_) throw std::logic_error("Deferred DF is no longer active");
    try {
      run_team(launch);
    } catch (...) {
      // A claimed range may be incomplete. Never publish it on a retry.
      fit_.reset();
      throw;
    }
  }

  void finish() {
    if (geom_.df_) throw std::logic_error("Unexpected host DF replacement");
    const size_t completed = std::min(next.load(), task_.size());
    Timer timer;
    run();
    geom_.df_ = std::move(fit_);
    std::ostringstream line;
    line << "  CUDA_HOST_DF overlapped=" << completed << " tasks=" << task_.size()
         << " wait_s=" << timer.tick();
    std::cout << line.str() << std::endl;
  }

 private:
  void run_team(const std::function<void()>& launch) {
    if (next.load() >= task_.size()) {
      if (launch) launch();
      return;
    }
    thread_budget::ParallelExceptionSlot errors;
    std::atomic<bool> stop{false};
#ifdef _OPENMP
    const int nt = thread_budget::worker_threads();
#pragma omp parallel num_threads(nt)
#endif
    {
#ifdef _OPENMP
      const bool primary = omp_get_thread_num() == 0;
#else
      const bool primary = true;
#endif
      if (primary && launch) {
        errors.run(launch);
        stop.store(true);
      } else {
        LocalMklOne guard;
        while (!stop.load() && !errors.has_exception()) {
          const size_t first = next.fetch_add(chunck_);
          if (first >= task_.size()) break;
          errors.run([&] {
            const size_t last = std::min(task_.size(), first + chunck_);
            for (size_t i = first; i < last; ++i) task_[i].compute();
          });
        }
      }
    }
    errors.rethrow_if_any();
  }

};

}  // namespace bagel
