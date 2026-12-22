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
  PendingFit(const Geometry& geom, Tasks& tasks, std::shared_ptr<Matrix> inverse)
      : LocalFit(geom.nbasis(), geom.naux(), geom.atoms(), geom.aux_atoms(),
                 geom.overlap_thresh(), true, 0., false, std::move(inverse), false, &tasks) {}
};
}

// On a single rank, spare threads may evaluate host integrals while the
// caller is busy. Only the two-center metric is readable before finish().
class DeferredDF final : private detail::PendingFit::Tasks {
  const Geometry& geom_;
  std::shared_ptr<detail::PendingFit> fit_;
  std::atomic<size_t> next{0};

 public:
  static void publish(const Geometry& geom, std::shared_ptr<DFDist> fit) {
    if (geom.df_ || !fit) throw std::logic_error("Invalid device DF handoff");
    geom.df_ = std::move(fit);
  }

  explicit DeferredDF(const Geometry& geom, std::shared_ptr<Matrix> inverse = nullptr)
      : geom_(geom), fit_(std::make_shared<detail::PendingFit>(geom, static_cast<detail::PendingFit::Tasks&>(*this), std::move(inverse))) {}

  std::shared_ptr<const Matrix> metric() const {
    if (!fit_) throw std::logic_error("Deferred DF is no longer active");
    return fit_->data2();
  }

  // Only before the first worker starts. Cancel the queue only after the
  // complete raw tensor has been copied, including its symmetric half.
  void try_import(const std::function<bool(double*)>& fill) {
    if (!fit_ || next.load() || task_.empty()) throw std::logic_error("Invalid deferred DF import");
    auto block = fit_->block(0);
    double* data = block->data();
    // Fault in the uninitialized DF storage on all workers. Otherwise the
    // first pageable device transfer serializes page allocation on one core.
    const size_t cols = size_t(geom_.nbasis()) * geom_.nbasis();
    const size_t q = geom_.naux();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(thread_budget::worker_threads())
#endif
    for (size_t i = 0; i < cols; ++i) std::fill_n(data + i * q, q, 0.);
    if (fill(data)) task_.clear();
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

  // A dual handoff takes the finished block without exposing an
  // intermediate geometry. The caller then publishes both owners once.
  std::shared_ptr<DFBlock> finish(bool take_block = false) {
    if (geom_.df_) throw std::logic_error("Unexpected host DF replacement");
    const size_t completed = std::min(next.load(), task_.size());
    Timer timer;
    run();
    auto fit = std::move(fit_);
    if (!take_block) geom_.df_ = fit;
    std::ostringstream line;
    line << "  CUDA_HOST_DF overlapped=" << completed << " tasks=" << task_.size()
         << " wait_s=" << timer.tick();
    std::cout << line.str() << std::endl;
    if (!take_block) return nullptr;
    if (fit->block().size()!=1) throw std::logic_error("Expected one host AO block");
    return fit->block(0);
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
