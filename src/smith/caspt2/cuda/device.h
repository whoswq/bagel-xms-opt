// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <atomic>

namespace bagel { namespace gpu {
// Like the SMITH options, this selection is shared with all state teams
// for the duration of a synchronous SMITH call. CUDA itself is per-thread.
class Caspt2Device {
  int previous_;
  bool old_residual_;
  int old_ozaki_, old_moduli_;
  bool old_df_;
  static std::atomic<int>& ozaki_selection() {
    static std::atomic<int> mode{0};
    return mode;
  }
  static std::atomic<int>& modulus_count() {
    static std::atomic<int> count{18};
    return count;
  }
  static std::atomic<bool>& df_selection() {
    static std::atomic<bool> enabled{false};
    return enabled;
  }
  static std::atomic<bool>& residual_selection() {
    static std::atomic<bool> enabled{false};
    return enabled;
  }
  static std::atomic<int>& selection() {
    static std::atomic<int> id{0};
    return id;
  }
public:
  explicit Caspt2Device(int id, bool residual = false, bool df = false, int ozaki = 0, int moduli = 18)
    : previous_(selection().exchange(id)), old_residual_(residual_selection().exchange(residual)),
      old_ozaki_(ozaki_selection().exchange(ozaki)), old_moduli_(modulus_count().exchange(moduli)),
      old_df_(df_selection().exchange(df)) {}
  ~Caspt2Device() {
    selection().store(previous_);
    residual_selection().store(old_residual_);
    ozaki_selection().store(old_ozaki_);
    modulus_count().store(old_moduli_);
    df_selection().store(old_df_);
  }
  Caspt2Device(const Caspt2Device&) = delete;
  Caspt2Device& operator=(const Caspt2Device&) = delete;
  static bool residual() { return residual_selection().load(); }
  static int ozaki() { return ozaki_selection().load(); }
  static int moduli() { return modulus_count().load(); }
  static bool df() { return df_selection().load(); }
  static int current() { return selection().load(); }
};
} }
