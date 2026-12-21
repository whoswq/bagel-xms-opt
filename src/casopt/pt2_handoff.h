// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/casopt/df_store.h>
#include <src/util/string_util.h>

namespace bagel { namespace casopt {

// Only a direct, single consume is valid. The stack owner in run_bagel
// bounds the lifetime even on exceptions or in a nested calculation.
inline bool accepts_packed(const PTree& block) {
  if (to_lower(block.get<std::string>("title",""))=="smith")
    return to_lower(block.get<std::string>("method","caspt2"))=="caspt2" &&
        block.get<bool>("smith_opt.enabled",true) && block.get<bool>("smith_opt.reuse_df",false) &&
        block.get<bool>("smith_opt.local_rma",true) && !block.get<bool>("_grad",false) &&
        block.get<int>("smith_opt.gpu_device_mib",0)==0 &&
        block.get<std::string>("aux_basis","").empty() && block.get<std::string>("external_rdm","").empty();
  const auto backend=to_lower(block.get<std::string>("nevpt2_opt.backend","reference"));
  return to_lower(block.get<std::string>("title",""))=="nevpt2" &&
      block.get<bool>("nevpt2_opt.reuse_df",false) &&
      (backend=="projected" || backend=="cuda" || backend=="blocked") &&
      block.get<std::string>("aux_basis","").empty() &&
      block.get<int>("nevpt2_opt.device_mib",0)==0;
}

struct PT2Handoff {
  PackedWhitenedDF packed;
  static PT2Handoff*& current() {
    static thread_local PT2Handoff* slot=nullptr;
    return slot;
  }
  PT2Handoff() : previous(current()) { current()=this; }
  ~PT2Handoff() { current()=previous; }
  PT2Handoff(const PT2Handoff&)=delete;
  PT2Handoff& operator=(const PT2Handoff&)=delete;
 private:
  PT2Handoff* previous;
};

} }
