// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/smith/caspt2/deci_schedule.h>
#include <src/smith/caspt2/generated_v2/auto_v2_mscaspt2_deciq.h>
#include <src/smith/caspt2/generated_v2/auto_v2_mscaspt2_deci2q.h>
#include <src/smith/caspt2/smith_dag_opt.h>

namespace bagel { namespace SMITH { namespace v2_rt {

constexpr size_t ci_result_limit=256ull*1024*1024;

// In a CI worker the flat result is consumed before the next state.
// During commit the device readback and the five private output vectors
// coexist. Charge both to the shared CI result cap, and leave the rest of
// the worker's two-amplitude allowance for density scratch and fallback.
inline int ci_density_teams(const smith_opt::SmithOptConfig& cfg, size_t amplitude,
                            size_t density, size_t one_result) {
  if (!cfg.state_memory_auto || cfg.state_memory_mb_set || cfg.density_state_memory_mb_set ||
      cfg.deci_state_memory_mb_set || cfg.memory_residency_mb_set || cfg.gpu_device_mib ||
      cfg.state_teams || cfg.state_inner_threads || cfg.state_parallel!="auto" || cfg.state_check ||
      cfg.gpu_verify || cfg.fast_density_deci_check) return 0;
  if (!one_result || one_result>ci_result_limit/2 || one_result>amplitude/2 ||
      amplitude>size_t(INT_MAX/2)*sizeof(double) || density>2*(amplitude-one_result)) return 0;
  return int(ci_result_limit/(2*one_result));
}

// Bind only the external slots. Neither the intermediate tensors nor
// output SMITH windows are needed for the flat adjoint consumer.
inline bool joined_deci(gpu::deci::Batch& batch, double mix, double e0,
    const std::array<std::shared_ptr<const IndexRange>,3>& ranges,
    const std::shared_ptr<Tensor>& t, const std::shared_ptr<Tensor>& l,
    const std::shared_ptr<Tensor>& fock, const std::shared_ptr<const std::vector<double>>& eig,
    std::array<std::vector<double>,5>& result,
    const std::map<int,v2_gen::deci_device::Share>& links) {
  const auto main_table=v2_gen::mscaspt2_deciq_diag::table();
  const auto shift_table=v2_gen::mscaspt2_deci2q_diag::table();
  ExecState main(main_table), shift(shift_table);
  for (ExecState* st : {&main,&shift}) {
    st->pindex=ranges;
    st->eig=eig;
    st->e0=e0;
    for (int i=st->table.first_ext;i<st->table.first_temp;++i) {
      const std::string name=st->table.tensor_names[i];
      if (name!="t2" && name!="l2" && name!="f1") return false;
      st->slots[i]=name=="t2" ? t : name=="l2" ? l : fock;
      st->slot_bases[i]=st->slots[i]->storage_window().local_data();
    }
  }
  return DeciSchedule().join(main,shift,batch,mix,result,links);
}

} } }
