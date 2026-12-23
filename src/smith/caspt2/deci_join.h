// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/smith/caspt2/deci_schedule.h>
#include <src/smith/caspt2/generated_v2/auto_v2_mscaspt2_deciq.h>
#include <src/smith/caspt2/generated_v2/auto_v2_mscaspt2_deci2q.h>
#include <src/smith/caspt2/smith_dag_opt.h>

namespace bagel { namespace SMITH { namespace v2_rt {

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
