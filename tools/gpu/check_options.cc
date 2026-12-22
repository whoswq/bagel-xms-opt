// SPDX-License-Identifier: GPL-3.0-or-later
// Link against the same BAGEL library and configuration as the executable.
#include <src/util/cuda/options.h>
#include <src/util/cuda/resources.h>
#include <cassert>
#include <sstream>
using namespace bagel;

static std::shared_ptr<const PTree> job(const char* json) {
  std::stringstream stream(json);
  return gpu::resolve_blocks(PTree(stream));
}

int main() {
  const gpu::MemoryBudget budget{800,1000};
  assert(budget.available(.5, 300, 100) == 200);
  assert(budget.available(1., 200, 300) == 0);
  assert(budget.remaining(.9, 200) == 700);
  assert(budget.remaining(1., 200, 150) == 0);
  assert(budget.remaining(1., 200, 800) == 600);
  auto cpu = job(R"([{"title":"molecule"},{"title":"casscf"}])");
  assert(!(*cpu->rbegin())->get_child_optional("casscf_opt"));
  auto disabled = job(R"([{"title":"molecule","gpu":{"enabled":true}},
                            {"title":"casscf","casscf_opt":{"enabled":false}}])");
  assert(!(*disabled->rbegin())->get<bool>("casscf_opt.gpu.enabled"));
  auto full = job(R"([{"title":"molecule","gpu":{"enabled":true,"precision":"fp64",
                        "device":1,"ozaki2":true,"adaptive_scf":true,"trial_fp32":true}},
                      {"title":"forces","method":[{"title":"caspt2",
                        "casscf_opt":{"gpu":{"memory_fraction":0.65}},
                        "smith_opt":{"gpu_rdm":false,"device":2,"ozaki":"check"},
                        "smith":{"smith_opt":{"gpu_rdm":true}}}]}])");
  assert(!(*full->begin())->get<bool>("gpu.ozaki2"));
  auto cas = *(*full->rbegin())->get_child("method")->begin();
  assert(cas->get<bool>("casscf_opt.gpu.enabled"));
  assert(cas->get<bool>("casscf_opt.gpu.response"));
  assert(cas->get<int>("casscf_opt.gpu.device") == 1);
  assert(cas->get<double>("casscf_opt.gpu.memory_fraction") == .65);
  assert(!cas->get<bool>("casscf_opt.gpu.trial_fp32"));
  assert(cas->get<bool>("smith_opt.gpu_rdm"));
  assert(cas->get<std::string>("smith.smith_opt.ozaki") == "off");
  assert(!cas->get<bool>("smith.smith_opt.reuse_df"));
  auto ref = job(R"([{"title":"load_ref"},{"title":"casscf","casscf_opt":{"gpu":{"enabled":true}}}])");
  assert((*ref->rbegin())->get<bool>("casscf_opt.enabled"));
  auto module = job(R"([{"title":"molecule","gpu":{"enabled":true,"ozaki2":true}},
                        {"title":"casscf","casscf_opt":{"gpu":{"precision":"fp64"}}},
                        {"title":"nevpt2","nevpt2_opt":{"precision":"fp64"}}])");
  assert((*module->begin())->get<bool>("gpu.ozaki2"));
  assert(!(*(++module->begin()))->get<bool>("casscf_opt.gpu.ozaki2"));
  assert((*module->rbegin())->get<std::string>("nevpt2_opt.ozaki") == "off");
  for (const char* bad : {R"([{"title":"molecule","gpu":{"enabled":"bad"}}])",
                          R"([{"title":"casscf","casscf_opt":{"gpu":{"precision":"fp32"}}}])",
                          R"([{"title":"forces","method":[{"title":"casscf","_gpu":{}}]}])"}) {
    bool caught = false;
    try { job(bad); } catch (const std::exception&) { caught = true; }
    assert(caught);
  }
}
