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
  for (const char* input : {R"([{"title":"molecule","gpu":{"enabled":true,"precision":"FP64"}},{"title":"rohf"}])",
                            R"([{"title":"molecule","gpu":{"enabled":true,"precision":"fp64"}},{"title":"UHF"}])"}) {
    auto open = job(input);
    const auto options = (*open->begin())->get_child("gpu");
    assert(options->get<std::string>("precision") == "fp64");
#if defined(BAGEL_HAS_GEMMUL8) && defined(BAGEL_HAS_CUSOLVER)
    assert(options->get<bool>("pipeline") && options->get<bool>("resident_scf"));
#else
    assert(!options->get<bool>("pipeline", false) && !options->get<bool>("resident_scf", false));
#endif
  }
  auto disabled = job(R"([{"title":"molecule","gpu":{"enabled":true}},
                            {"title":"casscf","casscf_opt":{"enabled":false}}])");
  assert(!(*disabled->rbegin())->get<bool>("casscf_opt.gpu.enabled"));
  auto phased = job(R"([{"title":"molecule","gpu":{"enabled":true}},
                        {"title":"forces","method":[{"title":"caspt2","smith":{"smith_opt":{}}}]}])");
  auto method = *(*phased->rbegin())->get_child("method")->begin();
  assert((*phased->begin())->get<std::string>("gpu.precision") == "fast");
  assert(method->get<std::string>("casscf_opt.gpu.precision") == "fast");
  assert(method->get<std::string>("smith.smith_opt.precision") == "fast");
  auto full = job(R"([{"title":"molecule","gpu":{"enabled":true,"precision":"fp64","device":1}},
                      {"title":"forces","method":[{"title":"caspt2",
                        "casscf_opt":{"gpu":{"memory_fraction":0.65}},
                        "smith_opt":{"gpu_rdm":false,"device":2},
                        "smith":{"smith_opt":{"gpu_rdm":true}}}]}])");
  assert((*full->begin())->get<std::string>("gpu.precision") == "fp64");
  auto cas = *(*full->rbegin())->get_child("method")->begin();
  assert(cas->get<bool>("casscf_opt.gpu.enabled"));
  assert(cas->get<bool>("casscf_opt.gpu.response"));
  assert(cas->get<int>("casscf_opt.gpu.device") == 1);
  assert(cas->get<double>("casscf_opt.gpu.memory_fraction") == .65);
  assert(cas->get<std::string>("casscf_opt.gpu.precision") == "fp64");
  assert(cas->get<bool>("smith_opt.gpu_rdm"));
  assert(cas->get<std::string>("smith_opt.precision") == "fp64");
  assert(cas->get<std::string>("smith.smith_opt.precision") == "fp64");
  assert(!cas->get<bool>("smith.smith_opt.reuse_df"));
  auto module = job(R"([{"title":"molecule","gpu":{"enabled":true,"precision":"accurate"}},
                        {"title":"casscf","casscf_opt":{"gpu":{"precision":"accurate"}}},
                        {"title":"nevpt2"}])");
  assert((*(++module->begin()))->get<std::string>("casscf_opt.gpu.precision") == "accurate");
  assert((*module->rbegin())->get<std::string>("nevpt2_opt.precision") == "accurate");
  assert((*module->rbegin())->get<bool>("nevpt2_opt.reuse_df"));
  auto ref = job(R"([{"title":"load_ref"},
                     {"title":"casscf","casscf_opt":{"gpu":{"enabled":true,"precision":"accurate"}}},
                     {"title":"nevpt2","nevpt2_opt":{"precision":"fp64","reuse_df":true}}])");
  auto producer = *(++ref->begin());
  assert(producer->get<bool>("casscf_opt.enabled"));
  assert(producer->get<std::string>("casscf_opt.gpu.precision") == "accurate");
  assert((*ref->rbegin())->get<std::string>("nevpt2_opt.precision") == "fp64");
  assert(!(*ref->rbegin())->get<bool>("nevpt2_opt.reuse_df"));
  auto independent = job(R"([{"title":"molecule","gpu":{"enabled":true,"precision":"fp64"}},
                             {"title":"molecule"},{"title":"smith","smith_opt":{"precision":"accurate"}}])");
  assert((*independent->rbegin())->get<std::string>("smith_opt.precision") == "accurate");
  for (const char* bad : {R"([{"title":"molecule","gpu":{"enabled":"bad"}}])",
                          R"([{"title":"casscf","casscf_opt":{"gpu":{"precision":"fp32"}}}])",
                          R"([{"title":"molecule","gpu":{"enabled":true,"precision":"accurate"}},
                              {"title":"casscf","casscf_opt":{"gpu":{"precision":"fast"}}}])",
                          R"([{"title":"molecule","gpu":{"enabled":true,"precision":"fp64"}},
                              {"title":"forces","method":[{"title":"caspt2","smith":{
                                  "smith_opt":{"precision":"accurate"}}}]}])",
                          R"([{"title":"molecule","gpu":{"enabled":true,"precision":"fast"}},
                              {"title":"caspt2","smith_opt":{"precision":"fp64"},
                               "smith":{"smith_opt":{"precision":"fast"}}}])",
                          R"([{"title":"caspt2","smith_opt":{"precision":"accurate"},
                               "smith":{"smith_opt":{"precision":"fast"}}}])",
                          R"([{"title":"molecule","gpu":{"enabled":true,"precision":"fast"}},
                              {"title":"smith","smith_opt":{"precision":"accurate"}}])",
                          R"([{"title":"molecule","gpu":{"enabled":true,"precision":"fast"}},
                              {"title":"nevpt2","nevpt2_opt":{"precision":"fp64"}}])",
                          R"([{"title":"forces","method":[{"title":"casscf","_gpu":{}}]}])"}) {
    bool caught = false;
    try { job(bad); } catch (const std::exception&) { caught = true; }
    assert(caught);
  }
}
