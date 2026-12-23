// Main driver for the modular C++20 SeQuant/SMITH3 v2 DAG compiler (sequant_smith_opt_v2).

#include "v2_canonical.hpp"
#include "v2_cost.hpp"
#include "v2_emitter.hpp"
#include "v2_import.hpp"
#include "v2_ir.hpp"
#include "v2_planner.hpp"
#include "v2_rewrite.hpp"
#include "v2_schedule.hpp"
#include "v2_verify.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  std::string v2_dir = ".";
  std::string gen_dir = "../../src/smith/caspt2/generated_v2";
  bool check_criteria = false;
  std::string gpu_profile;
  std::vector<std::string> queues;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--check-criteria") check_criteria = true;
    else if (arg == "--gpu-profile") {
      if (++i == argc) { std::cerr << "Missing GPU profile path\n"; return 2; }
      gpu_profile=argv[i];
    }
    else if (arg == "--v2-dir" && i + 1 < argc) v2_dir = argv[++i];
    else if (arg == "--gen-dir" && i + 1 < argc) gen_dir = argv[++i];
    else queues.push_back(arg);
  }

  if (queues.empty()) {
    queues = {
        "caspt2_residualq",
        "casa_residualq",
        "mscaspt2_densityq",
        "mscaspt2_deciq",
        "mrci_residualq",
        "caspt2_sourceq",
        "caspt2_normq",
    };
  }

  smith_v2::CostHardwareProfile hw;
  if (!gpu_profile.empty()) {
    try {
      std::ifstream file(gpu_profile);
      const auto cfg=nlohmann::json::parse(file);
      auto extent=[&](const char* key,int lower) {
        if (!cfg.at(key).is_number_integer()) throw std::invalid_argument(key);
        auto n=cfg.at(key).get<long long>();
        if (n<lower || n>INT_MAX) throw std::invalid_argument(key);
        return int(n);
      };
      hw.n_closed=extent("n_closed",0);
      hw.n_active=extent("n_active",1);
      hw.n_virt=extent("n_virt",1);
      hw.tile_size=extent("tile_size",1);
      hw.device.sm=extent("sm",1);
      if (cfg.contains("l2_bytes")) hw.device.l2_bytes=extent("l2_bytes",1);
      hw.device.gb_s=cfg.at("copy_GBs");
      hw.device.fp64_gflops=cfg.at("fp64_GFLOPs");
      hw.device.int8_gops=cfg.at("int8_GOPs");
      hw.device.launch_us=cfg.at("launch_us");
      hw.link_gbs=cfg.at("link_GBs");
      hw.m_budget_bytes=cfg.at("available_bytes");
      const std::string mode=cfg.at("precision");
      if (mode!="fp64" && mode!="fast" && mode!="accurate")
        throw std::invalid_argument("precision");
      hw.moduli=mode=="fp64" ? 0 : (mode=="fast" ? 14 : 20);
      if (!hw.gpu() || !(hw.device.int8_gops>=0.) || !(hw.link_gbs>0.) ||
          !(hw.m_budget_bytes>=8. && hw.m_budget_bytes<double(SIZE_MAX)))
        throw std::invalid_argument("GPU calibration or workspace");
      hw.use_disk_scratch=false;
      // Charge device traffic even for an L2-sized slab unless a cache
      // bandwidth measurement is available. Bound two panels and a
      // private output by the same device working set.
      const double working=hw.device.l2_bytes ?
          std::min(hw.m_budget_bytes,double(hw.device.l2_bytes)) : hw.m_budget_bytes;
      hw.stream_slab_budget_bytes=hw.stream_private_budget_bytes=working/3.;
      std::cout<<"GPU model, "<<mode<<", "<<hw.device.sm<<" SMs, "<<hw.m_budget_bytes<<" bytes available\n";
    } catch (const std::exception& ex) {
      std::cerr<<"Invalid GPU profile: "<<ex.what()<<"\n";
      return 2;
    }
  }
  bool all_ok = true;

  for (const auto& q : queues) {
    std::string dag_path = v2_dir + "/dags/" + q + "_dag_v2.json";
    std::string plan_path = v2_dir + "/plans/" + q + "_v2_plan.json";

    auto raw_diag = smith_v2::import_dag_json(dag_path, /*diag_fock_mode=*/true);
    auto opt_diag = raw_diag;
    smith_v2::run_rewrites(opt_diag);
    auto diag_plan = smith_v2::plan_queue(opt_diag, hw);

    auto raw_gen = smith_v2::import_dag_json(dag_path, /*diag_fock_mode=*/false);
    auto opt_gen = raw_gen;
    smith_v2::run_rewrites(opt_gen);
    auto gen_plan = smith_v2::plan_queue(opt_gen, hw);

    smith_v2::write_plan_json(plan_path, diag_plan, gen_plan);
    smith_v2::emit_cpp11_headers(gen_dir, opt_diag, diag_plan, opt_gen, gen_plan);

    std::cout << "=== " << q << " ===\n"
              << "  diag: temps=" << diag_plan.temps.size()
              << " peak_MB=" << (diag_plan.peak_live_bytes / (1024.0 * 1024.0))
              << " steps=" << diag_plan.steps.size()
              << " pred_ms=" << diag_plan.total_predicted_ms
              << " pair_proved=" << diag_plan.any_pair_exchange_proved << "\n"
              << "  gen : temps=" << gen_plan.temps.size()
              << " peak_MB=" << (gen_plan.peak_live_bytes / (1024.0 * 1024.0))
              << " steps=" << gen_plan.steps.size()
              << " pred_ms=" << gen_plan.total_predicted_ms << "\n";

    if (check_criteria) {
      auto criteria = smith_v2::verify_queue_criteria(raw_diag, opt_diag, diag_plan, gen_plan, hw);
      for (const auto& c : criteria) {
        std::cout << "  [C" << c.id << " " << (c.passed ? "PASS" : "FAIL") << "] "
                  << c.name << ": " << c.detail << "\n";
        if (!c.passed) all_ok = false;
      }
    }
  }

  // C10: Check ZERO thread_local AutoWorkspace in generated_v2/*.h
  std::regex bad_tl("thread_local.*AutoWorkspace");
  int c10_hits = 0;
  for (const auto& entry : std::filesystem::directory_iterator(gen_dir)) {
    if (entry.path().extension() != ".h") continue;
    std::ifstream ifs(entry.path());
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (std::regex_search(txt, bad_tl)) {
      std::cerr << "[C10 FAIL] Found forbidden thread_local AutoWorkspace in " << entry.path() << "\n";
      c10_hits++;
      all_ok = false;
    }
  }
  if (check_criteria) {
    std::cout << "  [C10 " << (c10_hits == 0 ? "PASS" : "FAIL")
              << "] Zero thread_local AutoWorkspace in generated_v2/*.h (hits=" << c10_hits << ")\n";
  }

  return all_ok ? 0 : 1;
}
