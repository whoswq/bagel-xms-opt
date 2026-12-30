// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/util/posthf.h>
#include <bagel_config.h>
#include <src/util/cuda/ozaki.h>
#include <src/util/input/input.h>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace bagel { namespace gpu {
namespace dispatch {

using Node = std::shared_ptr<PTree>;

inline void replace(PTree& tree, const std::string& key, Node value) {
  tree.erase(key);
  tree.add_child(key, value);
}

// Merge JSON objects recursively, replacing lists and scalars as a unit.
// PTree::add_child alone would append a shadowed, duplicate key.
inline Node merge(Node parent, Node overrides) {
  auto out = parent ? std::make_shared<PTree>(*parent) : std::make_shared<PTree>();
  if (overrides) for (auto& item : *overrides) {
    auto value = std::make_shared<PTree>(*item);
    if (item->size() && !(**item->begin()).key().empty())
      value = merge(out->get_child_optional(item->key()), value);
    replace(*out, item->key(), value);
  }
  return out;
}

template<class T>
inline T read(const PTree& node, const std::string& key, T fallback) {
  return node.get_child_optional(key) ? node.get<T>(key) : fallback;
}

template<class T>
inline void set_default(PTree& node, const std::string& key, const T& value) {
  if (!node.get_child_optional(key)) node.put(key, value);
}

inline std::string precision(const PTree& node, const std::string& fallback = "fast") {
  const auto mode = to_lower(read(node, "precision", fallback));
  ozaki::reject_overrides(node);
  (void)ozaki::Policy{mode};
  return mode;
}

inline void set_precision(PTree& opt, const Node& parent = nullptr) {
  const auto mode = precision(opt);
  if (parent && mode != precision(*parent))
    throw std::invalid_argument("A GPU job must use one precision profile for all stages");
  opt.put("precision", mode);
}

inline void rhf(PTree& block, PTree& opt) {
  set_precision(opt);
  const bool eligible = read(opt, "integrals", true) && !read(opt, "verify", false) &&
      block.get<std::string>("molden_file", "").empty();
  const auto storage = to_lower(opt.get<std::string>("df_storage", "auto"));
#if defined(BAGEL_HAS_GEMMUL8) && defined(BAGEL_HAS_CUSOLVER)
  if (eligible && (storage=="auto" || storage=="stream" || storage=="packed") &&
      !opt.get_child_optional("pipeline") && !opt.get_child_optional("resident_scf")) {
    opt.put("pipeline", true);
    opt.put("resident_scf", true);
  }
#else
  (void)eligible;
  (void)storage;
  if (read(opt, "pipeline", false)) {
    opt.put("pipeline", false);
    opt.put("resident_scf", false);
    std::cout << "GPU_FALLBACK stage=rhf reason=pipeline_unavailable backend=native" << std::endl;
  }
#endif
  replace(block, "gpu", std::make_shared<PTree>(opt));
}

inline int reference(PTree& method, Node global, bool derivative) {
  auto local = method.get_child_optional("casscf_opt.gpu");
  if (!global && !local) return -1;
  auto opts = merge(global, local);
  auto cas = merge(nullptr, method.get_child_optional("casscf_opt"));
  if (read(*opts, "enabled", false)) {
    set_default(*cas, "enabled", true);
    if (!read(*cas, "enabled", false)) opts->put("enabled", false);
  }
  if (derivative && global) set_default(*opts, "response", true);
  set_precision(*opts, global);
  replace(*cas, "gpu", opts);
  replace(method, "casscf_opt", cas);
  return read(*opts, "enabled", false) ? read(*opts, "device", 0) : -1;
}

inline void pt2(PTree& method, Node global, int producer, bool nested) {
  Node smith = nested ? method.get_child_optional("smith") : nullptr;
  auto outer = method.get_child_optional("smith_opt");
  auto inner = smith ? smith->get_child_optional("smith_opt") : nullptr;
  if (!global && !outer && !inner) return;
  auto opt = merge(outer, inner);
  if (global) set_default(*opt, "precision", precision(*global));
  set_precision(*opt, global);
  const auto resolved = opt->get<std::string>("precision");
  // A nested selector must not silently mask a conflicting outer request.
  for (const auto& candidate : {outer, inner}) {
    if (candidate && precision(*candidate, resolved) != resolved)
      throw std::invalid_argument("Conflicting smith_opt precision profiles");
  }
  if (global && read(*opt, "enabled", true)) {
    set_default(*opt, "device", read(*global, "device", 0));
    set_default(*opt, "auto_codegen", 2);
    set_default(*opt, "gpu_subspace", true);
    set_default(*opt, "gpu_residual", read(*opt, "gpu_subspace", false));
    set_default(*opt, "gpu_rdm", true);
    set_default(*opt, "gpu_df", true);
    set_default(*opt, "reuse_df", producer >= 0 && read(*opt, "gpu_df", false) &&
                !read(*opt, "gpu_device_mib", 0));
  }
  if (producer >= 0 && read(*opt, "device", 0) != producer) opt->put("reuse_df", false);
  replace(method, "smith_opt", opt);
  if (smith) {
    replace(*smith, "smith_opt", opt);
    replace(method, "smith", smith);
  }
}

inline void nevpt2(PTree& method, Node global, int producer, bool native_reference) {
  auto opt = merge(nullptr, method.get_child_optional("nevpt2_opt"));
  if (!global && !method.get_child_optional("nevpt2_opt")) return;
  if (global) {
    set_default(*opt, "device", read(*global, "device", 0));
    set_default(*opt, "precision", precision(*global));
    set_default(*opt, "backend", std::string("cuda"));
    const bool cuda = to_lower(opt->get<std::string>("backend")) == "cuda";
    set_default(*opt, "gpu_gram", cuda);
    set_default(*opt, "reuse_df", cuda && producer >= 0 && !read(*opt, "device_mib", 0));
  }
  set_precision(*opt, global);
  // This handoff reuses the producer's transformation routines as well
  // as its tensor. Those routines must honor a consumer-only FP64 request.
  if (producer != read(*opt, "device", 0) || (precision(*opt) == "fp64" && !native_reference))
    opt->put("reuse_df", false);
  replace(method, "nevpt2_opt", opt);
}
} // namespace dispatch

// Normalize before both RHF planning and dispatch. There is no global
// mutable state. A new molecule starts a new inheritance scope.
inline std::shared_ptr<PTree> resolve_blocks(const PTree& blocks) {
  using namespace dispatch;
  auto out = std::make_shared<PTree>();
  Node global;
  int producer = -1;
  bool native_reference = false;
  for (auto& source : blocks) {
    auto block = std::make_shared<PTree>(*source);
    const auto title = to_lower(block->get<std::string>("title", ""));
    if (block->get_child_optional("_gpu"))
      throw std::invalid_argument("_gpu is reserved. Use molecule.gpu to select CUDA.");
    int next = -1;
    if (title == "molecule") {
      global = block->get_child_optional("gpu");
      if (global && !read(*global, "enabled", false)) global.reset();
      if (global) {
        std::cout << "GPU_REQUEST device=" << read(*global, "device", 0)
                  << " precision=" << precision(*global) << std::endl;
        set_default(*global, "memory_fraction", .95);
        rhf(*block, *global);
      }
    } else if (title == "casscf" || title == "caspt2") {
      next = reference(*block, global, false);
      if (title == "caspt2") pt2(*block, global, next, true);
    } else if (title == "forces" || title == "force" || title == "nacme" || title == "dgrad") {
      if (auto methods = block->get_child_optional("method")) {
        auto resolved = std::make_shared<PTree>();
        for (auto& entry : *methods) {
          if (entry->get_child_optional("_gpu")) throw std::invalid_argument("_gpu is reserved");
          auto method = std::make_shared<PTree>(*entry);
          auto kind = to_lower(entry->get<std::string>("title", ""));
          if (kind == "casscf" || kind == "caspt2") {
            int device = reference(*method, global, true);
            if (kind == "caspt2") pt2(*method, global, device, true);
          }
          resolved->push_back(method);
        }
        replace(*block, "method", resolved);
      }
    } else if (title == "smith" && to_lower(block->get<std::string>("method","caspt2"))=="caspt2") {
      pt2(*block, global, producer, false);
    } else if (global && posthf::needs_rhf(title)) {
      set_default(*block, "gpu", true);
      set_default(*block, "device", read(*global, "device", 0));
      set_default(*block, "memory_fraction", read(*global, "memory_fraction", .95));
      if (read(*block, "gpu", true)) {
        set_default(*block, "precision", precision(*global));
        set_precision(*block, global);
      }
    } else if (title == "nevpt2") {
      nevpt2(*block, global, producer, native_reference);
    }
    native_reference = next >= 0 && block->get<std::string>("casscf_opt.gpu.precision", "") == "fp64";
    producer = next;
    out->push_back(block);
  }
  return out;
}
} }
