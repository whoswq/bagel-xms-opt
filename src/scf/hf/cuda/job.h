// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <memory>

namespace bagel {
class Geometry;
class PTree;
class Reference;

namespace gpu {

struct RHFOptions;

class RHFJob {
  std::unique_ptr<const RHFOptions> options_;

 public:
  RHFJob(const PTree& blocks, const PTree& options);
  ~RHFJob();
  std::shared_ptr<const Geometry> geometry(std::shared_ptr<const PTree>) const;
  std::shared_ptr<const Reference> compute(std::shared_ptr<const PTree>, std::shared_ptr<const Geometry>,
                                           std::shared_ptr<const Reference>) const;
};

}  // namespace gpu
}  // namespace bagel
