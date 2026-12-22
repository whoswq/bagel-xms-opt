// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <memory>

namespace bagel { namespace SMITH {

struct CIProjectionCache;

// All targets in Phase A use the same XMS reference and active Fock matrix.
// Drop its determinant panels before the Y and Z workspaces are allocated.
class CIProjectionBatch {
  CIProjectionCache* previous_;
  std::unique_ptr<CIProjectionCache> cache_;
 public:
  explicit CIProjectionBatch(bool enable);
  ~CIProjectionBatch();
  CIProjectionBatch(const CIProjectionBatch&) = delete;
  CIProjectionBatch& operator=(const CIProjectionBatch&) = delete;
};

} }  // namespace bagel::SMITH
