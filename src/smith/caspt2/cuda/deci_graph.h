// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/smith/caspt2/cuda/deci.h>

namespace bagel { namespace gpu { namespace deci {

// In-order consumers of a finished product. Each input can be recycled
// as soon as the final consumer has been enqueued on the same stream.
struct Projection {
  std::size_t after;
  int task, offset;
};
struct TraceGroup {
  std::size_t first;
  int count;
  int axis[6]; // -1 for an unweighted trace
};
// A second consumer of a product. Copy the small result while its
// producer is live, so neither input panel needs to be rebuilt.
struct Relay {
  std::size_t after;
  int from,to,size;
  double scale;
  bool output;
  int extent[4]{},stride[4]{};
};
struct Graph {
  int moduli=0;
  bool profile=false;
  int active, fock;
  std::size_t offsets[6];  // Flat density spans, including end.
  std::vector<Projection> projections;
  std::vector<TraceGroup> traces;
  std::vector<Relay> relays;
  std::size_t relayed=0;
  std::size_t next=0;
  void bind(Batch& batch);
};

} } }
