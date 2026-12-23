// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstddef>
#include <memory>
#include <vector>

namespace bagel { namespace gpu { namespace deci {

// One contiguous output tile is written exactly once. All terms are
// indexed from this tile's coordinates, even when their source tiles differ.
struct Term {
  int start, stride[4];
  double weight, eig[4];
};
struct Tile {
  int start, size, extent[4], stride[4], orbital[4];
  Term src[3];
};
struct Pack {
  int start, count, largest, terms;
  bool weighted;
};
struct Product {
  int m, n, k, offset;
  Pack a, b;
  // Optional multiplication on the first (+r) or last (-r) axis of A.
  // matrix is the offset of the column-major r x r factor in the inputs.
  int transform=0, matrix=0;
  // A device-only destination uses a word offset relative to input_words.
  int scratch_offset=-1;
  int accumulate=0;
  double alpha=1.;
  // If extent[0] is nonzero, axis d of the destination corresponds to
  // axis order[d] of the dense product. Pad unused axes with length 1.
  int order[4]={0,1,2,3}, extent[4]{};
};
struct Window {
  const double* base;
  std::size_t count;
};
struct Batch {
  Batch();
  ~Batch();
  Batch(const Batch&)=delete;
  Batch& operator=(const Batch&)=delete;
  std::vector<Window> inputs;
  std::vector<Tile> tiles;
  std::vector<Product> products;
  std::vector<double> result;
  std::size_t input_words=0, scratch_words=0, peak=0, reused_words=0, upload_words=0;
  // Optional same-stream consumer launcher. SIZE_MAX precedes the first
  // product. All later calls follow the product at the given index.
  void (*epilogue)(void* context,void* stream,double* data,double* scratch,
                   double* out,std::size_t index)=nullptr;
  void* context=nullptr;
  // Keep all input storage and descriptors alive and unchanged until
  // finish. Submit and finish on the same host thread.
  void submit(const std::vector<double>& eig, std::size_t cap, double mix=0.);
  void finish();
  void run(const std::vector<double>& eig, std::size_t cap, double mix=0.);
private:
  struct Pending;
  std::unique_ptr<Pending> pending_;
};

} } }
