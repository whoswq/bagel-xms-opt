// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
namespace guga {
struct Tables {
  const unsigned *csf,*base,*pattern,*off,*edge;
};
struct Pair {
  int p,q,pp,qq;  // orbital indices and ternary place values
};

inline unsigned scan(Buffer<unsigned>& data) {
  const int len=int(data.count);
  check(cudaMemset(data.p+len-1,0,sizeof(unsigned)));
  size_t bytes=0;
  check(cub::DeviceScan::ExclusiveSum(nullptr,bytes,data.p,data.p,len));
  Buffer<unsigned char> tmp(bytes);
  check(cub::DeviceScan::ExclusiveSum(tmp.p,bytes,data.p,data.p,len));
  unsigned count;
  check(cudaMemcpy(&count,data.p+len-1,sizeof(count),cudaMemcpyDeviceToHost));
  return count;
}

} // namespace guga
