// SPDX-License-Identifier: GPL-3.0-or-later
// Overlap of CSF coefficient columns. This is a state-identity check for
// identical orbitals, and a guess diagnostic in a transported orbital gauge.
#include "overlap.cuh"
#include <fstream>
#include <cstdio>
#include <cmath>
using namespace bagel::gpu;

int main(int argc,char** argv) {
  if (argc!=4) return 2;
  const int n=std::stoi(argv[1]),roots=5;
  if (n<roots || n>34763300) return 2;
  const size_t count=size_t(n)*roots;
  Blas blas;
  check(cublasCreate(&blas.h));
  size_t free,total;
  check(cudaMemGetInfo(&free,&total));
  if (16*count+(size_t(2)<<30)>free) return 2;
  Buffer<> a(count),b(count);
  vector<double> x(n);
  auto load=[&](const char* path,double* dst) {
    std::ifstream file(path,std::ios::binary);
    for (int j=0;j<roots;++j) {
      if (!file.read(reinterpret_cast<char*>(x.data()),8*n)) throw runtime_error("Truncated CI restart");
      check(cudaMemcpy(dst+size_t(j)*n,x.data(),8*n,cudaMemcpyHostToDevice));
    }
    if (file.peek()!=EOF) throw runtime_error("Unexpected trailing data");
  };
  load(argv[2],a.p); load(argv[3],b.p);
  check_overlap(stdout,blas.h,n,roots,a.p,b.p);
}
