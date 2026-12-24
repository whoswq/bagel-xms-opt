// SPDX-License-Identifier: GPL-3.0-or-later
// H projected onto all singlet CSFs up to doubles. Intermediate rows of S
// include triples, so no boundary terms of S^T V S are discarded.
#include "../../../../../../src/multi/casscf/cuda/ci/table_free_model.h"
#include <fstream>
#include <iostream>

using namespace std;
int main(int argc,char** argv) {
  if (argc!=3) return 2;
  const int n=stoi(argv[1]),p=n*(n+1)/2;
  if (n<4 || n>16 || n%2) return 2;
  ifstream input(argv[2],ios::binary);
  double core;
  vector<double> h(p),v(p*p);
  if (!input.read(reinterpret_cast<char*>(&core),8) ||
      !input.read(reinterpret_cast<char*>(h.data()),8*p) ||
      !input.read(reinterpret_cast<char*>(v.data()),8*p*p) || input.peek()!=EOF) return 2;
  const auto model=bagel::gpu::singlet_model(n,h.data(),v.data());
  const int dim=model.rows.size(),m=model.dimension;
  const auto& rows=model.rows;
  const auto& mat=model.matrix;
  cout<<"model_size="<<dim<<" rows="<<m<<endl;
  ofstream out("model.bin",ios::binary);
  out.exceptions(ios::failbit|ios::badbit);
  out.write(reinterpret_cast<const char*>(&dim),4);
  out.write(reinterpret_cast<const char*>(rows.data()),dim*4);
  out.write(reinterpret_cast<const char*>(mat.data()),dim*dim*8);
}
