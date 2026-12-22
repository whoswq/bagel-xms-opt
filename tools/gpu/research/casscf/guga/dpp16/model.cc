// SPDX-License-Identifier: GPL-3.0-or-later
// H projected onto all singlet CSFs up to doubles. Intermediate rows of S
// include triples, so no boundary terms of S^T V S are discarded.
#include "../paths.h"
#include <fstream>
#include <iostream>
#include <algorithm>

using namespace std;
using Paths=bagel::gpu::guga::PathSet<16>;
struct Entry { int idx,pair; double val; };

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
  Paths t(n,n);
  const int m=t.csf.size();
  auto rank=[&](unsigned sd) {
    return __builtin_popcount((sd&65535)>>(n/2))+2*__builtin_popcount(sd>>(16+n/2));
  };
  vector<int> ids(m,-1),rows;
  for (int i=0;i<m;++i) if (rank(t.csf[i])<=2) {
    ids[i]=int(rows.size());
    rows.push_back(i);
  }
  const int dim=rows.size();
  vector<double> mat(size_t(dim)*dim);
  vector<Entry> edges;
  for (int r=0;r<m;++r) {
    const uint64_t code=t.csf[r];
    if (rank(code)>3) continue;
    edges.clear();
    auto add=[&](unsigned target,int pair,double w) {
      const int i=ids.at(target);
      if (i<0) return;
      if (ids[r]>=0) mat[ids[r]*dim+i]+=w*h[pair];
      edges.push_back({i,pair,w});
    };
    const unsigned s=code&65535,d=(code>>16)&65535;
    auto occ=[&](int i){return int(((s>>i)&1)+2*((d>>i)&1));};
    int key=0;
    for (int i=n-1;i>=0;--i) key=3*key+occ(i);
    for (int q=0,qq=1;q<n;++q,qq*=3) for (int j=0,jj=1;j<=q;++j,jj*=3) {
      const int pair=j+q*(q+1)/2;
      if (j==q) {
        if (occ(j)) add(r,pair,occ(j));
        continue;
      }
      const int left=__builtin_popcount(s&((1<<j)-1)),mid=__builtin_popcount(s&((1<<q)-(2<<j)));
      for (int rev=0;rev<2;++rev) {
        const int a=occ(j)-1+rev,b=occ(q)+1-rev;
        if (a<0 || a>1 || b<1 || b>2) continue;
        const int k=__builtin_popcount(s)+(rev ? 0 : 2*(a+1-b));
        const unsigned row=t.pattern.at(((((k+a)*2+b-1)*17+left)*17+mid)*2+rev)+(code>>32);
        const unsigned base=t.base.at(key+(rev ? jj-qq : qq-jj));
        for (auto i=t.off.at(row);i<t.off.at(row+1);++i) {
          const auto e=t.edge.at(i);
          add(base+(e&((1u<<Paths::bits)-1)),pair,t.lut.at(e>>Paths::bits));
        }
      }
    }
    for (const auto& x:edges) for (const auto& y:edges)
      mat[x.idx*dim+y.idx]+=.5*x.val*y.val*v[x.pair*p+y.pair];
  }
  cout<<"model_size="<<dim<<" rows="<<m<<endl;
  ofstream out("model.bin",ios::binary);
  out.exceptions(ios::failbit|ios::badbit);
  out.write(reinterpret_cast<const char*>(&dim),4);
  out.write(reinterpret_cast<const char*>(rows.data()),dim*4);
  out.write(reinterpret_cast<const char*>(mat.data()),dim*dim*8);
}
