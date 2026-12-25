// SPDX-License-Identifier: GPL-3.0-or-later
// Compare every ordered graph row with an independent BGCSF01 projection.
#include "paths.h"
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

#if defined(GUGA_LOCAL16)
constexpr int N=16;
#elif defined(GUGA_WIDE)
constexpr int N=14;
#else
constexpr int N=12;
#endif
using Paths=bagel::gpu::guga::PathSet<N>;

template<class T> std::vector<T> read(std::ifstream& file,size_t n) {
  std::vector<T> v(n);
  if (n && !file.read(reinterpret_cast<char*>(v.data()),n*sizeof(T))) throw std::runtime_error("Truncated table");
  return v;
}

int main(int argc,char** argv) {
  if (argc!=2) return 2;
  std::ifstream file(argv[1],std::ios::binary);
  const auto header=read<uint64_t>(file,7);
  if (std::string(reinterpret_cast<const char*>(header.data()),8)!="BGCSF01\n" ||
      header[1]>N || header[1]>14 || header[2]<header[3] ||
      header[2]-header[3]>unsigned(N==14) || header[2]>N/2) return 2;
  const int n=header[1],ne=header[2]+header[3],m=header[5];
  const Paths t(n,ne);
  if (t.csf.size()!=header[5]) throw std::runtime_error("Wrong CSF count");
  const auto u=read<uint64_t>(file,m+1);
  file.seekg(12*u.back(),std::ios::cur);
  const auto ptr=read<uint64_t>(file,n*n*m+1);
  const auto col=read<unsigned>(file,header[6]);
  const auto val=read<double>(file,header[6]);
  std::array<int,N> power{1};
  for (int i=1;i<n;++i) power[i]=3*power[i-1];
  std::vector<int> spatial(m);
  for (int r=0;r<m;++r) {
    const auto c=t.csf[r];
    for (int i=0;i<n;++i) spatial[r]+=power[i]*(((c>>i)&1)+2*((c>>(N+i))&1));
    if (t.base.at(spatial[r])+(c>>(2*N))!=unsigned(r)) throw std::runtime_error("Wrong block");
  }
  double error=0.;
  size_t cursor=0;
  for (int ann=0;ann<n;++ann) for (int cre=0;cre<n;++cre) {
    const int p=std::min(ann,cre),q=std::max(ann,cre),rev=cre>ann;
    double x=0.,y=0.,diff=0.;
    for (int r=0;r<m;++r) {
      auto check=[&](unsigned j,double v) {
        if (col.at(cursor)!=j) throw std::runtime_error("Wrong target");
        const double w=val.at(cursor++);
        diff+=(w-v)*(w-v); x+=w*w; y+=v*v;
      };
      const auto c=t.csf[r];
      const unsigned mask=(1u<<N)-1,s=c&mask,d=(c>>N)&mask;
      auto occ=[&](int i){return int(((s>>i)&1)+2*((d>>i)&1));};
      const int a=occ(p)-1+rev,b=occ(q)+1-rev;
      if (p==q) {
        if (occ(p)) check(r,occ(p));
      } else if (a>=0 && a<=1 && b>=1 && b<=2) {
        const int i=__builtin_popcount(s&((1<<p)-1)),mid=__builtin_popcount(s&((1<<q)-(2<<p)));
        const int k=__builtin_popcount(s)+(rev ? 0 : 2*(a+1-b));
        const int key=((((k+a)*2+b-1)*(N+1)+i)*(N+1)+mid)*2+rev;
        const size_t row=size_t(t.pattern.at(key))+(c>>(2*N));
        const auto target=t.base.at(spatial[r]+(rev ? 1 : -1)*(power[p]-power[q]));
        for (auto e=t.off.at(row);e<t.off.at(row+1);++e)
          check(target+(t.edge[e]&((1u<<Paths::bits)-1)),t.lut.at(t.edge[e]>>Paths::bits));
      }
        if (cursor!=ptr[size_t(cre+n*ann)*m+r+1]) throw std::runtime_error("Wrong row length");
    }
    if (!std::isfinite(x+y+diff) || diff>1.e-24*std::max(x,y)) throw std::runtime_error("Bad generator");
    if (x || y) error=std::max(error,std::sqrt(diff/std::max(x,y)));
  }
  if (cursor!=header[6]) throw std::runtime_error("Wrong edge count");
  std::cout<<ne<<' '<<n<<' '<<m<<' '<<cursor<<' '<<t.lut.size()<<' '<<std::setprecision(10)<<error<<'\n';
}
