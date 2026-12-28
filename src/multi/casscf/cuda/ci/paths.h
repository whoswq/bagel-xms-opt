// SPDX-License-Identifier: GPL-3.0-or-later
// Shavitt paths and shared one-body generator blocks in BGCSF01 order.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace bagel::gpu::guga {

template<int N>
struct PathSet {
  static_assert(N==12 || N==14 || N==16);
  using Code=std::conditional_t<N==12,uint32_t,uint64_t>;
  // At N=16 only local spin paths are packed (Catalan(8)=1430).
  // A full target CSF index is computed separately, never ORed into edge.
  static constexpr int bits=N==12 ? 18 : N==14 ? 16 : 11;
  static constexpr int column_bits=N==12 ? 18 : N==14 ? 22 : 26;
  static constexpr int coefficient_bits=N==12 ? 13 : 32-bits;
  // CSF = singles | (doubles << N) | (local path << (2*N)). Index base by
  // sum_i n_i 3^i. Both base and pattern have UINT32_MAX in unused slots.
  std::vector<Code> csf;
  std::vector<uint32_t> base, pattern, off{0}, edge;
  std::vector<double> lut{0.,1.,2.};

 private:
  struct Path {
    uint32_t up=0;
    std::array<int,N+1> spin{};  // doubled spin after each single occupation
  };
  using Block=std::vector<Path>;

  // Lexicographic order of spin steps (-1 before +1), low orbital first.
  static void enumerate(Block& block,int k,int pos,Path path) {
    const int j=path.spin[pos];
    if (pos==k) {
      block.push_back(path);
      return;
    }
    if (j>0) {
      path.spin[pos+1]=j-1;
      enumerate(block,k,pos+1,path);
    }
    // A valid path can still reach 2S = 0 (even k) or 1 (odd k).
    if (j<k-pos+(k&1)) {
      path.up|=1u<<pos;
      path.spin[pos+1]=j+1;
      enumerate(block,k,pos+1,path);
    }
  }

  // <bra|E_pq|ket>, p<q. a,b are ket occupations at the endpoints. i,m
  // count singles before p and strictly between p and q. Empty and doubly
  // occupied spectators leave the spin unchanged and contribute even parity.
  static double element(const Path& bra,const Path& ket,int a,int b,int i,int m) {
    const int left=i+a, right=i+1-a;  // ket and bra singles through p
    if (((bra.up^ket.up)&((1u<<i)-1u)) ||
        (ket.up>>(left+m+2-b))!=(bra.up>>(right+m+b-1))) return 0.;

    // An open excitation carries spin 1/2. Strip its Clebsch-Gordan
    // coefficient at every cut to propagate a scalar reduced amplitude.
    int j=ket.spin[left], k=bra.spin[right];
    double v=(a+m)%2 ? -1. : 1.;
    if (a) v*=j>k ? -std::sqrt((j+1.)/j) : std::sqrt((j+1.)/(j+2.));
    for (int t=1;t<=m;++t) {
      const int next=ket.spin[left+t], other=bra.spin[right+t];
      const int delta=k-j, step=next-j;
      if (std::abs(other-next)!=1) return 0.;
      if (step!=other-k) v*=-delta/(j+1.);
      else if (step!=delta) v*=std::sqrt(j*(j+2.))/(j+1.);
      j=next;
      k=other;
    }
    if (b==2) v*=k>j ? std::sqrt((j+2.)/(j+1.)) : -std::sqrt(j/(j+1.));
    return v;
  }

  using Rows=std::vector<std::vector<uint32_t>>;
  void append(int key,const Rows& rows) {
    pattern[key]=static_cast<uint32_t>(off.size()-1);
    for (const auto& row : rows) {
      if (row.size()>UINT32_MAX-edge.size()) throw std::overflow_error("GUGA template offset overflow");
      edge.insert(edge.end(),row.begin(),row.end());
      off.push_back(static_cast<uint32_t>(edge.size()));
    }
  }

 public:
  PathSet(int n,int nelec) {
    // Only the table-verified WidePaths graph admits doublets. PathSet<16>
    // packs two orbital masks and the local path, not the electron count.
    // Above half filling there are at most 2*n-nelec singly occupied sites.
    const int spin=nelec%2;
    if (n<2 || n>N || nelec<0 || (N!=16 && nelec>N) || nelec>2*n || (spin && N!=14))
      throw std::invalid_argument("Unsupported GUGA orbital or electron count");

    std::array<Block,N/2+1> paths;
    for (int k=spin;k<=n;k+=2) {
      enumerate(paths[k/2],k,0,Path{});
      if (paths[k/2].size()>(1u<<bits)) throw std::overflow_error("GUGA local path overflow");
    }
    const uint32_t limit=1u<<n;
    std::vector<int> count(limit);
    std::vector<uint32_t> ternary(limit);
    for (uint32_t x=1;x<limit;++x) {
      count[x]=count[x/2]+(x&1u);
      ternary[x]=3*ternary[x/2]+(x&1u);
    }
    base.assign(2*ternary.back()+1,UINT32_MAX);
    for (uint32_t s=0;s<limit;++s) {
      const int k=count[s];
      if (k%2!=spin || k>nelec) continue;
      // Enumerate disjoint masks in increasing order within each s.
      for (uint32_t d=0;d<limit;d=(d+s+1u)&~s) {
        if (k+2*count[d]!=nelec) continue;
        base[ternary[s]+2*ternary[d]]=static_cast<uint32_t>(csf.size());
        for (uint32_t r=0;r<paths[k/2].size();++r)
          csf.push_back(Code(s)|(Code(d)<<N)|(Code(r)<<(2*N)));
      }
    }
    if (csf.size()>(1u<<column_bits)) throw std::overflow_error("GUGA CSF index overflow");

    // Use exact double equality. Transposed entries share the very same
    // product. Low bits hold a local column until the device adds base.
    std::unordered_map<double,uint32_t> index{{0.,0},{1.,1},{2.,2}};
    pattern.assign((N/2+1)*2*2*(N+1)*(N+1)*2,UINT32_MAX);
    for (int k=spin;k<=n;k+=2) {
      for (int a=0;a<=1;++a) for (int b=1;b<=2;++b) {
        const int singles=k-a-(2-b), rest=nelec-singles-a-b;
        if (singles<0 || rest<0 || rest>2*(n-2-singles)) continue;
        const Block& ket=paths[k/2];
        const Block& bra=paths[k/2+b-a-1];
        for (int i=0;i<=singles;++i) for (int m=0;m<=singles-i;++m) {
          Rows forward(bra.size()), reverse(ket.size());
          for (uint32_t r=0;r<bra.size();++r) for (uint32_t c=0;c<ket.size();++c) {
            const double v=element(bra[r],ket[c],a,b,i,m);
            if (v==0.) continue;
            const auto entry=index.emplace(v,static_cast<uint32_t>(lut.size()));
            if (entry.second) {
              if (lut.size()>=(1u<<coefficient_bits)) throw std::overflow_error("GUGA coefficient index overflow");
              lut.push_back(v);
            }
            const uint32_t code=entry.first->second<<bits;
            forward[r].push_back(code|c);
            reverse[c].push_back(code|r);
          }
          const int key=((((k+a)*2+b-1)*(N+1)+i)*(N+1)+m)*2;
          append(key,forward);    // E_pq, row in target block
          append(key+1,reverse);  // E_qp, row in source block
        }
      }
    }
  }
};

using Paths=PathSet<12>;
using WidePaths=PathSet<14>;

}  // namespace bagel::gpu::guga
