// SPDX-License-Identifier: GPL-3.0-or-later
// Estimate warp padding in the compact FP64 multiplication. The model counts
// FFMA slots, not memory traffic or elapsed time. Reconstruct the structurally
// nonempty off-diagonal pair rows using the same Shavitt tables as graph.cuh.
#include "../../paths.h"
#include <algorithm>
#include <cstdio>
#include <numeric>

using namespace bagel::gpu;
using std::vector;
static vector<int> lengths(int n) {
  const guga::Paths t(n,n);
  vector<int> live(t.csf.size());
  for (size_t r=0;r<t.csf.size();++r) {
    const unsigned code=t.csf[r],s=code&4095,d=(code>>12)&4095;
    for (int q=1;q<n;++q) for (int p=0;p<q;++p) {
      const int l=((s>>p)&1)+2*((d>>p)&1),h=((s>>q)&1)+2*((d>>q)&1);
      const int before=__builtin_popcount(s&((1<<p)-1)),mid=__builtin_popcount(s&((1<<q)-(2<<p)));
      for (int rev=0;rev<=1;++rev) {
        const int u=l-1+rev,v=h+1-rev;
        if (u<0 || u>1 || v<1 || v>2) continue;
        const int k=__builtin_popcount(s)+(rev ? 0 : 2*(u+1-v));
        const int key=((k+u)*2+v-1)*13*13*2+(before*13+mid)*2+rev;
        const unsigned row=t.pattern.at(key)+(code>>24);
        if (t.off.at(row)!=t.off.at(row+1)) {
          ++live[r];
          break;
        }
      }
    }
  }
  return live;
}

static size_t warp_slots(const vector<int>& l,int roots,int width) {
  size_t padded=0;
  for (int i=0;i<int(l.size())*roots;i+=32) {
    const int end=std::min(int(l.size()),(i+31)/roots+1);
    const int high=*std::max_element(l.begin()+i/roots,l.begin()+end);
    padded+=32*high*((high+width-1)/width)*width;
  }
  return padded;
}

int main() {
  std::puts("n,roots,tile,min_width,exact,original,group8,group6,group_best");
  for (int n:{8,10,12}) {
    const auto orig=lengths(n);
    const size_t base=std::inner_product(orig.begin(),orig.end(),orig.begin(),size_t{});
    for (int count:{1,2,3,5}) {
      for (int tile:{1,128,1024,int(orig.size())}) {
        vector<int> l=orig;
        if (tile>1)
          for (int i=0;i<int(l.size());i+=tile)
            std::stable_sort(l.begin()+i,l.begin()+std::min(int(l.size()),i+tile));
        const size_t old=warp_slots(orig,count,8),grouped=warp_slots(l,count,8);
        int width=8;
        size_t best=grouped;
        for (int w:{5,6,7,9,10,11,12}) {
          const auto cur=warp_slots(l,count,w);
          if (cur<best) { best=cur; width=w; }
        }
        std::printf("%d,%d,%d,%d,%zu,%zu,%zu,%zu,%zu\n",
                    n,count,tile,width,base*count,old,grouped,warp_slots(l,count,6),best);
      }
    }
  }
}
