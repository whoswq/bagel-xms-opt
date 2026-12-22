// SPDX-License-Identifier: GPL-3.0-or-later
// Included inside bagel::gpu. Keep the original order of every FP64 dot.
#pragma once
namespace csf_blocks {
struct Row {
  uint32_t base, code;
};
constexpr uint32_t sign=1u<<31;
struct Block {
  uint32_t nc, nd, start;
};

struct Host {
  std::vector<Row> rows;
  std::vector<uint32_t> perm, col, off{0};
  std::vector<double> val;
  std::vector<Block> types;
  size_t bytes() const {
    return sizeof(Row)*rows.size()+4*(perm.size()+col.size()+off.size())+8*val.size();
  }
  // BGCSF01 groups CSFs by spatial occupation. The highest-spin intermediate
  // path (last row) reaches every compatible spin assignment. Thus one
  // expansion row locates the end of a block, and that last projection row
  // supplies its determinant permutation. Check both maps before accepting.
  bool build(uint32_t m,uint32_t d,CiCsr u,CiCsr t) {
    if (!m || d<m || m>=(1u<<30) || d>=(1u<<30) ||
        !u.nnz || t.nnz!=u.nnz || u.nnz>UINT_MAX/2) return false;
    rows.resize(size_t(m)+d);
    perm.reserve(d);
    std::vector<unsigned char> seen(d);
    for (uint32_t i=0;i<m;) {
      if (u.offsets[i]==u.offsets[i+1]) return false;
      const uint32_t det=u.columns[u.offsets[i]];
      if (det>=d || t.offsets[det]==t.offsets[det+1]) return false;
      const uint32_t last=t.columns[t.offsets[det+1]-1];
      if (last<i || last>=m) return false;
      const uint32_t nc=last+1-i, nd=u.offsets[last+1]-u.offsets[last];
      const uint32_t base=perm.size();
      if (!nd || nd>d-base) return false;
      const uint32_t* members=u.columns+u.offsets[last];
      for (uint32_t j=0;j<nd;++j) {
        if (members[j]>=d || seen[members[j]] || (j && members[j]<=members[j-1])) return false;
        seen[members[j]]=1;
        perm.push_back(members[j]);
      }
      uint32_t start=off.size()-1;
      for (const auto& b:types)
        if (b.nc==nc && b.nd==nd) { start=b.start; break; }
      const bool fresh=start==off.size()-1;
      if (fresh) types.push_back({nc,nd,start});
      for (uint32_t r=0;r<nc+nd;++r) {
        const bool compress=r<nc;
        const auto& a=compress ? u : t;
        const uint32_t src=compress ? i+r : members[r-nc];
        const uint32_t dest=compress ? i+r : m+base+(r-nc);
        const uint32_t p=start+r;
        const size_t begin=a.offsets[src], end=a.offsets[src+1];
        if (begin==end) return false;
        if (fresh) {
          for (size_t k=begin;k<end;++k) {
            const uint32_t c=a.columns[k];
            if (compress) {
              const auto* hit=std::lower_bound(members,members+nd,c);
              if (hit==members+nd || *hit!=c) return false;
              col.push_back(hit-members);
            } else {
              if (c<i || c>last) return false;
              col.push_back(c-i);
            }
            val.push_back(a.values[k]);
          }
          off.push_back(col.size());
        }
        if (end-begin!=off[p+1]-off[p]) return false;
        const bool flip=a.values[begin]!=val[off[p]];
        for (size_t k=begin;k<end;++k) {
          const uint32_t j=off[p]+(k-begin);
          if (a.columns[k]!=(compress ? members[col[j]] : i+col[j]) ||
              a.values[k]!=(flip ? -val[j] : val[j])) return false;
        }
        rows[dest]={compress ? base : i,p|(flip ? sign : 0u)};
      }
      i=last+1;
    }
    return perm.size()==d && bytes()<12*(u.nnz+t.nnz)+8*(size_t(m)+d+2);
  }
};
} // namespace csf_blocks
