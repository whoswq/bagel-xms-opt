// SPDX-License-Identifier: GPL-3.0-or-later
// Compile with -std=c++17 -I. and link the CUDA+SMITH libbagel.
// Compare resident and streamed CSF Gram products to an independent
// contraction. Small integers keep the result exact for all tile orders.
#include <src/smith/caspt2/cuda/rdm.h>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>

int main() try {
  using namespace bagel::gpu;
  using std::vector;
  constexpr int n=4,p=n*n,h=p*(p+1)/2,rows=2083,bw=6,panels=3;
  vector<uint64_t> offsets(1);
  vector<uint32_t> columns;
  vector<double> values,first(rows*p),df(rows*p*6);
  for (int i=0;i<rows*p;++i) {
    for (int t=0;t<(i%rows<119 ? 6 : i%4);++t) {
      columns.push_back((19*i+67*t+3)%rows);
      values.push_back((i+t)%7-3);
    }
    offsets.push_back(values.size());
  }
  const vector<int> ids{4,5,0};
  vector<const double*> rhs;
  for (size_t i=0;i<df.size();++i) df[i]=int((i*13+i/97)%19)-9;
  for (int i:ids) rhs.push_back(df.data()+i*p*rows);
  for (int j=0;j<p;++j)
    for (int r=0;r<rows;++r) first[r*p+j]=rhs[0][j*rows+r];
  GramCsf csf{{offsets.data(),columns.data(),values.data(),values.size()},first.data()};
  vector<vector<double>> reference;
  size_t words=0;
  for (int begin=0;begin<p;begin+=bw) {
    const int end=std::min(p,begin+bw), m=end*(end+1)/2;
    reference.emplace_back(m*(end-begin)*panels);
    words+=reference.back().size();
    for (int r=0;r<rows;++r) {
      double e[h];
      for (int j=0;j<end;++j)
        for (int i=0;i<=j;++i) {
          double v=i%n==j/n ? -first[r*p+j%n+n*(i/n)] : 0.;
          const int a=j*rows+r;
          for (size_t l=offsets[a];l<offsets[a+1];++l)
            v+=values[l]*first[columns[l]*p+i];
          e[j*(j+1)/2+i]=v;
        }
      for (int s=0;s<panels;++s)
        for (int c=begin;c<end;++c) {
          const double v=rhs[s][r+rows*(c%n*n+c/n)];
          double* dst=reference.back().data()+m*(s*(end-begin)+c-begin);
          for (int i=0;i<m;++i) dst[i]+=e[i]*v;
        }
    }
  }
  const size_t base=8*(words+first.size()),csr=8*offsets.size()+12*values.size();
  const size_t per=8*(h+panels*p);
  auto output=reference;
  auto clear=[&] { for (auto& group:output) std::fill(group.begin(),group.end(),-1.); };
  for (int route=0;route<3;++route) {
    const size_t budget=route==0 ? base+csr+per*rows+panels*p*rows*8 :
                        route==1 ? base+csr+per*237 : base+per*211;
    clear();
    auto s=caspt2_gram(n,rows,bw,csf,rhs,budget,output);
    std::cout<<"route="<<route<<" tile="<<s.tile<<" bytes="<<s.bytes<<" limit="<<budget
             <<" h2d="<<s.h2d<<" streamed="<<s.streamed<<" sliced="<<s.sliced_csr<<'\n';
    if (s.streamed!=(route!=0) || s.sliced_csr!=(route==2) || !s.tile || s.bytes>budget ||
        output!=reference || (route && rows%s.tile==0))
      throw std::runtime_error("RDM tile mismatch");
  }
  {
    Caspt2GramBatch batch(&df);
    for (int i=0;i<2;++i) {
      clear();
      auto s=Caspt2GramBatch::run(&df,n,rows,bw,csf.excitation,df.data(),3,2,ids,0,output);
      if (output!=reference || !s.tile || !s.resident || s.reused!=bool(i) || s.streamed)
        throw std::runtime_error("RDM batch mismatch");
    }
  }
  clear();
  auto saved=output;
  try {
    caspt2_gram(n,rows,bw,csf,rhs,base-1,output);
    throw std::logic_error("RDM budget accepted");
  } catch (const std::runtime_error& e) {
    if (std::string(e.what())!="budget" || output!=saved) throw;
  }
  std::cout<<"checked=5 failed=0 budget_rejected=1\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr<<e.what()<<'\n';
  return 1;
}
