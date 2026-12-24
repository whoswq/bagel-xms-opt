// SPDX-License-Identifier: GPL-3.0-or-later
// Same includes and libraries as tools/gpu/check_response.cc.
// Exercise the physical CSR and actual row counts with synthetic weights.
// The selected number operator N gives E_uu = N(N-1), F_u = E_uu.
// Use only doubly occupied rows so all selected scalar and product
// columns are known exactly. Independently gather direct4 on that support.
// With --rdm, instead use a dense synthetic bra and three sparse ket
// panels. Only the reference contraction exploits the known zero rows.
#include <src/ci/fci/csf_rdm4.h>
#include <src/ci/fci/native_csf/csf_ci_rows.h>
#include <src/grad/ci_projection.h>
#include <src/smith/caspt2/cuda/rdm.h>
#include <src/util/math/cas_response.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

static void check_gram(int n, int rows, bagel::gpu::CiCsr ex) {
  using Array=std::vector<double>;
  const int p=n*n,bw=std::min(p,10),panels=3;
  const size_t words=size_t(rows)*p;
  Array bra(words),rhs(panels*words);
  for (size_t i=0;i<words;++i) bra[i]=int((i*7+i/17)%13)-6;
  const int active[]={0,rows/5,rows/2,rows-2,rows-1};
  std::vector<const double*> inputs;
  for (int s=0;s<panels;++s) {
    inputs.push_back(rhs.data()+s*words);
    for (int c=0;c<p;++c)
      for (int r:active)
        rhs[s*words+size_t(c)*rows+r]=(s+1)*(int((r+size_t(c)*5+s)%11)-5);
  }
  std::vector<Array> expected;
  for (int c=0;c<p;c+=bw) {
    const int end=std::min(c+bw,p);
    expected.emplace_back((end-c)*panels*end*(end+1)/2);
  }
  auto output=expected;
  Array e(p*(p+1)/2);
  for (int r:active) {
    for (int j=0;j<p;++j) {
      const size_t pos=size_t(j)*rows+r;
      for (int i=0;i<=j;++i) {
        double v=0.;
        for (size_t l=ex.offsets[pos];l<ex.offsets[pos+1];++l)
          v+=ex.values[l]*bra[size_t(ex.columns[l])*p+i];
        if (i%n==j/n) v-=bra[size_t(r)*p+j%n+n*(i/n)];
        e[j*(j+1)/2+i]=v;
      }
    }
    for (int c=0;c<p;++c) {
      const int begin=c/bw*bw,end=std::min(p,begin+bw),m=end*(end+1)/2;
      for (int s=0;s<panels;++s) {
        double* dst=expected[c/bw].data()+m*(s*(end-begin)+c-begin);
        const double v=inputs[s][size_t(c%n*n+c/n)*rows+r];
        for (int k=0;k<m;++k) dst[k]+=v*e[k];
      }
    }
  }
  auto stats=bagel::gpu::caspt2_gram(n,rows,bw,{ex,bra.data()},inputs,0,output);
  double diff=0.,norm=0.,peak=0.;
  size_t checked=0;
  for (size_t i=0;i<expected.size();++i)
    for (size_t k=0;k<expected[i].size();++k) {
      const double y=expected[i][k],d=output[i][k]-y;
      diff+=d*d;
      norm+=y*y;
      peak=std::max(peak,std::abs(d));
      ++checked;
    }
  const double error=std::sqrt(diff/std::max(1.,norm));
  std::cout<<"rows="<<rows<<" tile="<<stats.tile<<" bytes="<<stats.bytes
           <<" streamed="<<stats.streamed<<" sliced_csr="<<stats.sliced_csr
           <<" checked="<<checked<<" max_abs="<<peak<<" norm_error="<<error<<'\n';
  if (!stats.tile || !(norm>0.) || !(error<=1.e-11))
    throw std::runtime_error("RDM streaming comparison failed");
}

int main(int argc,char** argv) try {
  using namespace bagel;
  using namespace bagel::cas_response;
  using Array=std::vector<double>;
  const bool mixed=argc==3 && std::string(argv[2])=="--mixed";
  if (argc!=2 && !mixed && !(argc==3 && std::string(argv[2])=="--rdm"))
    throw std::runtime_error("Usage: check_ci_stream TABLE.bgcsf [--rdm | --mixed]");
  uint64_t h[7];
  csf_rdm4::Reader input(argv[1]);
  input.read(h,7);
  if (h[1]<2 || h[1]>16 || h[5]>size_t(INT_MAX)/(h[1]*h[1]) || h[5]<1000)
    throw std::runtime_error("unsupported table");
  const auto table=csf_rdm4::load(argv[1],h[1],h[2],h[3],h[4]);
  const auto& ex=table->excitations();
  const int n=h[1],p=n*n,rows=h[5],pairs=p*(p+1)/2;
  if (argc==3 && !mixed) {
    check_gram(n,rows,{ex.offsets.data(),ex.columns.data(),ex.values.data(),ex.values.size()});
    return 0;
  }
  constexpr int states=2,np=states+1;
  const auto plan=csf_ci::plan_rows(rows,p,3,rows,317520001);
  const size_t outer=plan.streamed ? plan.outer : rows/3+1;
  const size_t slab=std::min(plan.slab,std::min<size_t>(2048,outer/2+1));
  const int width=csf_ci::choose_canonical_bw(p,np);
  int u=0;
  std::vector<int> support;
  for (int a=0;a<p;a+=n+1) {
    std::vector<int> trial;
    for (int i=0;i<rows;i+=std::max(1,rows/127)) {
      const int row=a*rows+i;
      const auto k=ex.offsets[row];
      if (ex.offsets[row+1]==k+1 && ex.columns[k]==unsigned(i) && ex.values[k]==2.)
        trial.push_back(i);
    }
    if (trial.size()>support.size()) { u=a; support.swap(trial); }
  }
  if (support.size()<2) throw std::runtime_error("insufficient double occupations");
  Array ket(rows),fock(p),expected(states*rows+p),out;
  fock[u]=1.;
  const int idx=u*(u+1)/2+u;
  Array w(states*(1+p),0.);
  for (int s=0;s<states;++s) {
    w[s]=s+1;
    w[states+s*p+u]=s+2;
  }
  for (int pass=0;pass<2;++pass) {
    const int columns=pass ? 1 : np;
    for (int s=0;s<(pass ? 1 : states);++s) {
      w.resize(w.size()+pairs);
      w[w.size()-pairs+idx]=s+3;
    }
    for (int a=0;a<p;a+=width) {
      const int end=std::min(p,a+width),len=end*(end+1)/2;
      for (int j=a;j<end;++j)
        for (int s=0;s<columns;++s) {
          w.resize(w.size()+len);
          if (j==u) w[w.size()-len+idx]=s+4;
        }
    }
  }
  for (int i:support) ket[i]=i%2 ? 1. : -.5;
  for (int i:support) {
    for (int s=0;s<states;++s)
      expected[s*rows+i]=ket[i]*(s+1+2*(s+2)+2*(s+3)+4*(s+4)+(s==0 ? 2*3+4*4 : 0));
    for (int j=0;j<p;++j) {
      const int a=std::min(j,u),b=std::max(j,u),row=b*rows+i;
      const auto d=[&](int c,int r){return ex.dot(c*rows+r,ket.data());};
      double e=0.;
      for (size_t l=ex.offsets[row];l<ex.offsets[row+1];++l)
        e+=ex.values[l]*d(a,ex.columns[l]);
      if (a%n==b/n) e-=d(b%n+n*(a/n),i);
      expected[states*rows+j]+=e*2.*ket[i]*(states+4);
    }
  }
  Options opt;
  opt.automatic_streamed_ci=true;
  opt.ozaki2=mixed;
  opt.min_flops=0.;
  Session session(opt);
  CIProjection projection;
  if (!projection.attach(n,rows,slab,0,ex.offsets,ex.columns,ex.values,mixed,nullptr,nullptr,outer))
    throw std::runtime_error("CI streamed attachment failed");
  if (!projection.project_rows(states,width,true,ket.data(),fock.data(),w,out) ||
      !projection.compare(out,expected))
    throw std::runtime_error("CI streamed projection failed");
  double error=0.;
  for (size_t i=0;i<out.size();++i) error=std::max(error,std::abs(out[i]-expected[i]));
  std::cout<<"checked="<<out.size()<<" support="<<support.size()<<" max_abs="<<error<<"\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr<<e.what()<<'\n';
  return 1;
}
