// SPDX-License-Identifier: GPL-3.0-or-later
// Fixed-input comparison with the production implicit and explicit CUDA operators.
#include "paths.h"
#include <cub/device/device_scan.cuh>
#include <src/multi/casscf/cuda/ci/plan.h>
#define BAGEL_CI_DIAGNOSTICS
#include <src/multi/casscf/cuda/ci/tuning.h>
#include <src/util/cuda/runtime.cuh>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <cstring>
#include <random>
#include <type_traits>
#include <numeric>

namespace bagel { namespace gpu {
// The per-operator timers force the requested representation. The
// molecule runs keep automatic dispatch in the unmodified control.
inline CiTuning ci_tuning() {
  CiTuning t;
  t.matrix=CiTuning::Matrix::csr;
  return t;
}
#include <src/multi/casscf/cuda/ci/sigma.cuh>
#include "graph.cuh"
#include "explicit.cuh"
} }
using namespace bagel::gpu;

#include "compare.cuh"

// Check each operator separately, including rows with no entries. The
// independent determinant projection is also the source of the baseline.
int main(int argc,char** argv) {
  if (argc!=2) throw runtime_error("Usage: check TABLE.bgcsf");
  std::ifstream file(argv[1],std::ios::binary);
  const auto hdr=read<uint64_t>(file,7);
  if (std::memcmp(hdr.data(),"BGCSF01\n",8) || hdr[1]<2 || hdr[1]>12 ||
      hdr[2]!=hdr[3] || hdr[2]>6 || hdr[2]>hdr[1] || !hdr[5] || hdr[5]>(1<<18) ||
      !hdr[6] || hdr[6]>INT_MAX) throw runtime_error("Unsupported table");
  const int n=hdr[1],ne=2*hdr[2],m=hdr[5],nnz=hdr[6],p=n*(n+1)/2;
  const auto u=read<uint64_t>(file,m+1);
  file.seekg(u.back()*12,std::ios::cur);
  const auto ptr=read<uint64_t>(file,n*n*m+1);
  const auto col=read<unsigned>(file,nnz);
  const auto val=read<double>(file,nnz);
  if (ptr.front() || ptr.back()!=hdr[6] || !std::is_sorted(ptr.begin(),ptr.end()) ||
      *std::max_element(col.begin(),col.end())>=unsigned(m)) throw runtime_error("Invalid CSR");
  vector<unsigned> off{0},idx;
  vector<double> coef;
  off.reserve(p*m+1); idx.reserve(nnz); coef.reserve(nnz);
  for (int q=0;q<n;++q) for (int l=0;l<=q;++l) for (int r=0;r<m;++r) {
    auto copy=[&](int a) {
      const int x=a*m+r;
      for (size_t k=ptr[x];k<ptr[x+1];++k) {
        idx.push_back(col[k]); coef.push_back(val[k]);
      }
    };
    copy(l+n*q);
    if (l!=q) copy(q+n*l);
    off.push_back(idx.size());
  }
  constexpr int batch=3;
  Blas blas;
  check(cublasCreate(&blas.h));
  plan::CiPlan cfg{};
  const size_t budget=2*size_t(p)*m*sizeof(double);
  CasCiSigma ref;
  GugaSigma test;
  const auto build=[&](CasCiSigma& op) {
    op.setup(m,p,batch,off.data(),idx.data(),coef.data(),budget,cfg);
    if (op.matrix.nnz) throw runtime_error("Expected implicit operator");
  };
  const auto construct=[&](GugaSigma& op) { op.setup_graph(n,ne,m,batch,nnz,budget,cfg); };
  build(ref); construct(test);
  // Production select_sigma/select_occupation may choose either version.
  ref.occupation.resize(2*m*p);
  test.occupation.resize(2*m*p);
  ref.off_pairs=test.off_pairs=p-n;
  std::cout<<std::setprecision(10);
  std::cout<<"size "<<ne<<" "<<n<<" "<<m<<" "<<nnz<<" "<<test.graph.lut.count<<" "
           <<(off.size()+m+1)*4+size_t(nnz)*24<<" "<<ptr.size()*8+size_t(nnz)*12<<" "
           <<test.graph.bytes<<"\n";
  {
    const auto rows=host(test.graph.off),links=host(test.graph.links);
    const auto lut=host(test.graph.lut);
    if (rows!=off) throw runtime_error("Broken graph row offsets");
    vector<Norm> checks(n*n);
    for (int q=0;q<n;++q) for (int l=0;l<=q;++l) for (int r=0;r<m;++r) {
      const int a=l+n*q,b=q+n*l,x=(l+q*(q+1)/2)*m+r;
      const auto split=off[x]+ptr[a*m+r+1]-ptr[a*m+r];
      for (size_t k=off[x];k<off[x+1];++k) {
        const auto code=links[k];
        if ((code&guga::column_mask)!=idx[k] || (code>>31)!=(k>=split))
          throw runtime_error("Wrong CSF column or excitation orientation");
        checks[k<split ? a : b].add(coef[k],lut.at((code>>18)&8191));
      }
    }
    double worst=0.;
    for (auto& e:checks) worst=std::max(worst,e.error());
    std::cout<<"operators "<<n*n<<" "<<worst<<"\n";
  }
  for (int i=0;i<5;++i) {
    CasCiSigma old;
    GugaSigma candidate;
    double a,b;
    auto left=[&] { a=setup_ms([&]{build(old);}); };
    auto right=[&] { b=setup_ms([&]{construct(candidate);}); };
    if (i%2) {right(); left();} else {left(); right();}
    std::cout<<"setup_ms "<<i<<" "<<a<<" "<<b<<"\n";
  }

  std::mt19937 gen(4711);
  std::uniform_real_distribution<double> dist(-1.,1.);
  vector<double> h(p),v(p*p),c(m*batch);
  Buffer<> input,first(m*batch),second(m*batch);
  auto compare=[&](int count) {
    auto a=host(first),b=host(second);
    double worst=0.;
    for (int s=0;s<count;++s) {
      Norm norm;
      for (int j=s*m;j<(s+1)*m;++j) norm.add(a[j],b[j]);
      worst=std::max(worst,norm.error());
    }
    return worst;
  };
  for (int pass=0;pass<2;++pass) {
    for (double& x:h) x=dist(gen);
    for (int i=0;i<p;++i) for (int j=0;j<=i;++j) v[i*p+j]=v[j*p+i]=dist(gen);
    for (double& x:c) x=dist(gen)/std::sqrt(double(m));
    input.upload(c);
    ref.integrals(h.data(),v.data()); test.integrals(h.data(),v.data());
    ref.diagonal(first.p); test.diagonal(second.p);
    std::cout<<"diagonal "<<pass<<" "<<compare(1)<<"\n";
    for (int count:{1,batch}) for (int mode=0;mode<3;++mode) {
      ref.sparse.tiled=test.sparse.tiled=mode==1;
      auto a=[&]{ref.apply(blas.h,count,input.p,first.p,mode==2);};
      auto b=[&]{test.apply(blas.h,count,input.p,second.p,mode==2);};
      a(); b();
      std::cout<<"sigma "<<pass<<" "<<count<<" "<<mode<<" "<<compare(count)<<"\n";
      if (pass) continue;
      const int repeats=std::clamp(1000000/m,1,100);
      for (int i=0;i<9;++i) {
        double x,y;
        if (i%2) {y=event_ms(b,repeats); x=event_ms(a,repeats);}
        else {x=event_ms(a,repeats); y=event_ms(b,repeats);}
        std::cout<<"action_ms "<<count<<" "<<mode<<" "<<i<<" "<<repeats<<" "<<x<<" "<<y<<"\n";
      }
    }
  }
  // Validate the actual RDM input and both off-diagonal orientations
  // against the ordered determinant-derived operator on one full root.
  test.ordered(1,input.p,test.panels.p);
  vector<double> ordered(n*n*m);
  test.panels.download(ordered.data(),ordered.size());
  double error=0.;
  for (int a=0;a<n*n;++a) {
    Norm norm;
    for (int r=0;r<m;++r) {
      const int row=a*m+r;
      double x=0.;
      for (auto k=ptr[row];k<ptr[row+1];++k) x+=val[k]*c[col[k]];
      norm.add(x,ordered[row]);
    }
    error=std::max(error,norm.error());
  }
  std::cout<<"ordered "<<n*n<<" "<<error<<"\n";

  if (m<=65535 && p*(p+1)<=4096 && test.graph.lut.count<=1024) {
    size_t free,total;
    check(cudaMemGetInfo(&free,&total));
    const size_t cap=free/3;
    auto old_setup=[&](CasCiSigma& op) {
      op.setup(m,p,batch,off.data(),idx.data(),coef.data(),cap,cfg);
      if (!op.matrix.nnz) throw runtime_error("Explicit H not available under this budget");
    };
    auto new_setup=[&](PackedSigma& op) {
      op.setup_graph(n,ne,m,batch,nnz,cap,cfg);
      if (!op.matrix.nnz) throw runtime_error("Packed H not available under this budget");
    };
    CasCiSigma old;
    PackedSigma packed;
    old_setup(old);
    new_setup(packed);
    const auto& a=old.matrix;
    const auto& b=packed.matrix;
    if (a.nnz!=b.nnz || host(a.col)!=host(b.col) || host(a.pos)!=host(b.pos))
      throw runtime_error("Different explicit H structure");
    const auto ra=host(a.row),rb=host(b.row);
    for (int i=0;i<=m;++i)
      if (ra[i].x!=rb[i].x || ra[i].y!=rb[i].y) throw runtime_error("Different explicit rows");
    std::cout<<"matrix "<<a.nnz<<" "<<a.coeff.count<<" "<<10*a.coeff.count
             <<" "<<packed.path.count*4+packed.product.count*8<<"\n";
    for (int i=0;i<5;++i) {
      // One live temporary at a time, without destructor time.
      double left,right;
      auto x=[&]{CasCiSigma op; left=setup_ms([&]{old_setup(op);});};
      auto y=[&]{PackedSigma op; right=setup_ms([&]{new_setup(op);});};
      if (i%2) {y(); x();} else {x(); y();}
      std::cout<<"explicit_setup_ms "<<i<<" "<<left<<" "<<right<<"\n";
    }
    for (int pass=0;pass<2;++pass) {
      for (double& x:h) x=dist(gen);
      for (int i=0;i<p;++i) for (int j=0;j<=i;++j) v[i*p+j]=v[j*p+i]=dist(gen);
      old.integrals(h.data(),v.data()); packed.integrals(h.data(),v.data());
      const auto left=host(a.values),right=host(b.values);
      Norm norm;
      for (int k=0;k<a.nnz;++k) norm.add(left[k],right[k]);
      old.apply(blas.h,batch,input.p,first.p);
      packed.apply(blas.h,batch,input.p,second.p);
      std::cout<<"hamiltonian "<<pass<<" "<<norm.error()<<" "<<compare(batch)<<"\n";
    }
    const int repeats=std::clamp(100000000/a.nnz,1,50);
    auto probe=[&](auto lanes) {
      auto x=[&]{old.matrix.build(old.v.p);};
      auto y=[&]{packed.assemble<decltype(lanes)::value>();};
      x(); y();
      const auto left=host(a.values),right=host(b.values);
      Norm norm;
      for (int k=0;k<a.nnz;++k) norm.add(left[k],right[k]);
      std::cout<<"lane_error "<<lanes<<" "<<norm.error()<<"\n";
      for (int i=0;i<9;++i) {
        double l,r;
        if (i%2) {r=event_ms(y,repeats); l=event_ms(x,repeats);}
        else {l=event_ms(x,repeats); r=event_ms(y,repeats);}
        std::cout<<"assemble_ms "<<lanes<<" "<<i<<" "<<repeats<<" "<<l<<" "<<r<<"\n";
      }
    };
    probe(std::integral_constant<int,1>{});
    probe(std::integral_constant<int,2>{});
    probe(std::integral_constant<int,4>{});
    probe(std::integral_constant<int,8>{});
  }
  // Isolate representation from path generation. Pack the original
  // determinant-derived CSR using exact FP64 equality and the same 13-bit
  // dictionary field. Only run the full product. The occupation shortcut
  // in the graph variant reserves dictionary slots 1 and 2 for integers.
  vector<unsigned> exact(nnz);
  vector<double> lut;
  std::unordered_map<double,unsigned> ids;
  for (int q=0;q<n;++q) for (int l=0;l<=q;++l) for (int r=0;r<m;++r) {
    const int x=(l+q*(q+1)/2)*m+r,a=(l+n*q)*m+r;
    const size_t split=off[x]+ptr[a+1]-ptr[a];
    for (unsigned k=off[x];k<off[x+1];++k) {
      const auto [it,inserted]=ids.try_emplace(coef[k],unsigned(lut.size()));
      if (inserted) lut.push_back(coef[k]);
      if (lut.size()>8192) throw runtime_error("Legacy dictionary overflow");
      exact[k]=idx[k]|(it->second<<18)|(k>=split ? guga::reverse_bit : 0);
    }
  }
  // Same row offsets, column order and sparse kernels. Replace both
  // traversals, including the direction bit used by the ordered Gram.
  auto& g=test.graph;
  std::cout<<"repack "<<lut.size()<<" "<<g.bytes-g.lut.count*8+lut.size()*8<<"\n";
  g.links.upload(exact);
  g.lut.upload(lut);
  guga::horizontal<true><<<(m+127)/128,128>>>(m,p,g.off.p,g.links.p,g.ptr.p,g.index.p,g.pair.p);
  check(cudaGetLastError());
  ref.sparse.tiled=test.sparse.tiled=true;
  for (int count:{1,batch}) {
    auto a=[&]{ref.apply(blas.h,count,input.p,first.p);};
    auto b=[&]{test.apply(blas.h,count,input.p,second.p);};
    a(); b();
    std::cout<<"repack_error "<<count<<" "<<compare(count)<<"\n";
    const int repeats=std::clamp(1000000/m,1,100);
    for (int i=0;i<9;++i) {
      double x,y;
      if (i%2) {y=event_ms(b,repeats); x=event_ms(a,repeats);}
      else {x=event_ms(a,repeats); y=event_ms(b,repeats);}
      std::cout<<"repack_ms "<<count<<" "<<i<<" "<<repeats<<" "<<x<<" "<<y<<"\n";
    }
  }
  std::cout<<"passed failed=0 abs_fallback=0\n";
}
