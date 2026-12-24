// SPDX-License-Identifier: GPL-3.0-or-later
// C++17, -O2 -I. Link the SMITH CUDA rdm.o, cuBLAS and cudart.
// check_table_free_rdm TABLE.bgcsf (small real singlet, up to 8 orbitals)
// check_table_free_rdm cas10-10.bgcsf --mixed (sampled high-density check)
#include <src/smith/caspt2/cuda/table_free_rdm.h>
#include <src/smith/caspt2/cuda/device.h>
#include <src/util/cuda/ozaki.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using std::vector;
using bagel::gpu::TableFreeRdm;

namespace {
template<class T> vector<T> read(std::ifstream& f,size_t n) {
  vector<T> a(n);
  if (n && !f.read(reinterpret_cast<char*>(a.data()),n*sizeof(T)))
    throw std::runtime_error("Truncated BGCSF01 file");
  return a;
}

struct Errors {
  double peak=0.;
  size_t checked=0;
  void add(double got,double expected,const char* label) {
    const double diff=std::abs(got-expected);
    if (!(diff<=1.e-11)) throw std::runtime_error(std::string(label)+" mismatch");
    peak=std::max(peak,diff);
    ++checked;
  }
};

int tri(int c) { return c*(c+1)/2; }
} // namespace

int main(int argc,char** argv) try {
  const bool mixed=argc==3 && std::string(argv[2])=="--mixed";
  if (!mixed && argc!=2) throw std::runtime_error("Usage: check_table_free_rdm TABLE.bgcsf [--mixed]");
  const bagel::gpu::ozaki::Policy policy(mixed ? "fast" : "fp64");
  bagel::gpu::Caspt2Device device(0,false,true,int(mixed),policy.setup);
  constexpr int states=3;
  std::ifstream file(argv[1],std::ios::binary);
  const auto h=read<uint64_t>(file,7);
  if (std::string(reinterpret_cast<const char*>(h.data()),8)!="BGCSF01\n" ||
      h[1]<3 || h[1]>(mixed ? 10u : 8u) || h[2]!=h[3] || h[2]>h[1] ||
      h[5]<states || h[5]>(mixed ? 20000u : 2048u) || (mixed && h[5]<16384) ||
      h[6]>(1u<<24)) throw std::runtime_error("Unsupported table");
  const int n=h[1],p=n*n,ne=2*h[2],rows=h[5];
  const auto u=read<uint64_t>(file,rows+1);
  file.seekg(12*u.back(),std::ios::cur);
  const auto ptr=read<uint64_t>(file,p*rows+1);
  const auto col=read<unsigned>(file,h[6]);
  const auto val=read<double>(file,h[6]);
  if (!std::is_sorted(ptr.begin(),ptr.end()) || ptr.back()!=h[6] ||
      std::any_of(col.begin(),col.end(),[&](unsigned i){ return i>=unsigned(rows); }))
    throw std::runtime_error("Invalid E rows");
  auto apply=[&](int pair,int r,const double* x) {
    const int idx=pair*rows+r;
    double sum=0.;
    for (auto a=ptr[idx];a<ptr[idx+1];++a) sum+=val[a]*x[col[a]];
    return sum;
  };
  auto dot=[&](const double* x,const double* y) {
    double sum=0.;
    for (int r=0;r<rows;++r) sum+=x[r]*y[r];
    return sum;
  };
  vector<double> roots(states*rows),fock(p),w(rows),d(states*p*rows),f(p*rows);
  for (int i=0;i<n;++i) for (int j=0;j<=i;++j)
    fock[i+j*n]=fock[j+i*n]=(int((11*i+5*j+3)%31)-15)/32.;
  auto prepare=[&](int phase) {
    for (int s=0;s<states;++s) {
      double* root=roots.data()+s*rows;
      for (int r=0;r<rows;++r)
        root[r]=std::sqrt(2./rows)*std::cos(std::acos(-1.)*(phase+s+1)*(r+.5)/rows);
      for (int a=0;a<p;++a) for (int r=0;r<rows;++r)
        d[(s*p+a)*rows+r]=apply(a,r,root);
    }
  };
  auto weighted=[&](int state) {
    std::fill(w.begin(),w.end(),0.);
    for (int a=0;a<p;++a) for (int r=0;r<rows;++r)
      w[r]+=fock[a]*d[(state*p+a)*rows+r];
  };
  Errors errors;
  auto check=[&](int bw,size_t limit) {
    prepare(0);
    TableFreeRdm op(n,ne,states,rows,roots.data(),limit);
    double projected[states*states];
    op.fock_projection(fock.data(),projected);
    for (int k=0;k<states;++k) {
      weighted(k);
      for (int b=0;b<states;++b)
        errors.add(projected[b+states*k],dot(roots.data()+b*rows,w.data()),"Fock");
    }
    prepare(1);
    op.update(roots.data());
    const int bra=1;
    const auto* db=d.data()+bra*p*rows;
    for (int k=0;k<states;++k) {
      vector<double> one(p),two(p*p);
      op.lower(bra,k,one.data(),two.data());
      const auto* dk=d.data()+k*p*rows;
      for (int a=0;a<p;++a) {
        errors.add(one[a],dot(roots.data()+bra*rows,dk+a*rows),"RDM1");
        for (int b=0;b<p;++b) {
          const double x=dot(db+(a/n+n*(a%n))*rows,dk+b*rows);
          errors.add(two[a+p*b],x-(a/n==b%n ? one[a%n+n*(b/n)] : 0.),"RDM2");
        }
      }
    }
    weighted(bra);
    for (int k=0;k<n;++k) for (int l=0;l<n;++l) for (int r=0;r<rows;++r) {
      double x=apply(k+n*l,r,w.data());
      for (int j=0;j<n;++j) x-=fock[l+j*n]*db[(k+j*n)*rows+r];
      f[(k+n*l)*rows+r]=x;
    }
    // A transition precedes the diagonal to exercise nontrivial panel IDs.
    const vector<const double*> rhs{d.data()+2*p*rows,db,f.data(),d.data()};
    vector<vector<double>> grams;
    for (int c=0;c<p;c+=bw) {
      const int end=std::min(c+bw,p);
      grams.emplace_back(tri(end)*(end-c)*rhs.size(),NAN);
    }
    const size_t slabs=op.higher(bra,{2,1,0},{0,1,0},fock.data(),bw,grams);
    if (limit && slabs<=1) throw std::runtime_error("Constrained test did not split the Gram");
    // Use the opposite action order. Include the padded entries of every
    // original prefix block and sample three rows per b on the large table.
    vector<double> e(rows);
    for (int b=0;b<p;++b) for (int a=0;a<=b;++a) {
      if (mixed && a!=0 && a!=b/2 && a!=b) continue;
      for (int r=0;r<rows;++r) {
        e[r]=apply(b,r,db+a*rows);
        if (a%n==b/n) e[r]-=db[(b%n+n*(a/n))*rows+r];
      }
      for (int c=b/bw*bw;c<p;++c) {
        const int first=c/bw*bw,end=std::min(first+bw,p);
        for (size_t j=0;j<rhs.size();++j) {
          const int idx=tri(b)+a+tri(end)*((end-first)*j+c-first);
          errors.add(grams[c/bw].at(idx),dot(e.data(),rhs[j]+(c/n+n*(c%n))*rows),"RDM34F");
        }
      }
    }
  };
  check(n,0);
  // A short final group and a cap too small to hold all double columns.
  if (!mixed && rows>=175) {
    const int bw=n+1;
    size_t output=0;
    for (int l=0;l<p;l+=bw) {
      const int u=std::min(l+bw,p);
      output+=tri(u)*(u-l)*4;
    }
    const size_t limit=8*(output+rows+p+size_t(rows)*n+128*(8*p+tri(p)-tri(p-n)))+(256u<<10);
    check(bw,limit);
  }
  try {
    TableFreeRdm tiny(n,ne,states,rows,roots.data(),1);
    throw std::logic_error("Ignored RDM cap");
  } catch (const std::runtime_error& e) {
    if (std::string(e.what()).find("Insufficient memory")==std::string::npos) throw;
  }
  std::cout<<"table_free_rdm rows="<<rows<<" sampled="<<mixed<<" checked="<<errors.checked
           <<" failed=0 max_abs="<<errors.peak<<" budget_rejected=1\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr<<e.what()<<'\n';
  return 1;
}
