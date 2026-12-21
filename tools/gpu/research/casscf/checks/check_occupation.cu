// SPDX-License-Identifier: GPL-3.0-or-later
// Standalone FP64 check of the compact implicit CI Hamiltonian action.
#include <src/multi/casscf/cuda/ci/plan.h>
#include <src/multi/casscf/cuda/ci/tuning.h>
#include <src/util/cuda/runtime.cuh>
#include <cmath>
#include <cstdint>
#include <iostream>

namespace bagel { namespace gpu {
#include <src/multi/casscf/cuda/ci/sigma.cuh>
} }

using namespace bagel::gpu;

int main() {
  constexpr int rows=521,states=8;
  int checked=0,failed=0,absolute=0;
  double worst=0.;
  for (int n:{10,12}) {
    const int p=n*(n+1)/2;
    vector<uint32_t> off{0},col;
    vector<double> val;
    // Diagonal pairs include zero, single and repeated self links.
    // Other pairs may share a target. Both strip widths have odd tails
    // in the CSF dimension, and one has a partial final orbital strip.
    for (int q=0;q<n;++q) for (int l=0;l<=q;++l)
      for (int i=0;i<rows;++i) {
        if (l==q) {
          for (int t=0;t<(q+i)%3;++t) { col.push_back(i); val.push_back(1.); }
        } else if ((i+q+l)%5) {
          col.push_back((rows+q-l-i)%rows);
          val.push_back(std::sin(i+.23*l+q));
        }
        off.push_back(col.size());
      }
    plan::CiPlan plan{};
    plan.device.fp64=100.;
    const size_t budget=2*size_t(p)*rows*sizeof(double);
    CasCiSigma op;
    op.setup(rows,p,states,off.data(),col.data(),val.data(),budget,plan);
    if (op.off_pairs!=p-n) throw runtime_error("implicit CI shortcut unavailable");
    op.occupation.resize(2*size_t(p)*rows);
    Buffer<> input,output(rows*states);
    vector<double> c(rows*states),h(p),v(p*p),actual(rows*states);
    for (int pass=0;pass<2;++pass) {
      for (int i=0;i<p;++i) h[i]=std::cos(i*.19+pass);
      // Nonsymmetric entries expose transposition mistakes in either cross term.
      for (int i=0;i<p*p;++i) v[i]=std::sin(i*.33+pass);
      op.integrals(h.data(),v.data());
      for (int count=1;count<=states;++count) {
        for (int i=0;i<rows*count;++i) c[i]=std::sin(.071*i+count);
        input.upload(c);
        op.apply(nullptr,count,input.p,output.p,true);
        output.download(actual.data(),rows*count);
        for (int s=0;s<count;++s) {
          vector<double> b(p*rows),w(p*rows),expected(rows);
          for (int i=0;i<p*rows;++i) {
            for (unsigned k=off[i];k<off[i+1];++k) b[i]+=val[k]*c[col[k]+s*rows];
            expected[i%rows]+=b[i]*h[i/rows];
          }
          for (int a=0;a<p;++a) for (int j=0;j<p;++j)
            for (int i=0;i<rows;++i) w[i+a*rows]+=.5*b[i+j*rows]*v[j+p*a];
          for (int i=0;i<p*rows;++i)
            for (unsigned k=off[i];k<off[i+1];++k)
              expected[i%rows]+=val[k]*w[col[k]+(i/rows)*rows];
          double cpu=0.,gpu=0.,err=0.;
          for (int i=0;i<rows;++i) {
            cpu=std::hypot(cpu,expected[i]);
            gpu=std::hypot(gpu,actual[s*rows+i]);
            err=std::hypot(err,expected[i]-actual[s*rows+i]);
          }
          const double relative=1.e-12*std::max(cpu,gpu);
          const bool ok=std::isfinite(err) && std::isfinite(cpu) && std::isfinite(gpu)
                     && err<=std::max(1.e-12,relative);
          worst=std::max(worst,err);
          ++checked;
          failed+=!ok;
          absolute+=ok && err>relative;
        }
      }
    }
    CasCiSigma invalid,limited;
    limited.setup(rows,p,states,off.data(),col.data(),val.data(),budget-1,plan);
    col[0]=(col[0]+1)%rows;
    invalid.setup(rows,p,states,off.data(),col.data(),val.data(),budget,plan);
    if (invalid.off_pairs || limited.off_pairs) throw runtime_error("missing CI fallback");
  }
  std::cout<<"checked="<<checked<<" max_norm_error="<<worst
           <<" failed="<<failed<<" abs_fallback="<<absolute<<'\n';
  return failed!=0;
}
