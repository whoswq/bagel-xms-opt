// SPDX-License-Identifier: GPL-3.0-or-later
// Link with cuda_caspt2_fock.o, cuBLAS and cudart. The reference whitens
// each AO pair before either MO transform and uses only scalar host loops.
#include <src/smith/caspt2/cuda/fock.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace bagel { namespace gpu {
// The raw-input test must never need a CASSCF store.
const double* caspt2_whitened(CasDF&,bool&) {
  throw std::logic_error("unexpected resident DF lookup");
}
} }

namespace {
using bagel::gpu::Caspt2Fock;
using Vector=std::vector<double>;
int checked=0,failed=0,absolute=0,rejected=0;
double max_abs=0.,max_rel=0.;

void compare(const char* name,const Vector& x,const Vector& y) {
  if (x.size()!=y.size()) throw std::logic_error("shape mismatch");
  double aa=0.,bb=0.,dd=0.;
  for (size_t i=0;i<x.size();++i) {
    aa+=x[i]*x[i];
    bb+=y[i]*y[i];
    dd+=(x[i]-y[i])*(x[i]-y[i]);
  }
  const double err=std::sqrt(dd),scale=std::sqrt(std::max(aa,bb));
  ++checked;
  if (!std::isfinite(aa+bb+dd) || err>1.e-12*std::max(1.,scale)) {
    ++failed;
    std::cerr << name << " count=" << x.size() << " error=" << err << " scale=" << scale << '\n';
  } else if (err>1.e-12*scale) ++absolute;
  max_abs=std::max(max_abs,err);
  if (scale) max_rel=std::max(max_rel,err/scale);
}

// Orthogonal, non-symmetric rotation of adjacent columns.
void rotate(double* x,int n,int cols) {
  for (int j=1;j<cols;++j)
    for (int i=0;i<n;++i) {
      const int k=i+n*j;
      const double a=x[k-n],b=x[k];
      x[k-n]=.8*a+.6*b;
      x[k]=.8*b-.6*a;
    }
}

void test(int n,int q,int c,int a,int core,bool turn,const std::vector<int>& tiles) {
  const int nn=n*n,o=c+a,virt=n-o-1,ext=a+virt; // drop the last virtual after rotation
  std::mt19937 rng(2004+n);
  std::uniform_real_distribution<double> random(-.15,.15);
  auto symmetric=[&](int dim,double diag) {
    Vector m(dim*dim);
    for (int j=0;j<dim;++j)
      for (int i=0;i<=j;++i)
        m[i+j*dim]=m[j+i*dim]=(i==j ? diag : 0.)+random(rng)/dim;
    return m;
  };
  const auto metric=symmetric(q,1.),h=symmetric(n,-1.),weight=symmetric(a,.6);
  Vector raw(nn*q),coeff(nn),weighted(n*a),rotation(c*c);
  for (int j=0;j<n;++j)
    for (int i=0;i<=j;++i)
      for (int p=0;p<q;++p)
        raw[p+q*(i+n*j)]=raw[p+q*(j+n*i)]=random(rng);
  for (auto& t:coeff) t=random(rng);
  for (int j=0;j<a;++j)
    for (int k=0;k<a;++k)
      for (int i=0;i<n;++i) weighted[i+n*j]+=coeff[i+n*(c+k)]*weight[k+a*j];
  Vector rotated=coeff;
  if (turn) {
    for (int i=0;i<c;++i) rotation[i+c*i]=1.;
    rotate(rotation.data(),c,c);
    rotate(rotated.data(),n,c);
    rotate(rotated.data()+n*o,n,n-o);
  }

  Vector closed=h,full(nn),corrected(nn),factors(q*(o-core)*ext);
  for (int p=0;p<q;++p) {
    Vector l(nn);
    for (int ij=0;ij<nn;++ij)
      for (int r=0;r<q;++r) l[ij]+=metric[p+q*r]*raw[r+q*ij];
    auto project=[&](const double* x,int cols) {
      Vector y(n*cols);
      for (int k=0;k<cols;++k)
        for (int j=0;j<n;++j)
          for (int i=0;i<n;++i) y[i+n*k]+=l[i+n*j]*x[j+n*k];
      return y;
    };
    auto add=[&](Vector& f,const double* x,int cols,bool correction) {
      const auto y=project(x,cols);
      double rho=0.;
      for (int k=0;k<n*cols;++k) rho+=x[k]*y[k];
      for (int j=0;j<n;++j)
        for (int i=0;i<n;++i) {
          double exchange=0.;
          for (int k=0;k<cols;++k) exchange+=y[i+n*k]*y[j+n*k];
          f[i+n*j]+=correction ? -.5*exchange : 2.*rho*l[i+n*j]-exchange;
        }
    };
    add(closed,coeff.data(),c,false);
    add(full,weighted.data(),a,false);
    add(corrected,coeff.data()+n*c,a,true);
    // Transform the external index first, then project the already rotated
    // occupied columns in the physical order consumed by K2ext.
    const auto right=project(rotated.data()+n*c,ext);
    int first=core,col=0;
    for (int t:tiles) {
      for (int j=0;j<ext;++j)
        for (int i=first;i<first+t;++i,++col)
          for (int k=0;k<n;++k) factors[p+q*col]+=rotated[k+n*i]*right[k+n*j];
      first+=t;
    }
  }
  for (int i=0;i<nn;++i) {
    full[i]+=closed[i];
    corrected[i]+=closed[i];
  }

  const double nan=std::numeric_limits<double>::quiet_NaN();
  Vector dc(nn,nan),df(nn,nan),dh(nn,nan),b(factors.size(),nan);
  auto build=[&](Caspt2Fock& op) {
    op.build(coeff.data(),weighted.data(),h.data(),dc.data(),df.data(),dh.data());
  };
  Caspt2Fock op(q,n,c,a,raw.data(),metric.data(),nullptr,0);
  build(op);
  compare("closed",closed,dc);
  compare("fock1",full,df);
  compare("cfock",corrected,dh);
  if (!op.factors(rotated.data(),core,virt,tiles,turn ? rotation.data() : nullptr) ||
      op.bytes()!=b.size()*sizeof(double)) throw std::runtime_error("invalid device factors");
  op.download(b.data());
  compare("factors",factors,b);
  try {
    Caspt2Fock tiny(q,n,c,a,raw.data(),metric.data(),nullptr,1);
    build(tiny);
    throw std::logic_error("accepted insufficient budget");
  } catch (const std::runtime_error& e) {
    if (std::string(e.what())!="budget") throw;
    ++rejected;
  }
}
} // namespace

int main() {
  test(10,17,2,3,1,false,{1,2,1});
  test(23,31,7,4,2,true,{2,3,1,3});
  test(35,67,9,6,0,true,{1,4,6,4}); // tile crosses the closed/active boundary
  test(37,73,11,5,4,false,{4,3,2,3});
  std::cout << "checked=" << checked << " failed=" << failed << " abs_fallback=" << absolute
            << " max_abs=" << max_abs << " max_relative=" << max_rel
            << " budget_rejected=" << rejected << std::endl;
  return failed!=0;
}
