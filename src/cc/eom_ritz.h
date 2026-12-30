// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/cc/eom.h>
#include <src/util/f77.h>
#include <numeric>

extern "C" void dgeev_(const char*,const char*,const int*,double*,const int*,double*,double*,
                       double*,const int*,double*,const int*,double*,const int*,int*);

namespace bagel { namespace cc { namespace eom {

// Diagonalize a low-gap window of the spin-adapted CIS matrix. This limits
// startup work only. All subsequent sigma products include the full space.
std::vector<double> guess(size_t o,size_t v,const double* eps,const double* ovov,
                          const double* oovv,int count,bool packed_oovv) {
  const size_t x=o*v;
  const int n=std::min<size_t>(x,std::max(256,count));
  std::vector<int> idx(x);
  std::iota(idx.begin(),idx.end(),0);
  auto gap=[&](int p){return eps[o+p%v]-eps[p/v];};
  std::partial_sort(idx.begin(),idx.begin()+n,idx.end(),
      [&](int i,int j){return gap(i)!=gap(j) ? gap(i)<gap(j) : i<j;});
  std::vector<double> h(n*n), w(n), work(64*n);
  for(int j=0;j<n;++j) {
    const size_t jb=idx[j], b=jb%v;
    for(int i=0;i<=j;++i) {
      const size_t ia=idx[i], a=ia%v;
      const auto pair=[](size_t a,size_t b) {return pairs(std::max(a,b))+std::min(a,b);};
      const auto idx2=packed_oovv ? pair(ia/v,jb/v)*pairs(v)+pair(a,b) : ((ia/v*o+jb/v)*v+a)*v+b;
      h[i+n*j]=2*ovov[ia*x+jb]-oovv[idx2]
                +(i==j ? gap(ia) : 0.);
    }
  }
  int info=0;
  dsyev_("V","U",n,h.data(),n,w.data(),work.data(),work.size(),info);
  if (info) throw std::runtime_error("EOM CIS guess failed");
  std::vector<double> seeds(count*x);
  for(int k=0;k<count;++k)
    for(int i=0;i<n;++i) seeds[k*x+idx[i]]=h[k*n+i];
  return seeds;
}

// G is the *unsymmetrized*, column-major projection V^T A V. Keep both
// real basis vectors of a complex conjugate pair, even across the cutoff.
Ritz project(std::vector<double> G,int n,int roots) {
  std::vector<double> re(n), im(n), vr(n*n), work(128*n);
  int info=0, one=1, len=work.size();
  double unused=0;
  if (!std::all_of(G.begin(),G.end(),[](double a){return std::isfinite(a);}))
    throw std::runtime_error("Nonfinite EOM projection");
  dgeev_("N","V",&n,G.data(),&n,re.data(),im.data(),&unused,&one,vr.data(),&n,work.data(),&len,&info);
  if (info) throw std::runtime_error("EOM projected eigensolver failed");
  std::vector<int> order;
  for(int i=0;i<n;++i) {
    if (!std::isfinite(re[i]) || !std::isfinite(im[i]))
      throw std::runtime_error("Nonfinite EOM Ritz value");
    if (im[i]>=0) order.push_back(i);
  }
  std::stable_sort(order.begin(),order.end(),[&](int i,int j){return re[i]<re[j];});
  Ritz result;
  for(int i:order) {
    for(int j=i;j<=i+(im[i]!=0);++j) {
      result.omega.push_back(re[j]);
      result.imag.push_back(im[j]);
      result.coeff.insert(result.coeff.end(),vr.begin()+j*n,vr.begin()+(j+1)*n);
    }
    if (int(result.omega.size())>=roots) break;
  }
  return result;
}

// Right Ritz vectors are normalized, but not mutually orthogonal.
// Solve for their duals to update several frequencies simultaneously.
static Vector dual_basis(const Vector& rows,int n) {
  const int k=rows.size()/n;
  Vector g(k*k),inv(k*k),dual(k*n);
  for (int i=0;i<k;++i) {
    inv[i*k+i]=1.;
    for (int j=0;j<k;++j)
      g[i*k+j]=ddot_(n,rows.data()+i*n,1,rows.data()+j*n,1);
  }
  std::vector<int> piv(k);
  int info=0;
  dgesv_(k,k,g.data(),k,piv.data(),inv.data(),k,info);
  if (info || !std::all_of(inv.begin(),inv.end(),[](double x){return std::abs(x)<1.e12;}))
    throw std::runtime_error("EOM-CC3 dependent right Ritz block");
  dgemm_("N","N",n,k,k,1.,rows.data(),n,inv.data(),k,0.,dual.data(),n);
  return dual;
}

// Match the new folded images without changing the preceding ones.
// Project the previous directions off C and use their duals to cancel
// the old components of D. Then C D^T=I and C_old D^T=0. A frequency
// change alone need not give an independent secant.
Vector secant_basis(const Ritz& r,int n,const Vector& previous,int old,double tol,int& accepted) {
  Vector dual=dual_basis(r.coeff,n);
  if (!old) return dual;
  const int k=r.omega.size();
  Vector projected,overlap;
  std::vector<int> retained;
  for (int i=0;i<k;++i) {
    Vector v(n),b(k);
    std::copy_n(previous.data()+i*old,old,v.data());
    if (std::abs(ddot_(n,v.data(),1,v.data(),1)-1.)>1.e-9) continue;
    for (int j=0;j<k;++j) b[j]=ddot_(n,v.data(),1,dual.data()+j*n,1);
    for (int pass=0;pass<2;++pass) for (int j=0;j<k;++j) {
      const double a=ddot_(n,v.data(),1,dual.data()+j*n,1);
      daxpy_(n,-a,r.coeff.data()+j*n,1,v.data(),1);
    }
    const double norm=std::sqrt(ddot_(n,v.data(),1,v.data(),1));
    if (!(norm>std::max(1.e-9,tol))) continue;
    retained.push_back(i);
    for (double t:v) projected.push_back(t/norm);
    for (double a:b) overlap.push_back(a/norm);
  }
  if (retained.empty()) return dual;
  Vector z;
  try { z=dual_basis(projected,n); }
  catch (const std::runtime_error&) { return dual; }
  Vector result=dual;
  for (int j=0;j<k;++j) {
    double* d=result.data()+j*n;
    for (size_t i=0;i<retained.size();++i)
      daxpy_(n,-overlap[i*k+j],z.data()+i*n,1,d,1);
    if (!(ddot_(n,d,1,d,1)<1.e18)) return dual;
    for (int i:retained)
      if (!(std::abs(ddot_(old,d,1,previous.data()+i*old,1))<1.e-6)) return dual;
    for (int i=0;i<k;++i)
      if (!(std::abs(ddot_(n,d,1,r.coeff.data()+i*n,1)-(i==j))<1.e-6)) return dual;
  }
  ++accepted;
  return result;
}

// Return an orthonormal set spanning the Ritz vectors. Transform both V
// and AV by the same coefficients on restart, without repeating sigma.
Vector ritz_basis(const Ritz& r,int n,int limit,const Vector& previous,int old) {
  // Also retain independent components of the previous approximations.
  // This keeps search directions for clustered roots across short restarts.
  Vector a;
  const int k=r.omega.size();
  auto append=[&](const double* col,int length,bool required) {
    const int m=a.size()/n;
    if (m>=limit) return;
    Vector t(n);
    std::copy_n(col,length,t.data());
    double* x=t.data();
    for(int pass=0;pass<2;++pass)
      for(int j=0;j<m;++j) {
        const double* y=a.data()+j*n;
        daxpy_(n,-ddot_(n,x,1,y,1),y,1,x,1);
      }
    const double norm=std::sqrt(ddot_(n,x,1,x,1));
    if (!required && norm<1.e-9) return;
    if (!(norm>1.e-12)) throw std::runtime_error("EOM linearly dependent Ritz vectors");
    for(int j=0;j<n;++j) a.push_back(x[j]/norm);
  };
  for(int i=0;i<k;++i) append(r.coeff.data()+i*n,n,true);
  if (old)
    for(size_t j=0;j<previous.size();j+=old) append(previous.data()+j,old,false);
  return a;
}

// Rank-revealing orthogonalization of a short block. Normalize the
// candidate columns first so small, nearly converged residuals compete
// on the same scale. A second pass in the long-vector space follows.
std::vector<double> whiten(std::vector<double> gram,int n) {
  std::vector<double> scale(n), eig(n), work(64*n), coeff;
  for(int i=0;i<n;++i) {
    double d=gram[i*n+i];
    if (!(d>=0 && std::isfinite(d))) throw std::runtime_error("Invalid EOM correction norm");
    scale[i]=d>1.e-28 ? 1./std::sqrt(d) : 0.;
  }
  for(int j=0;j<n;++j)
    for(int i=0;i<=j;++i) gram[i+j*n]*=scale[i]*scale[j];
  int info=0;
  dsyev_("V","U",n,gram.data(),n,eig.data(),work.data(),work.size(),info);
  if (info) throw std::runtime_error("EOM correction orthogonalization failed");
  for(int j=n-1;j>=0 && eig[j]>1.e-10;--j)
    for(int i=0;i<n;++i) coeff.push_back(gram[i+j*n]*scale[i]/std::sqrt(eig[j]));
  return coeff;
}

} } }
