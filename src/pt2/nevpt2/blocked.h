// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <src/util/f77.h>
#include <src/pt2/nevpt2/cuda/external.h>

namespace bagel { namespace nevpt2_cpu {

inline double dot(int n, const double* x, const double* y) {
  double value=0.;
  for (int i=0;i<n;++i) value+=x[i]*y[i];
  return value;
}

// Whitened DF columns are contiguous in Q. Avoid a separate matrix and
// BLAS invocation for each (r,s) or (i,r,s). Traverse the upper triangle
// once, keeping both exchange orientations live until the denominator.
inline std::array<double,5> external(const gpu::Nevpt2ExternalInput& in) {
  const int a=in.nact, p=a*a, v=in.nvirt, o=in.nclosed, q=in.naux;
  const double *eo=in.oeig, *ev=in.veig;
  const int tile=std::min(v,in.tile>0 ? in.tile : 128);
  auto vi=[&](int i,int r){return in.vi+size_t(q)*(size_t(i)*v+r);};
  auto va=[&](int r){return in.va+size_t(q)*a*r;};
  auto ia=[&](int i){return in.ia+size_t(q)*a*i;};
  auto df=[&](int m,int n,const double* x,const double* y,double* out){
    dgemm_("T","N",m,n,q,1.,x,q,y,q,0.,out,m);
  };
  std::array<double,5> e{};
  const size_t cap=std::max({size_t(a)*tile*tile,size_t(p)*std::max(o,v),size_t(a)*v});
  std::vector<double> x(cap),y(cap),z(cap);
  // a^2 by (i+1) or (r+1). The diagonal weight precedes the norm test.
  auto pairs=[&](int i,bool hole) {
    const double* b=hole ? ia(0) : va(0);
    const double* eps=hole ? eo : ev;
    df(a,a*(i+1),b+size_t(q)*a*i,b,x.data());
    const char* op=hole ? "N" : "T";
    dgemm_(op,"N",p,i+1,p,1.,hole ? in.hrdm2 : in.rdm2,p,x.data(),p,0.,y.data(),p);
    dgemm_(op,"N",p,i+1,p,1.,hole ? in.kmatp2 : in.kmat2,p,x.data(),p,0.,z.data(),p);
    for (int j=0;j<=i;++j) {
      const double w=i==j ? .5 : 1.;
      const double norm=w*dot(p,&x[p*j],&y[p*j]);
      if (std::abs(norm)>in.norm_thresh) {
        const double den=w*dot(p,&x[p*j],&z[p*j]);
        e[hole ? 3 : 4]+=norm/(hole ? -den/norm+eps[i]+eps[j] : den/norm-eps[i]-eps[j]);
      }
    }
  };
  for (int r=0;r<v;++r) pairs(r,false);
  for (int i=0;i<o;++i) {
    pairs(i,true);
    for (int j=0;j<=i;++j) {
      double en=0.;
      for (int r=0;r<v;r+=tile) {
        const int m=std::min(tile,v-r);
        for (int s=r;s<v;s+=tile) {
          const int n=std::min(tile,v-s);
          df(m,n,vi(i,r),vi(j,s),x.data());
          if (r!=s) df(n,m,vi(i,s),vi(j,r),y.data());
          const auto& xt=r==s ? x : y;
          for (int t=0;t<n;++t)
            for (int u=0;u<(r==s ? t+1 : m);++u) {
              const double l=x[u+m*t], h=xt[t+n*u];
              en+=(r+u==s+t ? l*l : 2.*(h*h+l*l)-2.*h*l)/(-ev[r+u]+eo[i]-ev[s+t]+eo[j]);
            }
        }
      }
      e[0]+=i==j ? en : 2.*en;

      df(a,v,ia(j),vi(i,0),x.data());
      df(a,v,ia(i),vi(j,0),y.data());
      double plus=0.;
      for (int r=0;r<v;++r) {
        auto contract=[&](const double* mat) {
          double val=0.;
          for (int b=0;b<a;++b) {
            double xl=0.,yl=0.;
            for (int c=0;c<a;++c) {
              xl+=mat[b+a*c]*x[c+a*r];
              yl+=mat[b+a*c]*y[c+a*r];
            }
            const double l=x[b+a*r],h=y[b+a*r];
            val+=2.*(l*xl+h*yl)-h*xl-l*yl;
          }
          return val;
        };
        const double norm=contract(in.hrdm1);
        if (std::abs(norm)>in.norm_thresh) plus+=norm/(-contract(in.kmatp)/norm-ev[r]+eo[i]+eo[j]);
      }
      e[1]+=i==j ? .5*plus : plus;
    }
    // x[:,r,s]=(is|ar), y[:,s,r]=(ir|as). Keep the asymmetric K
    // cross term exactly as in the scalar implementation.
    for (int r=0;r<v;r+=tile) {
      const int m=std::min(tile,v-r);
      for (int s=r;s<v;s+=tile) {
        const int n=std::min(tile,v-s);
        df(a*m,n,va(r),vi(i,s),x.data());
        if (r!=s) df(a*n,m,va(s),vi(i,r),y.data());
        const auto& xt=r==s ? x : y;
        double minus=0.;
#ifdef _OPENMP
#pragma omp parallel for reduction(+:minus) schedule(static) if (m*n>4096)
#endif
        for (int t=0;t<n;++t)
          for (int u=0;u<(r==s ? t+1 : m);++u) {
            const double *l=&x[a*(u+m*t)], *h=&xt[a*(t+n*u)];
            auto contract=[&](const double* mat) {
              double ll=0.,hh=0.,hl=0.;
              for (int b=0;b<a;++b) {
                const double xl=dot(a,l,mat+a*b), xh=dot(a,h,mat+a*b);
                ll+=l[b]*xl;
                hh+=h[b]*xh;
                hl+=l[b]*xh;
              }
              return (r+u==s+t ? 1. : 2.)*(hh+ll-hl);
            };
            const double norm=contract(in.rdm1);
            if (std::abs(norm)>in.norm_thresh)
              minus+=norm/(contract(in.kmat)/norm+eo[i]-ev[r+u]-ev[s+t]);
          }
        e[2]+=minus;
      }
    }
  }
  return e;
}

// All pointers below refer to real, column-major matrices. The rank-six
// densities and rank-four cross terms are already in (abc,def) and (abc,d)
// order, respectively. Reuse each layout for every external column.
struct Primed {
  const double *aa, *f, *fc, *fp, *fh;
  const double *s2, *s2p, *a2, *d2;
  struct Single {
    const double *rho3, *rho2, *a3, *b2, *c2, *d1;
  } plus, minus;
};

inline std::array<double,3> primed(const gpu::Nevpt2ExternalInput& in,const Primed& op,
                                    const double* x0=nullptr, const double* y0=nullptr) {
  const int a=in.nact, p=a*a, h=p*a, o=in.nclosed, v=in.nvirt, q=in.naux, ld=o+a+v;
  const int cap=std::min(std::max(v,o),in.tile>0 ? in.tile : 128);
  std::array<double,3> e{};
  // (+1)' and (-1)'. Replace one rank-six GEMV per orbital by GEMM.
  auto singles=[&](bool plus,const Primed::Single& s) {
    const int count=plus ? o : v;
    const double* factors=plus ? in.ia : in.va;
    std::vector<double> x(size_t(h)*cap), tmp(x.size()), u(size_t(a)*cap), y(u.size()), norms(cap);
    for (int first=0;first<count;first+=cap) {
      const int n=std::min(count-first,cap);
      dgemm_("T","N",p,a*n,q,1.,op.aa,q,factors+size_t(first)*a*q,q,0.,tmp.data(),p);
      for (int j=0;j<n;++j) {
        const int col=plus ? first+j : o+a+first+j;
        for (int b=0;b<a;++b) {
          const size_t f=o+b+size_t(ld)*col;
          u[b+a*j]=plus ? op.fc[f] : 2.*op.fp[f]-op.fc[f];
          for (int c=0;c<a;++c)
            for (int d=0;d<a;++d)
              x[d+a*(b+a*c)+h*j]=tmp[d+a*c+p*(b+a*j)];
        }
      }
      dgemm_("T","N",a,n,h,2.,s.rho2,h,x.data(),h,0.,y.data(),a);
      dgemm_("N","N",a,n,a,1.,plus ? in.hrdm1 : in.rdm1,a,u.data(),a,1.,y.data(),a);
      dgemm_("T","N",h,n,h,1.,s.rho3,h,x.data(),h,0.,tmp.data(),h);
      for (int j=0;j<n;++j) norms[j]=dot(h,&x[h*j],&tmp[h*j])+dot(a,&u[a*j],&y[a*j]);
      dgemm_("T","N",a,n,h,1.,s.b2,h,x.data(),h,0.,y.data(),a);
      dgemm_("N","N",a,n,h,1.,s.c2,a,x.data(),h,1.,y.data(),a);
      dgemm_("N","N",a,n,a,1.,s.d1,a,u.data(),a,1.,y.data(),a);
      dgemm_("T","N",h,n,h,1.,s.a3,h,x.data(),h,0.,tmp.data(),h);
      for (int j=0;j<n;++j) {
        const double den=dot(h,&x[h*j],&tmp[h*j])+dot(a,&u[a*j],&y[a*j]);
        // Preserve the legacy unthresholded (+1)' convention.
        if (plus || std::abs(norms[j])>in.norm_thresh)
          e[plus ? 0 : 1]+=norms[j]/(-den/norms[j]+(plus ? in.oeig[first+j] : -in.veig[first+j]));
      }
    }
  };
  if (o) singles(true,op.plus);
  singles(false,op.minus);
  // (+0)' uses X=(ir|ab), Y=(ra|bi). Form X^T(S+S^T)Y with
  // explicit orientations. No Hermiticity assumptions on the inputs.
  std::vector<double> x(size_t(p)*cap), y(x.size()), t(x.size()), z(x.size()), norms(cap), partial(cap);
  for (int i=0;i<o;++i)
    for (int first=0;first<v;first+=cap) {
      const int n=std::min(cap,v-first);
      if (x0 && y0) {
        std::copy_n(x0+size_t(p)*(size_t(i)*v+first),size_t(p)*n,x.data());
      } else {
        dgemm_("T","N",p,n,q,1.,op.aa,q,in.vi+size_t(q)*(size_t(i)*v+first),q,0.,x.data(),p);
        dgemm_("T","N",a,a*n,q,1.,in.ia+size_t(q)*a*i,q,in.va+size_t(q)*a*first,q,0.,t.data(),a);
      }
      for (int j=0;j<n;++j)
        for (int b=0;b<a;++b)
          for (int c=0;c<a;++c) y[c+a*b+p*j]=(x0 && y0)
                ? y0[b+a*i+size_t(a)*o*(c+a*(first+j))] : t[b+a*c+p*j];
      for (int step=0;step<2;++step) {
        const double* m=step ? op.a2 : op.s2;
        const double* d=step ? op.d2 : op.s2p;
        dgemm_("T","N",p,n,p,1.,m,p,x.data(),p,0.,t.data(),p);
        dgemm_("T","N",p,n,p,1.,d,p,y.data(),p,0.,z.data(),p);
        for (int j=0;j<n;++j) {
          const double xx=dot(p,&x[p*j],&t[p*j]), xy=dot(p,&y[p*j],&t[p*j]);
          const double yy=dot(p,&y[p*j],&z[p*j]);
          partial[j]=(step ? 1. : -1.)*(2.*xx-xy)+yy;
        }
        dgemm_("N","N",p,n,p,1.,m,p,x.data(),p,0.,t.data(),p);
        for (int j=0;j<n;++j) {
          const double yx=dot(p,&y[p*j],&t[p*j]);
          if (!step) {
            const size_t f=o+a+first+j+size_t(ld)*i;
            norms[j]=partial[j]+yx+2.*(op.f[f]-op.fc[f])*(op.fc[f]+op.fh[f])+2.*op.fc[f]*op.fc[f];
          } else if (std::abs(norms[j])>in.norm_thresh) {
            e[2]+=norms[j]/(-(partial[j]-yx)/norms[j]+in.oeig[i]-in.veig[first+j]);
          }
        }
      }
    }
  return e;
}
} }
