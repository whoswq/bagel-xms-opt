// SPDX-License-Identifier: GPL-3.0-or-later
// GPU-only: multiple pair updates with independent trials. Compare
// the adaptive dispatch against native FP64, including warm cache hits.
#include <src/multi/casscf/cuda/casscf.h>
#include <src/multi/casscf/cuda/ci/trust_region.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using Array=std::vector<double>;
static int checks=0,failed=0,fallback=0;
static double worst=0;

static void compare(const Array& x,const Array& y,size_t start,size_t end) {
  double dx=0.,nx=0.,ny=0.;
  for (size_t i=start;i<end;++i) {
    dx+=std::pow(x[i]-y[i],2);
    nx+=x[i]*x[i];
    ny+=y[i]*y[i];
  }
  double scale=std::sqrt(std::max(nx,ny)),err=std::sqrt(dx);
  double limit=std::max(1.e-12,1.e-12*scale);
  ++checks;
  if (!std::isfinite(err) || !std::isfinite(scale) || err>limit) ++failed;
  else if (err>1.e-12*scale) ++fallback;
  worst=std::max(worst,err/limit);
}

static void test(int n,int q,int c,int a,double fraction,bool fast) {
  std::cout<<"SHAPE n="<<n<<" q="<<q<<" c="<<c<<" a="<<a<<" fraction="<<fraction
           <<" fast="<<fast<<std::endl;
  const size_t nc=size_t(n)*c,na=size_t(n)*a;
  std::mt19937 rng(7381);
  auto fill=[&](Array& v) {
    for (auto& x:v) x=std::uniform_real_distribution<double>(-.05,.05)(rng);
  };
  Array l(size_t(n)*(n+1)/2*q),lc(q*nc),la(q*na),cc(q*c*c),ca(q*c*a),ac(q*c*a);
  Array trial(nc+na),ref(nc+na),got(nc+na),g(a*a),g2(a*a*a*a),aa(q*a*a);
  fill(l);
  // Include structural zeros as well as dense columns.
  std::fill_n(l.begin(),q*10,0.);
  auto reference=bagel::gpu::make_cas_df(0,.8,q,n,c,a,false,l.data());
  auto candidate=bagel::gpu::make_cas_df(0,fraction,q,n,c,a,true,l.data(),nullptr,nullptr,{},{},fast);
  // Warm the setup cache before switching, then exercise cold and warm
  // iteration transforms with new orbitals and partial tiles.
  auto transforms=[&]() {
    for (int k:{c,a}) {
      Array orbital(n*k),plain(size_t(n)*k*q),packed(plain.size());
      for (int it=0;it<2;++it) {
        fill(orbital);
        reference->half(orbital.data(),n,k,plain.data());
        candidate->half(orbital.data(),n,k,packed.data());
        compare(packed,plain,0,plain.size());
        {
          Array fock(n*n),expected(n*n);
          reference->gram(k,-.5,expected.data());
          candidate->gram(k,-.5,fock.data());
          compare(fock,expected,0,fock.size());
        }
      }
    }
  };
  transforms();
  {
    candidate->begin_iterations();
    transforms();
  }
  const bool repeated=n==230;
  for (int change=0;change<(repeated ? 3 : 2);++change) {
    if (size_t(q)*(a+c)*n < size_t(n)*(n+1)/2*(n-a-c)) {
      // A large D can live after the source panel. Repeat with new
      // coefficients to catch stale encodings in reclaimed storage.
      const int nv=n-c-a;
      Array w(q*(c+2*a)),virt(n*nv),closed(n*c),v(nv*(c+a)),d(c*2*a),vr(v.size()),dr(d.size());
      fill(w); fill(virt); fill(closed);
      if (!reference->project_sources(w.data(),virt.data(),nv,closed.data(),vr.data(),dr.data()) ||
          !candidate->project_sources(w.data(),virt.data(),nv,closed.data(),v.data(),d.data()))
        throw std::runtime_error("source projection unexpectedly unavailable");
      compare(v,vr,0,v.size());
      compare(d,dr,0,d.size());
    }
    fill(lc); fill(la); fill(cc); fill(ac); fill(ca); fill(g); fill(g2); fill(aa);
    for (auto df:{reference.get(),candidate.get()})
      df->pairs(lc.data(),la.data(),cc.data(),ca.data(),ac.data(),change ? g.data() : nullptr,
                change ? g2.data() : nullptr,change ? aa.data() : nullptr);
    for (int j=0;j<(repeated ? 64 : 2);++j) {
      fill(trial);
      reference->response(trial.data(),trial.data()+nc,ref.data(),ref.data()+nc);
      candidate->response(trial.data(),trial.data()+nc,got.data(),got.data()+nc);
      compare(got,ref,0,nc);
      compare(got,ref,nc,nc+na);
    }
    if (change) {
      // Rectangular orbitals and nonsymmetric input blocks expose
      // transposes that symmetric chemistry data can obscure.
      const int d=n-1,v=d-c-a,nr=c*a+v*(c+a);
      Array coeff(n*d),fc(d*d),fa(d*d),qx(d*a),rot(nr),standard(nr),actual(nr);
      fill(coeff); fill(fc); fill(fa); fill(qx); fill(rot);
      auto image=[&](bagel::gpu::CasDF& df,Array& out) {
        if (!df.hessian(v,coeff.data(),fc.data(),fa.data(),qx.data(),rot.data(),out.data()))
          throw std::runtime_error("Hessian workspace unavailable");
      };
      image(*candidate,actual);
      image(*candidate,actual);
      image(*reference,standard);
      compare(actual,standard,0,nr);
    }
  }
  {
    if (candidate->begin_correction()!=fast) throw std::runtime_error("correction phase");
    if (candidate->fast_preconditioner()) throw std::runtime_error("FP32 after correction");
    if (fast) transforms();
    candidate->begin_pt2();
    transforms();
  }
}

static void exercise(bool fast) {
  auto test_shape = [fast](int n,int q,int c,int a) { test(n,q,c,a,.8,fast); };
  test_shape(46,70,20,5); // One slot, retain independent P and S
  test_shape(64,128,24,4); // Two slots, S may reuse X
  test_shape(96,128,28,4); // Three slots, exact boundary
  test_shape(37,43,5,3);
  test_shape(128,275,28,4);
  test_shape(230,496,9,7); // Narrow RHS, full auxiliary panel, fresh trials after cache warmup
  test_shape(257,377,27,5);
  test_shape(193,715,32,7);
  test_shape(279,1153,53,6);
}

// One exact scalar solve followed by an intentional host failure. The
// second and third residuals require the complete device projection.
static void trust(int capacity) {
  constexpr int n=1024;
  Array gradient(n),denominator(n),image(n),trial(n),other(n),rhs(n),step(n),second(n);
  for (int i=0;i<n;++i) {
    gradient[i]=std::sin(.7*i);
    denominator[i]=1.+std::cos(.1*i)/2.;
  }
  auto scalar=[](int m,double* v,double* w) {
    if (m!=1) return false;
    w[0]=v[0]; v[0]=1.; return true;
  };
  auto a=bagel::gpu::make_ci_tr(n,capacity,.3,gradient.data(),denominator.data());
  auto b=bagel::gpu::make_ci_tr(n,capacity,.3,gradient.data(),denominator.data(),scalar);
  if (!a || !b) throw std::runtime_error("cuSOLVER trust region unavailable");
  b->fast_preconditioner=true;
  for (int m=0;m<capacity;++m) {
    if (!a->next(.001,1.,trial.data()) || !b->next(.001,1.,other.data()))
      throw std::runtime_error("missing trust direction");
    for (int i=0;i<n;++i) {
      const double z=1.+i*.005;
      image[i]=z*trial[i]; rhs[i]=z*other[i];
    }
    Array x(6),y(6);
    x[0]=a->residual(image.data(),x[1],x[2],x[3]);
    y[0]=b->residual(rhs.data(),y[1],y[2],y[3]);
    x[4]=a->last_min_eig(); y[4]=b->last_min_eig();
    x[5]=a->finish(step.data()); y[5]=b->finish(second.data());
    compare(x,y,0,x.size());
    compare(step,second,0,n);
  }
  if (a->host_projections || b->host_projections!=1)
    throw std::runtime_error("unexpected host projection count");
}

int main() {
  trust(1);
  trust(3);
  exercise(false);
  exercise(true);
  std::cout<<"checks="<<checks<<" failed="<<failed<<" abs_fallback="<<fallback
           <<" worst_fraction="<<worst<<std::endl;
  return failed!=0;
}
