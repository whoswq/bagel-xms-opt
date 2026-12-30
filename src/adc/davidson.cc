// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/adc/solver.h>
#include <src/util/f77.h>
#include <iomanip>
#include <iostream>
#include <numeric>

extern "C" void dsygv_(const int*,const char*,const char*,const int*,double*,const int*,
                       double*,const int*,double*,double*,const int*,int*);

namespace bagel { namespace adc {
using namespace std;
namespace {
double dot(const Vector& a,const Vector& b) {
  return ddot_(a.size(),a.data(),1,b.data(),1);
}
void add(Vector& a,double scale,const Vector& b) {
  daxpy_(a.size(),scale,b.data(),1,a.data(),1);
}
double normalize(Vector& x) {
  const double norm=sqrt(dot(x,x));
  if (!isfinite(norm)) throw runtime_error("Nonfinite ADC(2) trial vector");
  if (norm>0) for (double& a:x) a/=norm;
  return norm;
}
bool independent(Vector x,vector<Vector>& basis) {
  if (!normalize(x)) return false;
  for (int pass=0;pass<2;++pass)
    for (const auto& q:basis) add(x,-dot(x,q),q);
  if (normalize(x)<1.e-10) return false;
  basis.emplace_back(move(x));
  return true;
}

// For each trial we store only x, its evaluation point w and y = M(w)x.
// The lifted vector (x, (w-D)^-1 B^T x) has full image (y, w X2).
// Two different points give the omitted doubles overlap by a divided
// difference. Use the explicit squared doubles norm on the diagonal.
struct Column {
  Vector x,y;
  double w,d2;
};
void check_action(double d2,const Vector& y) {
  if (!(isfinite(d2) && d2>=0 && isfinite(dot(y,y))))
    throw SearchBreakdown("Invalid ADC(2) matrix action");
}
void ritz(const vector<Column>& cols,Vector& h,Vector& eig) {
  const int m=cols.size(),type=1,len=64*m;
  Vector overlap(m*m),work(len);
  h.resize(m*m);
  eig.resize(m);
  for (int j=0;j<m;++j) for (int i=0;i<=j;++i) {
    const auto& a=cols[i];
    const auto& b=cols[j];
    const double ab=dot(a.x,b.y),ba=dot(b.x,a.y);
    const double d=i==j ? a.d2 : (ab-ba)/(a.w-b.w);
    overlap[i+j*m]=dot(a.x,b.x)+d;
    h[i+j*m]=ab+b.w*d;
    if (!isfinite(h[i+j*m]+overlap[i+j*m])) throw SearchBreakdown("Invalid ADC projection");
  }
  int info=0;
  dsygv_(&type,"V","U",&m,h.data(),&m,overlap.data(),&m,eig.data(),work.data(),&len,&info);
  if (info) throw SearchBreakdown("Singular ADC(2) Davidson subspace");
}

struct Preconditioner {
  vector<int> order;
  Vector h,vals;
  double shift=0;

  // Use the CIS eigenbasis only in the low-gap window. The floor is
  // applied to search directions, never to ADC denominators.
  void correct(const Input& s,Vector& r,double omega) const {
    const int n=order.size();
    Vector u(n),b(n);
    for (int i=0;i<n;++i) u[i]=r[order[i]];
    for (size_t p=0;p<r.size();++p)
      r[p]/=max(.05,s.gap[p]-omega-.1);
    for (int j=0;j<n;++j)
      b[j]=ddot_(n,u.data(),1,h.data()+j*n,1)/max(.035,vals[j]-omega+shift);
    fill(u.begin(),u.end(),0.);
    for (int j=0;j<n;++j)
      daxpy_(n,b[j],h.data()+j*n,1,u.data(),1);
    for (int i=0;i<n;++i) r[order[i]]=u[i];
  }
};
vector<Root> initial(const Input& s,Operator& op,Preconditioner& pre) {
  const int n=min<size_t>(256,s.gap.size());
  vector<int> order(s.gap.size());
  iota(order.begin(),order.end(),0);
  partial_sort(order.begin(),order.begin()+n,order.end(),[&](int i,int j) {
    return s.gap[i]!=s.gap[j] ? s.gap[i]<s.gap[j] : i<j;
  });
  order.resize(n);
  Vector h=op.guess(order),vals(n),work(64*n);
  int info=0;
  dsyev_("V","U",n,h.data(),n,vals.data(),work.data(),work.size(),info);
  if (info) throw runtime_error("ADC(2) CIS initial subspace failed");
  const int count=min({n,s.space-s.roots,max(2*s.roots,s.roots+3)});
  vector<Root> seeds(count);
  for (int j=0;j<count;++j) {
    seeds[j].x.resize(s.gap.size());
    seeds[j].omega=vals[j];
    for (int i=0;i<n;++i) seeds[j].x[order[i]]=h[j*n+i];
  }
  pre={move(order),move(h),move(vals)};
  return seeds;
}
} // namespace

void davidson(const Input& s,Operator& op,Result& result) {
  const size_t n=s.gap.size();
  const double pole=2*(*min_element(s.gap.begin(),s.gap.end()));
  Preconditioner pre;
  auto seeds=initial(s,op,pre);
  vector<Column> cols,guards;
  vector<Vector> basis;
  const int count=s.roots;
  double cycle=1, last=1;
  int since=0;
  bool refining=false;
  const int first=result.iterations+1;
  for (int iter=first;iter<=s.limit;++iter) {
    result.iterations=iter;
    const bool refresh=cols.empty() && iter>first;
    // Allow one higher-precision provisional refresh. Only a native
    // action may certify a target. Corrections can still be inexact.
    const bool start_refining=s.fast && !refining && refresh &&
                              (last<=std::max(1.e-6,100*s.tol) || iter==s.limit);
    if (start_refining) refining=true;
    const bool certify=!s.fast || refining;
    const bool provisional=start_refining && iter<s.limit && op.refine(true);
    struct Reset {
      Operator& op;
      bool active;
      void finish() { if (active) { op.refine(false); active=false; } }
      ~Reset() { finish(); }
    } reset{op,provisional};
    double actual=0;
    ++since;
    // Checkpoints and their cached neighbours keep the scalar path.
    const size_t paired=s.fast && !refresh && op.block() ? seeds.size()/2*2 : 0;
    for (size_t k=0;k<seeds.size();++k) {
      auto& trial=seeds[k];
      if (refresh && int(cols.size())>=count) {
        // Neighbouring Ritz states protect a cluster on restart. Reuse a
        // well-aligned old column only with its *original* shift and image.
        // A nearby interpolation point or dependent direction needs the
        // new Ritz state instead.
        if (certify && actual<=s.tol) break;
        auto& old=guards[cols.size()-count];
        if (!old.x.empty() &&
            none_of(cols.begin(),cols.end(),[&](const Column& c) {return abs(c.w-old.w)<1.e-5;}) &&
            independent(old.x,basis)) {
          cols.emplace_back(move(old));
          continue;
        }
      }
      auto& x=trial.x;
      if (!normalize(x) || !independent(x,basis))
        throw SearchBreakdown("Linearly dependent ADC(2) trial roots");
      if (!isfinite(trial.omega)) throw runtime_error("Nonfinite ADC(2) shift");
      const bool check=refresh && int(cols.size())<count;
      if (check && trial.omega>=pole) throw runtime_error("ADC(2) target reaches the first doubles pole");
      double w=min(trial.omega,.98*pole);
      if (check) w=trial.omega;
      // Distinct interpolation points protect the overlap calculation.
      // Acceptance always uses the unmodified target energy.
      double point=w;
      for (size_t j=0;j<cols.size();) {
        if (abs(point-cols[j].w)<1.e-5) { point-=2.e-5; j=0; }
        else ++j;
      }
      if (k<paired) {
        // Record the first shift before selecting the second point.
        cols.push_back({x,Vector(n),point,0.});
        if (k%2) {
          auto& a=cols[cols.size()-2];
          auto& b=cols.back();
          result.matvecs+=2;
          op.apply2(a.x.data(),a.w,a.y.data(),a.d2,b.x.data(),b.w,b.y.data(),b.d2);
          check_action(a.d2,a.y);
          check_action(b.d2,b.y);
        }
        continue;
      }
      Vector y(n);
      auto eval=[&](double shift) {
        ++result.matvecs;
        const double d2=op.apply(x.data(),shift,y.data(),certify && (!s.fast || check));
        check_action(d2,y);
        return d2;
      };
      double d2=eval(check ? w:point);
      if (check) {
        Vector r=y;
        add(r,-w,x);
        trial.singles=1./(1+d2);
        trial.residual=sqrt(dot(r,r)*trial.singles);
        if (!isfinite(trial.residual)) throw runtime_error("Invalid ADC(2) root residual");
        actual=max(actual,trial.residual);
        if (w!=point) d2=eval(point);
      }
      cols.push_back({x,move(y),point,d2});
    }
    if (iter==first) {
      // One Newton shift per CIS seed. Only move the search denominator,
      // leaving the physical denominators and Ritz energies untouched.
      Vector shifts;
      for (const auto& c:cols) shifts.push_back((dot(c.x,c.y)-c.w)/(1+c.d2));
      sort(shifts.begin(),shifts.end());
      pre.shift=max(-.04,min(.0,shifts[shifts.size()/2]));
    }
    reset.finish();
    guards.clear();
    if (refresh) {
      if (provisional && actual<=s.tol) {
        // A higher-accuracy mixed search might already have converged.
        // Only a fresh native action at every target shift can certify it.
        actual=0;
        for (int k=0;k<count;++k) {
          auto& t=seeds[k];
          Vector r(n);
          ++result.matvecs;
          const double d2=op.apply(t.x.data(),t.omega,r.data(),true);
          add(r,-t.omega,t.x);
          t.singles=1./(1+d2);
          t.residual=sqrt(dot(r,r)*t.singles);
          if (!(isfinite(d2) && d2>=0 && isfinite(t.residual)))
            throw SearchBreakdown("Invalid ADC(2) native check");
          actual=max(actual,t.residual);
        }
      }
      cout<<"ADC_CHECKPOINT iteration="<<iter<<" matvecs="<<result.matvecs<<" residual="<<actual<<endl;
      if (certify && actual<=s.tol) {
        seeds.resize(count);
        result.roots=move(seeds);
        return;
      }
      cycle=actual;
    }
    Vector h,energy;
    ritz(cols,h,energy);
    const int dim=cols.size();
    vector<Root> targets(count);
    seeds.clear();
    double worst=0,drift=0;
    // The singles block of the Ritz residual drives expansion. A new
    // Schur solve at each Ritz energy is mandatory on restart/acceptance.
    for (int k=0;k<count;++k) {
      Root& root=targets[k];
      root.omega=energy[k];
      root.x.resize(n);
      Vector r(n);
      double omitted=0;
      for (int j=0;j<dim;++j) {
        const double factor=h[j+dim*k]*(cols[j].w-root.omega);
        omitted+=factor*factor*cols[j].d2;
        add(root.x,h[j+dim*k],cols[j].x);
        add(r,h[j+dim*k],cols[j].y);
      }
      add(r,-root.omega,root.x);
      const double norm=sqrt(dot(r,r));
      if (!isfinite(norm)) throw runtime_error("Invalid ADC(2) Ritz residual");
      worst=max(worst,norm);
      drift=max(drift,sqrt(omitted));
      if (norm<s.tol*.7) continue;
      pre.correct(s,r,root.omega);
      if (independent(move(r),basis)) {
        seeds.push_back({basis.back(),root.omega});
      }
    }
    basis.resize(dim);
    cout<<"ADC_STEP iteration="<<iter<<" dim="<<dim<<" omega="<<energy[0]<<" drift="<<drift<<" projected="<<worst<<endl;
    // The diagonal estimate omits cross terms between doubles vectors.
    // Use it only for early restarts. During native refinement, let a
    // rapidly falling singles residual finish before another full check.
    const bool stale=(since>=3 && worst>last*.7 && worst<cycle*.15) ||
                     (!refining && since>=2 && worst<cycle*.25 && worst<drift*.75);
    last=worst;
    if ((s.fast && !refining && worst<1.5e-7) || dim+int(seeds.size())>s.space || seeds.empty() || stale || worst<=max(.75*s.tol,cycle*.002) || iter==s.limit-1) {
      // Carry neighboring Ritz directions across a restart for clusters
      // straddling the requested root count. They are not extra targets.
      if (worst>s.tol && iter<s.limit-1) {
        const int keep=min({dim,count+3,s.space-count});
        for (int k=count;k<keep && energy[k]-energy[count-1]<.04;++k) {
          Root extra;
          extra.x.resize(n);
          extra.omega=energy[k];
          for (int j=0;j<dim;++j) add(extra.x,h[j+dim*k],cols[j].x);
          guards.emplace_back();
          const double norm=normalize(extra.x);
          if (norm>0 && energy[k]-energy[count-1]>1.e-4) {
            double best=.90;
            for (const auto& c:cols) {
              const double overlap=abs(dot(c.x,extra.x));
              if (overlap>best) { guards.back()=c; best=overlap; }
            }
          }
          targets.push_back(move(extra));
        }
      }
      since=0;
      cols.clear();
      basis.clear();
      seeds=move(targets);
    }
  }
  throw runtime_error("ADC(2) Davidson did not converge");
}
} }
