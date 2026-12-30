// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/cc/cc3.h>
#include <src/cc/host.h>
#include <src/cc/triples_plan.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(HAVE_CONFIG_H) && defined(HAVE_MKL_H)
#include <src/util/parallel/thread_budget.h>
#endif

namespace bagel { namespace cc { namespace cc3 {

inline size_t worker_words(const Layout& l) {
  return l.n+(l.o==2 ? 4 : 7)*l.v*l.v*l.v;
}

inline size_t cpu_words(const Layout& l,size_t budget) {
  if (l.o<2 || l.v<2) return 0;
  const size_t prefix=panel_words(l);
  if (budget<prefix+std::max(dress_words(l),worker_words(l))) return 0;
  size_t workers=1;
#ifdef _OPENMP
  workers=std::min(omp_get_max_threads(),triples_detail::count(l.o));
#endif
  workers=std::min(workers,(budget-prefix)/worker_words(l));
  return prefix+std::max(dress_words(l),workers*worker_words(l));
}

// For one unordered occupied triple form Z once. Recycle its raw W
// cubes for U in each distinct orientation, including repeated labels.
inline void feedback(const Layout& l,const double* g,const double* t2,const Panels& p,const Panels& projection,
                     int task,double* work,double* local,double omega=0.,
                     const double* ground=nullptr,const Panels* tangent=nullptr) {
  const int o=l.o,v=l.v,vv=v*v,cube=v*vv;
  int used=0;
  const auto job=triples_detail::prepare(o,task,[&](int i,int j,int k) {
    double* w=work+size_t(used)*cube;
    dgemm_("T","N",v,vv,v,1.,t2+(k*o+j)*vv,v,p.vvvo+i*cube,v,0.,w,v);
    dgemm_("N","N",vv,v,o,-1.,t2+k*vv,o*vv,p.ovoo+i*v*o*o+j*o,o*o,1.,w,vv);
    if (ground) {
      dgemm_("T","N",v,vv,v,1.,ground+(k*o+j)*vv,v,tangent->vvvo+i*cube,v,1.,w,v);
      dgemm_("N","N",vv,v,o,-1.,ground+k*vv,o*vv,tangent->ovoo+i*v*o*o+j*o,o*o,1.,w,vv);
    }
    return used++;
  });
  double* w[6];
  for (int s=0;s<6;++s) w[s]=work+size_t(job.slot[s])*cube;
  double* z=work+size_t(used)*cube;
  const double occ=g[job.i]+g[job.j]+g[job.k]+omega;
  for (int a=0;a<v;++a) for (int b=0;b<v;++b) {
    const double e=occ-g[o+a]-g[o+b];
    #pragma omp simd
    for (int c=0;c<v;++c) {
      const int q=(a*v+b)*v+c;
      z[q]=(w[0][q]+w[1][(a*v+c)*v+b]+w[2][(b*v+a)*v+c]+w[3][(b*v+c)*v+a]
            +w[4][(c*v+a)*v+b]+w[5][(c*v+b)*v+a])/(e-g[o+c]);
    }
  }
  for (int a=0;a<v;++a) for (int b=0;b<v;++b) {
    #pragma omp simd
    for (int c=0;c<v;++c) {
      const int q=(a*v+b)*v+c;
      const double z0=z[q],z1=z[(a*v+c)*v+b],z2=z[(b*v+a)*v+c];
      const double z3=z[(b*v+c)*v+a],z4=z[(c*v+a)*v+b],z5=z[(c*v+b)*v+a];
      const double even=z0+z3+z4,odd=z1+z2+z5;
      const double x=even-2*odd,y=odd-2*even;
      w[0][q]=3*z0+x;
      if (job.j!=job.k) w[1][q]=3*z1+y;
      if (job.i!=job.j) w[2][q]=3*z2+y;
      if (job.i!=job.j) w[3][q]=3*z4+x;
      if (job.j!=job.k) w[4][q]=3*z3+x;
      if (job.i!=job.j && job.j!=job.k) w[5][q]=3*z5+y;
    }
  }
  const int labels[]={job.i,job.j,job.k};
  int next=0;
  for (int s=0;s<6;++s) {
    if (job.slot[s]!=next) continue;
    ++next;
    const auto* perm=triples_detail::permutations[s];
    const int i=labels[perm[0]],j=labels[perm[1]],k=labels[perm[2]];
    const double* u=w[s];
    double* row=local+l.x+i*o*vv;
    if (projection.pairs)
      dgemv_("T",vv,v,.5,u,vv,projection.pairs+(k*o+j)*vv,1,1.,local+i*v,1);
    dgemm_("T","N",vv,o,v,-1.,u,v,projection.ooov+(k*o+j)*o*v,v,1.,row,vv);
    dgemm_("T","N",v,v,vv,1.,projection.ovvv+k*cube,vv,u,vv,1.,row+j*vv,v);
  }
}

inline void cpu_residual(const Layout& l,const double* g,const double* t,double* r,
                         double* work,size_t words,bool first,const double* u=nullptr,double omega=0.) {
  if (l.o<2 || l.v<2) return;
  if (u) {
    if (words<response_extra(l)) throw std::length_error("CC3 insufficient response scratch");
    words-=response_extra(l);
  }
  if (!cpu_words(l,words)) throw std::length_error("CC3 insufficient host scratch");
  const int tasks=triples_detail::count(l.o);
  int nt=1;
#ifdef _OPENMP
  nt=std::min<size_t>(std::min(omp_get_max_threads(),tasks),(words-panel_words(l))/worker_words(l));
#endif
  if (first) std::cout<<"CC3_ROUTE backend=cpu order=occupied arithmetic=fp64 threads="<<nt
                      <<" triples="<<l.o*l.o*l.o-l.o<<" workspace_bytes="<<words*sizeof(double)<<std::endl;
  const Panels p(l,work);
  const LadderPlan unused(l,0);
  Host host{l,g,unused,nullptr};
  const Panels d=u ? p.tangent(l) : p;
  if (u) response(host,l,g,t,u,p,d);
  else dress(host,l,g,t,p);
  double* locals=d.scratch;
  #pragma omp parallel num_threads(nt)
  {
    int id=0;
#ifdef _OPENMP
    id=omp_get_thread_num();
#endif
#if defined(HAVE_CONFIG_H) && defined(HAVE_MKL_H)
    thread_budget::ScopedMklLocalThreads serial(1);
#endif
    double* tmp=locals+nt*l.n+id*(worker_words(l)-l.n);
    #pragma omp for schedule(static)
    for (size_t n=0;n<nt*l.n;++n) locals[n]=0.;
    #pragma omp for schedule(static,1)
    for (int task=0;task<tasks;++task) {
      feedback(l,g,t+l.x,p,d,task,tmp,locals+id*l.n);
      if (u) feedback(l,g,u+l.x,p,p,task,tmp,locals+id*l.n,omega,t+l.x,&d);
    }
    // Each ordered occupied triple contributes once. Restore the
    // simultaneous pair symmetry, then invert the spin metric.
    #pragma omp for schedule(static)
    for (size_t n=0;n<l.n;++n) {
      for (int s=1;s<nt;++s) locals[n]+=locals[n+s*l.n];
      if (n<l.x) r[n]+=locals[n];
    }
    const int o=l.o,v=l.v,vv=v*v;
    const double* acc=locals+l.x;
    #pragma omp for schedule(static)
    for (int n=0;n<o*o*vv;++n) {
      const int ij=n/vv,ji=(ij%o)*o+ij/o,ab=n%vv,ba=(ab%v)*v+ab/v;
      r[l.x+n]+=(2*(acc[n]+acc[ji*vv+ba])+acc[ij*vv+ba]+acc[ji*vv+ab])/3.;
    }
  }
}

inline size_t cpu_sigma_words(const Layout& l,size_t budget) {
  const size_t extra=response_extra(l);
  const size_t need=budget>extra ? cpu_words(l,budget-extra) : 0;
  return need ? extra+need : 0;
}

inline void cpu_sigma(const Layout& l,const double* g,const double* t,const double* u,
                      double omega,double* s,double* work,size_t words) {
  cpu_residual(l,g,t,s,work,words,false,u,omega);
}

} } }
