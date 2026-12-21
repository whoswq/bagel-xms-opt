// SPDX-License-Identifier: GPL-3.0-or-later
// Small algebra check, no SCF / orbital solver. Use odd sizes and padded X.
#include <src/multi/casscf/cuda/casscf.h>
#include <src/multi/casscf/cuda/plan.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

using Array = std::vector<double>;
int failed, fallback;
void check(const char* name, const Array& got, const Array& ref) {
  double err=0., x=0., y=0.;
  for (size_t i=0; i<ref.size(); ++i) {
    double d=got.at(i)-ref[i];
    err+=d*d;
    x+=got[i]*got[i];
    y+=ref[i]*ref[i];
  }
  double rel=1e-12*std::sqrt(std::max(x,y));
  bool ok=std::isfinite(err) && std::isfinite(rel) && std::sqrt(err)<=std::max(rel,1e-12);
  failed+=!ok;
  fallback+=ok && std::sqrt(err)>rel;
  std::cout<<name<<" norm_error="<<std::sqrt(err)<<" pass="<<ok<<"\n";
}

void test(bool ozaki) {
  constexpr int n=37,q=43,c=5,a=3,o=c+a,v=n-o,ld=n+3,nw=71;
  std::mt19937 rng(17);
  auto randomize=[&](Array& data) {
    for (auto& value : data) value=std::uniform_real_distribution<double>(-.2,.2)(rng);
  };
  Array tri(q*n*(n+1)/2), x(ld*o), t(n*o), w(q*nw), virt(n*v);
  randomize(tri); randomize(x); randomize(t); randomize(w); randomize(virt);
  Array raw(q*n*n), metric(q*q), white(tri.size());
  randomize(raw); randomize(metric);
  std::fill(tri.begin(),tri.end(),0.);
  for (int j=0; j<n; ++j) for (int i=0; i<=j; ++i)
    for (int p=0;p<q;++p) for (int r=0;r<q;++r)
      tri[p+q*(j*(j+1)/2+i)]+=metric[p+q*r]*raw[r+q*(i+n*j)];
  auto df=bagel::gpu::make_cas_df(0,.8,q,n,c,a,ozaki,raw.data(),metric.data(),white.data());
  check("whitening",white,tri);
  auto L=[&](int p,int mu,int nu) {
    int j=std::max(mu,nu);
    return tri[p+q*(j*(j+1)/2+std::min(mu,nu))];
  };
  Array h(q*o*n), ref(h.size()), f(n*n,.25), fref=f, s(nw*n*n), sr(s.size());
  df->half(x.data(),ld,o,h.data());
  df->gram(o,-.6,f.data());
  df->sources(w.data(),nw,s.data());
  for (int mu=0; mu<n; ++mu) for (int p=0; p<q; ++p) for (int nu=0; nu<n; ++nu) {
    for (int i=0;i<o;++i) ref[p+q*(i+o*mu)]+=L(p,mu,nu)*x[nu+ld*i];
    for (int j=0;j<nw;++j) sr[mu+n*(nu+n*j)]+=L(p,mu,nu)*w[p+q*j];
  }
  for (int mu=0;mu<n;++mu) for (int nu=0;nu<n;++nu) for (int k=0;k<q*o;++k)
    fref[mu+n*nu]-=.6*ref[k+q*o*mu]*ref[k+q*o*nu];
  check("half",h,ref); check("gram",f,fref); check("sources",s,sr);
  Array lc(q*c*n),la(q*a*n),cc(q*c*c),ca(q*c*a),ac(q*a*c),diag(c*v,.01),dr=diag;
  for (int mu=0;mu<n;++mu) for (int p=0;p<q;++p) for (int i=0;i<o;++i) {
    double z=ref[p+q*(i+o*mu)];
    if (i<c) lc[p+q*(i+c*mu)]=z;
    else la[p+q*(i-c+a*mu)]=z;
    for (int j=0;j<o;++j) {
      double b=z*x[mu+ld*j];
      if (i<c && j<c) cc[p+q*(i+c*j)]+=b;
      if (i<c && j>=c) ca[p+q*(i+c*(j-c))]+=b;
      if (i>=c && j<c) ac[p+q*(i-c+a*j)]+=b;
    }
  }
  df->diagonal(lc.data(),virt.data(),v,diag.data());
  for (int i=0;i<c;++i) for (int j=0;j<v;++j) for (int p=0;p<q;++p) {
    double z=0.;
    for (int mu=0;mu<n;++mu) z+=lc[p+q*(i+c*mu)]*virt[mu+n*j];
    dr[j+v*i]+=12.*z*z;
  }
  check("diagonal",diag,dr);
  Array occ(n*o), cc2(cc.size()), ca2(ca.size());
  for (int j=0;j<o;++j) std::copy_n(x.data()+j*ld,n,occ.data()+j*n);
  std::fill(diag.begin(),diag.end(),.01);
  Array kept(lc.size()), fk(n*n,.125), fkref=fk, rho(q);
  for (int p=0;p<q;++p) for (int k=0;k<n*c;++k)
    rho[p]+=1.7*lc[p+q*k]*occ[k/c+n*(k%c)];
  for (int i=0;i<n;++i) for (int j=0;j<n;++j) {
    for (int p=0;p<q;++p) fkref[i+n*j]+=rho[p]*L(p,i,j);
    for (int r=0;r<q*c;++r) fkref[i+n*j]-=.6*lc[r+q*c*i]*lc[r+q*c*j];
  }
  if (!df->build_fock(occ.data(),c,-.6,1.7,fk.data(),true))
    throw std::runtime_error("unexpected closed Fock fallback");
  check("resident_jk",fk,fkref);
  // A rectangular MO basis catches accidental use of n instead of d as stride.
  {
    constexpr int d=n-2, nv=d-o, nr=c*a+o*nv;
    Array mo(n*d), core(n*n), active(n*n), density(a*a), qxr(d*a), fc(d*d), fa(d*d), grad(nr);
    randomize(mo); randomize(core); randomize(active); randomize(density); randomize(qxr);
    double rms=0.;
    if (!df->project_focks(nv,mo.data(),core.data(),active.data(),density.data(),qxr.data(),
                           fc.data(),fa.data(),grad.data(),rms))
      throw std::runtime_error("unexpected MO projection fallback");
    auto project=[&](const Array& ao) {
      Array m(d*d);
      for (int j=0;j<d;++j) for (int i=0;i<d;++i)
        for (int k=0;k<n;++k) for (int l=0;l<n;++l)
          m[i+d*j]+=mo[k+n*i]*ao[k+n*l]*mo[l+n*j];
      return m;
    };
    auto fr=project(core), ar=project(active);
    check("core_mo",fc,fr);
    check("active_mo",fa,ar);
    Array gr(nr);
    for (int j=0;j<a;++j) for (int i=0;i<d;++i) {
      if (i>=c && i<o) continue;
      double z=qxr[i+d*j];
      for (int k=0;k<a;++k) z+=fr[i+d*(c+k)]*density[k+a*j];
      if (i<c) gr[i+c*j]=4.*(fr[i+d*(c+j)]+ar[i+d*(c+j)])-2.*z;
      else gr[c*a+i-o+nv*j]=2.*z;
    }
    for (int i=0;i<c;++i) for (int j=0;j<nv;++j)
      gr[c*a+nv*(a+i)+j]=4.*(fr[o+j+d*i]+ar[o+j+d*i]);
    check("orbital_gradient",grad,gr);
    double sum=0.;
    for (double z:gr) sum+=z*z;
    check("orbital_rms",{rms},{std::sqrt(sum/nr)});
    double energy=0.,expected=0.;
    if (!df->core_energy(c,mo.data(),core.data(),active.data(),energy))
      throw std::runtime_error("unexpected core energy fallback");
    for (int i=0;i<c;++i) expected+=fr[i+d*i]+ar[i+d*i];
    check("core_energy",{energy},{expected});

    // Independent full-space Taylor series. Include a zero VC column,
    // nonzero CA, rectangular C, and a step on the device cut-off.
    Array step(nr), k(d*d), rotated(n*d);
    randomize(step);
    std::fill_n(step.begin()+c*a+nv*a,nv,0.);
    double norm=0.;
    for (double t:step) norm+=t*t;
    for (double& t:step) t*=1.25/std::sqrt(norm);
    auto skew=[&](int i,int j,double t) { k[i+j*d]=t; k[j+i*d]=-t; };
    for (int j=0;j<a;++j) for (int i=0;i<c;++i) skew(c+j,i,step[i+c*j]);
    for (int j=0;j<o;++j) for (int i=0;i<nv;++i)
      skew(o+i,j,step[c*a+i+nv*(j<c ? a+j : j-c)]);
    Array term=mo,updated=mo;
    for (int order=1;order<=32;++order) {
      Array next(n*d);
      for (int j=0;j<d;++j) for (int l=0;l<d;++l) for (int i=0;i<n;++i)
        next[i+j*n]+=term[i+l*n]*k[l+j*d]/order;
      term.swap(next);
      for (size_t i=0;i<term.size();++i) updated[i]+=term[i];
    }
    if (!df->orbital_update(nv,mo.data(),step.data(),1.25,rotated.data()) ||
         df->orbital_update(nv,mo.data(),step.data(),1.26,rotated.data()))
      throw std::runtime_error("unexpected orbital update fallback");
    check("orbital_update",rotated,updated);
  }
  df->copy_closed(kept.data());
  check("resident_closed",kept,lc);
  Array ra(la.size()), white_a(la.size()), ref_a(la.size());
  randomize(ra);
  for (int j=0;j<a*n;++j) for (int p=0;p<q;++p) for (int k=0;k<q;++k)
    ref_a[p+q*j]+=metric[p+q*k]*ra[k+q*j];
  if (!df->whiten_active(ra.data(),metric.data(),white_a.data()))
    throw std::runtime_error("unexpected active whitening fallback");
  check("active_whiten",white_a,ref_a);
  Array identity(q*q), aa_stage(q*a*a), aa_ref(q*a*a), copied_a(la.size());
  for (int i=0;i<q;++i) identity[i+q*i]=1.;
  if (!df->stage_active(la.data(),identity.data(),occ.data()+n*c,aa_stage.data()))
    throw std::runtime_error("unexpected staging fallback");
  for (int j=0;j<a;++j) for (int k=0;k<q*a;++k) for (int i=0;i<n;++i)
    aa_ref[k+q*a*j]+=la[k+q*a*i]*occ[i+n*(c+j)];
  check("active_aa",aa_stage,aa_ref);
  df->copy_active(copied_a.data());
  check("compact_active",copied_a,la);
  df->diagonal(nullptr,virt.data(),v,diag.data(),occ.data(),cc2.data(),ca2.data());
  check("combined_vc",diag,dr); check("combined_cc",cc2,cc); check("combined_ca",ca2,ca);
  Array dcc(q*c), dc_ref(q*c);
  for (int i=0;i<c;++i) std::copy_n(cc.data()+q*i*(c+1),q,dc_ref.data()+q*i);
  std::fill(diag.begin(),diag.end(),.01);
  df->diagonal(nullptr,virt.data(),v,diag.data(),occ.data(),dcc.data(),ca2.data(),true);
  check("resident_cc_diagonal",dcc,dc_ref);
  Array vd(v*o),cd(c*2*a),vr(v*o),cr(c*2*a);
  if (!df->project_sources(w.data(),virt.data(),v,occ.data(),vd.data(),cd.data()))
    throw std::runtime_error("unexpected projection fallback");
  for (int i=0;i<n;++i) for (int j=0;j<n;++j) {
    for (int k=0;k<o;++k) for (int l=0;l<v;++l)
      vr[l+v*k]+=virt[i+n*l]*sr[i+n*(j+n*k)]*virt[j+n*l];
    for (int k=0;k<2*a;++k) for (int l=0;l<c;++l)
      cr[l+c*k]+=occ[i+n*l]*sr[i+n*(j+n*(k+c))]*occ[j+n*l];
  }
  check("virtual_projection",vd,vr);
  check("closed_projection",cd,cr);
  Array staged_ac(ac.size()), staged_mc(c*a*a), staged_g(v*a*a);
  if (!df->active_grams(nullptr,occ.data(),virt.data(),v,staged_ac.data(),staged_mc.data(),staged_g.data()))
    throw std::runtime_error("unexpected staged Gram fallback");
  check("compact_ac",staged_ac,ac);
  // Retry the same diagonal before consuming the compact halves. A
  // planner may skip single precision on this small shape. The CC, CA
  // and AC blocks reused by the Hessian must always match the reference.
  using Guard=bagel::gpu::plan::TrialGuard;
  for (Guard guard : {Guard::none,Guard::denominator}) {
    df->trial_precision(0,guard);
    std::fill(diag.begin(),diag.end(),.01);
    df->diagonal(nullptr,virt.data(),v,diag.data(),occ.data(),dcc.data(),ca2.data(),true);
    if (!df->active_grams(nullptr,occ.data(),virt.data(),v,staged_ac.data(),staged_mc.data(),staged_g.data()) ||
        !df->project_sources(w.data(),virt.data(),v,occ.data(),vd.data(),cd.data()))
      throw std::runtime_error("unexpected adaptive projection fallback");
    check("adaptive_cc",dcc,dc_ref);
    check("adaptive_ca",ca2,ca);
    check("adaptive_ac",staged_ac,ac);
    if (guard==Guard::denominator) {
      if (df->mixed_diagonal()) throw std::runtime_error("retry used single precision");
      check("retry_diagonal",diag,dr);
      check("retry_virtual",vd,vr);
      check("retry_closed",cd,cr);
    }
  }
  df->pairs(nullptr,nullptr,nullptr,ca.data(),ac.data(),nullptr,nullptr,nullptr,true);
  df->copy_closed(kept.data());
  check("paired_closed",kept,lc);
  df->copy_active(copied_a.data());
  check("paired_active",copied_a,la);
  Array y(n*o);
  df->response(t.data(),t.data()+n*c,y.data(),y.data()+n*c);
  // Independent per-auxiliary expansion, no packed RHS or fused trace.
  auto jk=[&](const Array& trial) {
    Array yr(n*o);
    for (int p=0;p<q;++p) {
      Array u(n*o);
      for (int i=0;i<o;++i) for (int mu=0;mu<n;++mu) for (int nu=0;nu<n;++nu)
        u[mu+n*i]+=L(p,mu,nu)*trial[nu+n*i];
      for (int i=0;i<o;++i) for (int j=0;j<o;++j) {
        double rho=0.,m=0.,b=0.;
        for (int mu=0;mu<n;++mu) {
          rho+=ref[p+q*(j+o*mu)]*trial[mu+n*j];
          m+=ref[p+q*(i+o*mu)]*trial[mu+n*j];
          b+=ref[p+q*(j+o*mu)]*x[mu+ld*i];
        }
        for (int mu=0;mu<n;++mu)
          yr[mu+n*i]+=((i<c)+(j<c))*(rho*ref[p+q*(i+o*mu)]-.25*(ref[p+q*(j+o*mu)]*m+u[mu+n*j]*b));
      }
    }
    return yr;
  };
  check("response",y,jk(t));

  // Deliberately nonsymmetric, singular gamma catches transposes and
  // makes an inverse-density formulation invalid. Q' and Q'' are independent.
  Array gamma(a*a),rdm2(a*a*a*a),aa_g(q*a*a);
  randomize(gamma); randomize(rdm2); randomize(aa_g);
  std::fill_n(gamma.begin(),a,0.);
  df->pairs(lc.data(),la.data(),cc.data(),ca.data(),ac.data(),gamma.data(),rdm2.data(),aa_g.data());
  Array yc(n*c),ya(n*a);
  df->response(t.data(),t.data()+n*c,yc.data(),ya.data());
  // Original route: apply gamma on the right of Ta and then of Ya.
  Array weighted(n*o);
  std::copy_n(t.begin(),n*c,weighted.begin());
  auto weight=[&](const double* src,double* dst) {
    for (int j=0;j<a;++j) for (int k=0;k<a;++k) for (int mu=0;mu<n;++mu)
      dst[mu+n*j]+=src[mu+n*k]*gamma[k+a*j];
  };
  weight(t.data()+n*c,weighted.data()+n*c);
  const auto yjk=jk(weighted);
  check("fused_yc",yc,Array(yjk.begin(),yjk.begin()+n*c));
  Array ya_ref(n*a);
  weight(yjk.data()+n*c,ya_ref.data());
  for (int p=0;p<q;++p) {
    Array db(a*a);
    for (int l=0;l<a;++l) for (int k=0;k<a;++k) for (int mu=0;mu<n;++mu)
      db[k+a*l]+=la[p+q*(k+a*mu)]*t[mu+n*(c+l)]+la[p+q*(l+a*mu)]*t[mu+n*(c+k)];
    for (int j=0;j<a;++j) for (int i=0;i<a;++i) {
      double dg=0.;
      for (int kl=0;kl<a*a;++kl) dg+=db[kl]*rdm2[kl+a*a*(i+a*j)];
      for (int mu=0;mu<n;++mu) {
        ya_ref[mu+n*j]+=.25*la[p+q*(i+a*mu)]*dg;
        for (int nu=0;nu<n;++nu)
          ya_ref[mu+n*j]+=.25*L(p,mu,nu)*aa_g[p+q*(i+a*j)]*t[nu+n*(c+i)];
      }
    }
  }
  check("fused_ya",ya,ya_ref);

  // Change just the CA projection. AC must come from its own Gram input,
  // not a transpose of CA. Compare both retained and host-fallback AC.
  {
    Array orbital=occ, mixed=ca, coupled(ca.size()), cy(n*c), ay(n*a);
    for (int j=0;j<a;++j) {
      orbital[n*(c+j)]+=.1;
      for (int i=0;i<q*c;++i) mixed[i+q*c*j]+=.1*lc[i];
    }
    df->pairs(lc.data(),la.data(),cc.data(),mixed.data(),ac.data(),gamma.data(),rdm2.data(),aa_g.data());
    df->response(t.data(),t.data()+n*c,cy.data(),ay.data());
    for (bool fallback : {true,false}) {
      if (!df->build_fock(occ.data(),c,-.6,1.7,fk.data(),true) ||
          !df->stage_active(la.data(),identity.data(),occ.data()+n*c,aa_stage.data()))
        throw std::runtime_error("unexpected compact pair fallback");
      for (Guard guard : {Guard::none,Guard::denominator}) {
        df->trial_precision(0,guard);
        std::fill(diag.begin(),diag.end(),.01);
        df->diagonal(nullptr,virt.data(),v,diag.data(),orbital.data(),dcc.data(),nullptr,true);
        if (!fallback && !df->active_grams(nullptr,occ.data(),virt.data(),v,nullptr,staged_mc.data(),staged_g.data()))
          throw std::runtime_error("unexpected resident AC fallback");
        if (!df->project_sources(w.data(),virt.data(),v,occ.data(),vd.data(),cd.data()))
          throw std::runtime_error("unexpected compact source fallback");
      }
      if (fallback) {
        df->copy_ca(coupled.data());
        check("coupling_ca",coupled,mixed);
      }
      df->pairs(nullptr,nullptr,nullptr,nullptr,fallback ? ac.data() : nullptr,
                gamma.data(),rdm2.data(),aa_g.data(),true);
      df->response(t.data(),t.data()+n*c,yc.data(),ya.data());
      check(fallback ? "host_ac_yc" : "resident_ac_yc",yc,cy);
      check(fallback ? "host_ac_ya" : "resident_ac_ya",ya,ay);
    }
  }

  // With zero AO projections and Fvv=I/4 the VC block is exactly identity.
  // The augmented 2x2 problem [1 g; g 0] has a closed-form lowest root.
  {
    constexpr int nr=c*a+o*v;
    Array mo(n*n), fc(n*n), fa(n*n), qxr(n*a), g(nr), denom(nr,1.), sigma(nr), step(nr), target(nr);
    for (int i=o;i<n;++i) fa[i+n*i]=.25;
    g.back()=.1;
    if (!df->hessian(v,mo.data(),fc.data(),fa.data(),qxr.data(),g.data(),sigma.data()))
      throw std::runtime_error("unexpected HVP fallback");
    check("identity_vc",sigma,g);
    if (df->begin_micro(v,8,g.data(),denom.data())) {
      double lambda,epsilon,length;
      df->micro_product(v,mo.data(),fc.data(),fa.data(),qxr.data());
      const double err=df->micro_residual(lambda,epsilon,length);
      df->end_micro(step.data());
      const double root=.5*(1.-std::sqrt(1.+4.*g.back()*g.back()));
      target.back()=root/g.back();
      check("ah_step",step,target);
      check("ah_scalars",{lambda,epsilon,length,err},{1.,root,std::abs(target.back()),0.});
    }
#ifdef BAGEL_CUSOLVER
    else throw std::runtime_error("unexpected AugHess fallback");
#endif
  }

  // Active macro contractions. Compare the two outputs separately before
  // symmetrization so even an exchange transpose is visible.
  Array la_device(la.size()),ex(n*n),ex_ref(n*n),qao(n*a),q_ref(n*a);
  // Stage twice the reference LA, then immediately replace the operand
  // with an independent half(A). The saved LA must survive that call.
  Array twice=la,staged_ex(n*n),staged_q(n*a);
  for (auto& z:twice) z*=2.;
  if (!df->build_fock(occ.data(),c,-.6,1.7,fk.data(),true) ||
      !df->stage_active(twice.data(),identity.data(),occ.data()+n*c,aa_stage.data()) ||
      !df->active_fock(gamma.data(),aa_g.data(),staged_ex.data(),staged_q.data()))
    throw std::runtime_error("unexpected staged exchange fallback");
  df->half(x.data()+ld*c,ld,a,la_device.data());
  if (!df->active_fock(gamma.data(),aa_g.data(),ex.data(),qao.data())) {
    std::cerr<<"active_fock scratch unexpectedly unavailable\n";
    ++failed;
  }
  for (int p=0;p<q;++p) for (int i=0;i<a;++i) for (int j=0;j<a;++j)
    for (int mu=0;mu<n;++mu) {
      const double z=la[p+q*(i+a*mu)];
      q_ref[mu+n*j]+=z*aa_g[p+q*(i+a*j)];
      for (int nu=0;nu<n;++nu)
        ex_ref[mu+n*nu]-=.5*z*gamma[j+a*i]*la[p+q*(j+a*nu)];
    }
  check("active_exchange",ex,ex_ref); check("active_qao",qao,q_ref);
  for (auto& z:staged_ex) z*=.25;
  for (auto& z:staged_q) z*=.5;
  check("staged_exchange",staged_ex,ex_ref); check("staged_qao",staged_q,q_ref);
  df->copy_active(copied_a.data());
  check("preserved_staged_half",copied_a,twice);
  Array active_ac(ac.size()),mc(c*a*a),mv(v*a*a),mc_ref(mc.size()),mv_ref(mv.size());
  if (!df->active_grams(la_device.data(),occ.data(),virt.data(),v,active_ac.data(),mc.data(),mv.data())) {
    std::cerr<<"active_grams scratch unexpectedly unavailable\n";
    ++failed;
  }
  for (int p=0;p<q;++p) for (int k=0;k<c+v;++k) {
    const double* orbital=k<c ? occ.data()+k*n : virt.data()+(k-c)*n;
    Array b(a);
    for (int i=0;i<a;++i) for (int mu=0;mu<n;++mu)
      b[i]+=la[p+q*(i+a*mu)]*orbital[mu];
    for (int j=0;j<a;++j) for (int i=0;i<a;++i) {
      if (k<c) mc_ref[k+c*(i+a*j)]+=b[i]*b[j];
      else mv_ref[i+a*(j+a*(k-c))]+=b[i]*b[j];
    }
  }
  check("active_ac",active_ac,ac); check("active_mcaa",mc,mc_ref); check("active_g_av",mv,mv_ref);
}
int main(int argc,char**) {
  test(false);
  if (argc>1) test(true);
  std::cout<<"failed="<<failed<<" abs_fallback="<<fallback<<"\n";
  return failed!=0;
}
