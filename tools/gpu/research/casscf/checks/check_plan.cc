// SPDX-License-Identifier: GPL-3.0-or-later
// Host-only tests for the numerical planner, no molecule or CUDA required.
#include <src/multi/casscf/cuda/plan.h>
#include <src/multi/casscf/cuda/ci/plan.h>
#include <src/multi/casscf/cuda/ci/precondition.h>
#include <cassert>
#include <climits>
#include <cmath>
#include <iostream>

using namespace bagel::gpu::plan;

static void check_davidson_correction() {
  using bagel::gpu::ci_dav::corrected_step;
  const double cutoff=-1./FLT_MIN, inf=std::numeric_limits<double>::infinity();
  const double nan=std::numeric_limits<double>::quiet_NaN();
  for (double den : {-.1,std::nextafter(-.1,-inf),-.3,-5.,cutoff,
                     std::nextafter(cutoff,-inf),-DBL_MAX}) {
    for (double r : {0.,-0.,DBL_MIN,std::numeric_limits<double>::denorm_min(),
                     -1.e-70,1.e-10,-.02,1.,DBL_MAX/16.}) {
      const double ref=r/den,got=corrected_step(r,den);
      assert(std::isfinite(got) && std::signbit(got)==std::signbit(ref));
      assert(std::abs(got-ref)<=std::max(1.e-12*std::abs(ref),DBL_MIN));
      if (den<cutoff) assert(got==ref);
    }
  }
  for (double r : {DBL_MAX,-DBL_MAX,inf,-inf})
    for (double den : {-.1,-1.,-2.}) assert(corrected_step(r,den)==r/den);
  assert(std::isnan(corrected_step(nan,-1.)));
  assert(std::isnan(corrected_step(1.,nan)));
  assert(std::isnan(corrected_step(inf,-inf)));
  assert(corrected_step(1.,-inf)==0.);

  // Full-vector norm over the clamp and a range of normal FP32 reciprocals.
  double error=0.,actual=0.,reference=0.;
  for (int i=0;i<8192;++i) {
    const double r=std::sin(i+1.);
    const double den=std::min(-.1,-std::ldexp(1.+(i%127)/127.,i%132-6));
    const double ref=r/den,got=corrected_step(r,den);
    error=std::hypot(error,got-ref);
    actual=std::hypot(actual,got);
    reference=std::hypot(reference,ref);
  }
  assert(std::isfinite(error) && error<=1.e-12*std::max({1.,actual,reference}));
}

static void check_resident_layout() {
  // q*n dominates. The aligned response arena holds two 400-element
  // tensors, so S aliases X and the host transfer needs just 7*12 slots.
  constexpr size_t fixed=78*16+2*80*12+2*400+84+2*12*5+4+16;
  constexpr size_t slab=16*12;
  auto plan=[](size_t budget,bool ozaki=true) {
    return resident_layout(12,16,3,2,budget,ozaki);
  };
  assert(!plan(fixed+slab-1).batch);
  auto single=plan(fixed+slab);
  assert(single.fixed==fixed && single.saved==400-84);
  assert(single.storage.reuse_s && !single.storage.reuse_p);
  assert(single.batch==1 && single.source_batch==2 && single.panel==slab && !single.ozaki);
  assert(!plan(fixed+2*slab-1).ozaki);
  auto dual=plan(fixed+2*slab);
  assert(dual.ozaki && dual.batch==1 && dual.panel==slab);
  assert(plan(fixed+2*slab,false).batch==2);
  const size_t host=78*16*sizeof(double);
  const size_t stream_min=fixed-78*16+2*slab;
  assert(!plan(stream_min).batch);
  assert(!streamed_layout(12,16,3,2,stream_min-1,host).batch);
  assert(!streamed_layout(12,16,3,2,stream_min,host-1).batch);
  auto streamed=streamed_layout(12,16,3,2,stream_min,host);
  assert(streamed.batch==1 && streamed.fixed+streamed.panel==stream_min && !streamed.ozaki);
  assert(streamed.panel>=12*12 && streamed.panel>=12*16);
  // n*n dominates. Even when a single Q panel fits, X needs one AO
  // square. Requiring both panels first would reject a usable FP64 path.
  constexpr size_t base=190*5+2*20*19+3*80+2*19*4+4+16;
  assert(!resident_layout(19,5,2,2,base+360,true).batch);
  auto square=resident_layout(19,5,2,2,base+361,true);
  assert(square.batch==3 && square.source_batch==1 && square.panel==361 && !square.ozaki);
  assert(!resident_layout(19,4,2,2,100000,true).batch);
  assert(!resident_layout(12,0,3,2,100000,true).batch);
  assert(!valid_df_dimensions(12,16,INT_MAX,INT_MAX));
  assert(!valid_df_dimensions(12,INT_MAX,3,2));
  assert(!valid_df_dimensions(INT_MAX,16,3,2));
  assert(!response_storage(12,0,3,2,0).slot);
}

static void check_ci_memory() {
  const size_t compact=streamed_bytes(12,200000,900000,3,10000000,2000000,2000000);
  assert(compact>0);
  const size_t full=compact*2;
  assert(ci_route(full,full,compact)==CiRoute::batched);
  assert(ci_route(full-1,full,compact)==CiRoute::streamed);
  assert(ci_route(compact,full,compact)==CiRoute::streamed);
  assert(ci_route(compact-1,full,compact)==CiRoute::host);
  assert(ci_route(compact,full,0)==CiRoute::host);
  assert(ci_route(full,full,0)==CiRoute::batched);
  assert(streamed_bytes(14,1<<22,1<<24,3,UINT_MAX,1,1)>0);
  assert(!streamed_bytes(14,(1<<22)+1,1<<24,3,1,1,1));
  assert(!streamed_bytes(14,100,200,3,size_t(UINT_MAX)+1,1,1));
  assert(!streamed_bytes(14,100,200,4,1000,1,1));
  assert(!streamed_bytes(15,100,200,3,1000,1,1));
  assert(!streamed_bytes(12,100,200,3,1000,0,1));
  assert(streamed_bytes(12,100,200,3,1000,11,12)-
         streamed_bytes(12,100,200,3,1000,10,10)==3*12);
}

int main() {
  check_ci_memory();
  check_davidson_correction();
  check_resident_layout();
  {
    const std::vector<double> levels={-20.,-19.};
    TrialPolicy policy;
    const double t=1.e-8;
    assert(policy.select(1.e-3,t,levels,false)==TrialGuard::none);
    assert(policy.select(1.e-3,t,levels,false)==TrialGuard::none);
    assert(policy.select(1.e-3,t,levels,false)==TrialGuard::stalled);
    assert(policy.select(8.e-4,t,levels,false)==TrialGuard::stalled);
    assert(policy.select(1.e-4,t,levels,false)==TrialGuard::none);
    assert(policy.select(1.e-3,t,levels,false)==TrialGuard::stalled);
    assert(policy.select(1.e-4,t,levels,true)==TrialGuard::rejected);
    assert(policy.select(1.e-5,t,levels,false)==TrialGuard::none);
    assert(policy.select(6*t,t,levels,false)==TrialGuard::predicted);
    assert(policy.select(3*t,t,levels,false)==TrialGuard::final_step);
    assert(policy.select(11*t,t,levels,false)==TrialGuard::final_step);
    for (bool enable : {false,true}) {
      TrialPolicy test;
      test.cumulative_recovery=enable;
      assert(test.select(1.e-3,t,levels,false)==TrialGuard::none);
      assert(test.select(1.e-3,t,levels,false)==TrialGuard::none);
      assert(test.select(1.e-3,t,levels,false)==TrialGuard::stalled);
      assert(test.select(8.e-4,t,levels,false)==TrialGuard::stalled);
      assert(test.select(7.e-4,t,levels,true)==TrialGuard::rejected);
      assert(test.select(6.e-4,t,levels,false)==TrialGuard::stalled);
      const auto expected=enable ? TrialGuard::none : TrialGuard::stalled;
      assert(test.select(5.e-4,t,levels,false)==expected);
      assert(test.select(2.e-4,t,{-5.,-5.+1.e-8},false)==TrialGuard::gap);
      assert(test.select(8*t,t,levels,false)==TrialGuard::predicted);
      assert(test.select(7*t,t,levels,false)==TrialGuard::final_step);
    }
    assert(TrialPolicy{}.select(2*t,t,levels,false)==TrialGuard::final_step);
    assert(TrialPolicy{}.select(1.e-3,t,{-5.,-4.,-5.+1.e-8},false)==TrialGuard::gap);
    assert(TrialPolicy{}.select(NAN,t,levels,false)==TrialGuard::invalid);
    assert(TrialPolicy{}.select(1.e-3,t,{INFINITY},false)==TrialGuard::invalid);
    assert(TrialPolicy{}.select(1.e-3,0.,levels,false)==TrialGuard::invalid);
    double diag[]={1.,-3.,1.e-10};
    assert(!fragile_diagonal(diag,2) && fragile_diagonal(diag,3));
    diag[2]=NAN;
    assert(fragile_diagonal(diag,3));
  }
  // Include odd dimensions where alignment consumes part of a slot.
  for (int n : {46,64,81,96,201,778}) for (int q : {33,128,2876})
    for (int o : {8,17,27,32,92}) if (o<n) {
      const int c=o-4;
      const size_t qo=size_t(q)*o;
      auto layout=response_storage(n,q,c,4,qo*n);
      assert(layout.slot%32==0 && layout.slot>=qo*o);
      assert(layout.tmp<=qo*o && layout.swapped<=qo*o);
      if (layout.reuse_p) assert(qo*n>=3*layout.slot);
      if (layout.reuse_s) assert(qo*n>=2*layout.slot);
      assert(!response_storage(n,q,c,4,0).reuse_p);
    }
  auto wide=response_storage(96,128,28,4,128*96*4*2);
  assert(wide.reuse_p && wide.reuse_s);
  auto narrow=response_storage(64,128,24,4,128*64*4*2);
  assert(!narrow.reuse_p && narrow.reuse_s);
  Hardware tensor, native;
  tensor.fp64=500; tensor.ozaki=3500; tensor.bandwidth=800;
  native.fp64=12000; native.bandwidth=1200;
  // The same CSF shape can be compute limited or bandwidth limited.
  tensor.sm=64; tensor.l2=4U<<20;
  native.sm=100; native.l2=16U<<20;
  assert(prefer_single(tensor,15000.,4096,512,512));
  assert(!prefer_single(native,500.,4096,512,512));
  assert(!prefer_single(Hardware{},15000.,4096,512,512));
  assert(!prefer_single(tensor,INFINITY,4096,512,512));
  assert(df_trial_candidate(tensor,512,1000,36,8,1000,4));
  assert(!df_trial_candidate(tensor,128,400,20,12,30000,8));
  assert(!df_trial_candidate(Hardware{},512,1000,36,8,1000,4));
  CiPlan ci_slow{tensor,160,600,24}, ci_fast{native,160,600,24};
  const size_t space=size_t(2)<<30;
  {
    auto mixed=ci_slow;
    constexpr int rows=12000,roots=5;
    constexpr size_t nnz=13000000;
    constexpr size_t needed=sizeof(float)*(nnz+8*rows)+sizeof(double)*rows;
    assert(!mixed.trial_cache(rows,roots,nnz,needed));
    mixed.adaptive_davidson=true;
    assert(mixed.trial_cache(rows,roots,nnz,needed));
    assert(!mixed.trial_cache(rows,roots,nnz,needed-1));
    assert(!mixed.trial_cache(rows,9,nnz,space));
    assert(!mixed.trial_cache(rows,roots,0,space));
    assert(!mixed.schur_trial(rows,nnz,.001));
    assert(!mixed.schur_order(rows,roots,nnz,48));
    mixed.adaptive_schur=true;
    assert(mixed.schur_trial(rows,nnz,.001));
    assert(!mixed.schur_trial(rows,nnz,1.e-6));
    assert(!mixed.schur_trial(rows,nnz,NAN));
    const int k=mixed.schur_order(rows,roots,nnz,48);
    assert(k>0 && k%32==0 && size_t(k)*k*100<=nnz);
    assert(4*sizeof(double)*k*k<=mixed.device.l2);
    assert(!mixed.schur_order(rows,roots,nnz,0));
    assert(!mixed.schur_order(rows,roots,0,48));
    assert(!mixed.schur_order(rows,9,nnz,48));
    assert(mixed.schur_order(rows,roots,nnz,4)<k);
    auto limited=mixed;
    limited.device.l2/=4;
    assert(limited.schur_order(rows,roots,nnz,48)<k);
    limited.device.l2=0;
    assert(!limited.schur_order(rows,roots,nnz,48));
    limited=mixed;
    limited.schur_block=false;
    assert(!limited.schur_order(rows,roots,nnz,48));
    mixed.device.launch_us=100.;
    assert(!mixed.schur_order(rows,roots,nnz,48));
    assert(!mixed.trial_cache(80,roots,200,space));
    mixed.device.fp64=0.;
    assert(!mixed.trial_cache(rows,roots,nnz,space));
    assert(dav_trial(0.,1.e-4,1.e-8));
    assert(!dav_trial(1.e-5,2.e-5,1.e-8));
    assert(!dav_trial(1.e-6,1.e-7,1.e-8));
    assert(!dav_trial(0.,NAN,1.e-8));
    assert(CiPlan::dav_image(rows,nnz,40000,1.e-6,1.e-8));
    assert(!CiPlan::dav_image(rows,nnz,40000,0.,1.e-8));
    assert(!CiPlan::dav_image(rows,nnz,40000,1.e-4,1.e-8));
    assert(!CiPlan::dav_image(rows,nnz,40000,1.e-6,1.e-11));
    assert(!CiPlan::dav_image(rows,nnz,40000,NAN,1.e-8));
  }
  assert(ci_slow.prefer_matrix(12000,55,8,13000000));
  assert(!ci_fast.prefer_matrix(12000,55,8,13000000));
  assert(!ci_slow.prefer_matrix(12000,55,1,13000000));
  assert(!ci_slow.prefer_matrix(128,15,4,100));
  auto absent=ci_slow;
  absent.device.bandwidth=0;
  assert(!absent.prefer_matrix(12000,55,8,13000000));
  absent.device.bandwidth=NAN;
  assert(!absent.prefer_matrix(12000,55,8,13000000));
  assert(absent.device.cost(64,8,32)==2.*64*8*32);
  assert(!df_trial_candidate(absent.device,512,1000,36,8,1000,4));
  auto wide_basis=ci_slow;
  wide_basis.ao=1200; wide_basis.aux=5000;
  assert(ci_slow.fits(12000,55,8,90000000,13000000,ci_slow.matrix_budget(space)));
  assert(!ci_slow.fits(12000,55,8,90000000,13000000,wide_basis.matrix_budget(space)));
  assert(ci_slow.matrix_budget(1024)==0);
  assert(!ci_slow.fits(12000,55,9,32,32,space));
  assert(!ci_slow.fits(65536,1,2,32,32,space));
  assert(!ci_slow.fits(1,256,1,1,1,space));
  assert(!ci_slow.fits(1,1,1,INT_MAX,0,space));
  const size_t exact=10*120+14*60+8*11+4+8*10*2;
  assert(ci_slow.fits(10,3,2,120,60,exact));
  assert(!ci_slow.fits(10,3,2,120,60,exact-1));
  // Separate the choice of a solver from that of each narrow kernel.
  Hardware device=tensor;
  device.launch_us=2.;
  // A complete CSF spectrum is attractive only when the matrix fits and
  // the expected work is competitive with a Davidson cycle. Test both
  // hardware extremes and the geometry-dependent budget independently.
  CiPlan spectral{device,160,600,24};
  constexpr size_t two_panels=2*128*128*sizeof(double);
  assert(spectral.prefer_spectrum(128,3,12,4096,two_panels));
  spectral.spectrum=false;
  assert(!spectral.prefer_spectrum(128,3,12,4096,two_panels));
  spectral.spectrum=true;
  assert(!spectral.prefer_spectrum(128,3,12,4096,two_panels-1));
  assert(!spectral.prefer_spectrum(128,3,12,4096,wide_basis.matrix_budget(space)));
  assert(!spectral.prefer_spectrum(128,129,12,4096,space));
  assert(!spectral.prefer_spectrum(12000,8,24,700000,space));
  assert(!spectral.prefer_spectrum(480,3,12,4096,space));
  spectral.device.fp64=native.fp64;
  assert(spectral.prefer_spectrum(480,3,12,4096,space));
  spectral.device.l2=two_panels-1;
  assert(!spectral.prefer_spectrum(128,3,12,4096,space));
  assert(!ci_slow.prefer_spectrum(128,3,12,4096,space)); // no latency sample
  const DavidsonTrial narrow_wins{250.,8.,30.,5.,true,true};
  assert(restart_davidson(5,5,105,true,false));
  assert(restart_davidson(8,8,32,true,false));
  assert(!restart_davidson(9,8,189,true,false));  // QR width
  assert(!restart_davidson(3,3,9,true,false));    // split-K scratch
  assert(restart_davidson(3,3,9,false,false));
  assert(!restart_davidson(3,3,63,true,true));    // trial Hamiltonian
  assert(!restart_davidson(3,0,63,true,false));
  auto selected=choose_davidson(device,2048,3,60,narrow_wins);
  assert(selected.incremental && selected.split && selected.fused);
  assert(!choose_davidson(device,60,3,60,narrow_wins).incremental);
  const DavidsonTrial library_wins{3.,6.,6.,9.,true,true};
  assert(!choose_davidson(device,1024,2,16,library_wins).incremental);
  selected=choose_davidson(device,32768,6,144,library_wins);
  assert(selected.incremental && !selected.split && !selected.fused);
  assert(!choose_davidson(native,32768,6,144,library_wins).incremental);
  // A numerical failure or an improvement within launch jitter rejects
  // only that kernel, including when the roofline rates are unavailable.
  auto trial=narrow_wins;
  trial.gram_ok=false;
  selected=choose_davidson(Hardware{},2048,3,60,trial);
  assert(selected.incremental && !selected.split && selected.fused);
  trial=narrow_wins;
  trial.rotate_ok=false;
  selected=choose_davidson(device,2048,3,60,trial);
  assert(selected.split && !selected.fused);
  trial=narrow_wins;
  trial.fused_rotate=trial.blas_rotate-device.launch_us;
  selected=choose_davidson(device,2048,3,60,trial);
  assert(selected.split && !selected.fused);
  trial.split_gram=std::numeric_limits<double>::quiet_NaN();
  assert(!choose_davidson(device,2048,3,60,trial).split);
  trial.blas_gram=0.;
  assert(!choose_davidson(device,2048,3,60,trial).incremental);
  assert(!prefer_trial(device,10.,5.,false));
  assert(!prefer_trial(device,10.,9.,true));
  assert(prefer_trial(device,10.,5.,true));
  assert(gram_splits(1024,16,128,32,64)==8);  // at least one wave
  assert(gram_splits(1024,16,128,32,3)==3);   // limited scratch
  assert(gram_splits(1024,16,128,32,0)==0);
  assert(gram_splits(16384,128,128,32,64)>gram_splits(1024,128,128,32,64));
  assert(gram_splits(16384,128,128,32,64)<gram_splits(16384,128,256,32,64));
  // Reusing a large basis can amortize block projection launches even
  // when the same number of right-hand sides alone cannot.
  assert(!recycle_panel(device,128,2,0));
  assert(recycle_panel(device,128,2,32));
  auto latency_bound=device;
  latency_bound.launch_us=50.;
  assert(!recycle_panel(latency_bound,128,2,32));
  assert(!recycle_panel(Hardware{},4096,4,32));
  constexpr int p=528, q=96;
  auto route=[](Hardware h,int c,int a,int v) {
    return choose(h,p,q,c,a,v,p*(c+2*a),500).left;
  };
  // Synthetic hardware profiles change the best parenthesization.
  assert(route(tensor,3,2,2)==3);
  assert(route(native,3,2,2)==0);
  assert(route(tensor,3,2,8)==0);
  assert(route(tensor,3,6,16)==2);
  assert(route(tensor,8,2,2)==1);
  // No materialization fits. Next give the planner one auxiliary column.
  assert(choose(native,p,q,3,2,8,q-1,8).tile==0);
  assert(!choose(native,p,0,3,2,8,1000,8).tile);
  assert(!choose(native,0,q,3,2,8,1000,8).tile);
  assert(!choose(native,p,q,3,2,0,1000,8).tile);
  assert(!choose(native,p,q,3,2,8,1000,-1).tile);
  assert(!choose(native,p,q,3,INT_MAX,8,1000,8).tile);
  auto small=choose(native,p,q,3,2,8,q,8);
  assert(small.tile==1 && small.left==3 && !std::isfinite(small.scores[0]));
  // One L W for all c+2a sources, not two copies of the active diagonal.
  auto full=choose(native,p,q,3,2,8,p*7,8);
  double expected=native.cost(p,7,q)+native.cost(8,5,p)+native.cost(3,4,p);
  assert(std::abs(full.scores[0]-expected)<1.e-10);
  auto tail=choose(native,p,q,3,2,8,p*(7+8),5,11);
  assert(tail.left==0 && tail.source_tile==8 && tail.tile==5);
  assert(std::abs(tail.cost-expected)<1.e-10);
  assert(choose(native,p,q,3,2,8,p*(7+8),5,6).source_tile==6);
  assert(choose(native,p,q,3,2,8,p*7,5,8).source_tile==5);
  auto t=encoding_tile(241584,778,778);
  assert(!encoding_tile(0,128,128).rows && !encoding_tile(128,128,0).cols);
  assert(t.cols==778 && t.rows*t.cols<=(1<<24));
  tensor.int8=150000;
  tensor.launch_us=2.;
  auto probe=[](Hardware h,int cols,int width=128,int aux=1024) {
    return overlap(h,512,aux,cols,width,512,cols);
  };
  auto rich=probe(tensor,96);
  assert(rich.probe && rich.intensity>rich.balance && rich.slack_ms<=rich.restore_ms);
  assert(!probe(tensor,32).probe && !probe(tensor,96,128,383).probe);
  assert(!probe(native,96).probe && !probe(tensor,96,1).probe);
  auto limited=tensor;
  limited.bandwidth/=2;
  assert(!probe(limited,96).probe);
  limited=tensor;
  limited.launch_us=150;
  assert(!probe(limited,96).probe);
  auto layout=[&](Hardware h,int width,size_t bytes,bool fused) {
    return half_layout(h,97,128,32,width,128,128*width,1024,bytes,fused);
  };
  auto cold=layout(tensor,32,1023,true),warm=layout(tensor,32,4096,true);
  assert(cold.cached==0 && warm.cached==3); // short tail uses a different stride
  // Full coverage still permits a faster direct product. The warmed
  // sample must be valid, whereas a partial cache leaves an uncached tail.
  for (bool fused : {false,true}) {
    auto full=layout(tensor,97,1024,fused);
    assert(full.fully_cached(97) && !warm.fully_cached(97));
    full.measured_ms=warm.measured_ms=2.;
    assert(full.direct_baseline_ms(97,.5)==.5);
    assert(full.direct_baseline_ms(97,3.)==2.);
    assert(warm.direct_baseline_ms(97,.5)==2.);
    for (double bad : {0.,-1.,double(NAN),double(INFINITY)}) {
      assert(full.direct_baseline_ms(97,bad)==0.);
      auto invalid=full;
      invalid.measured_ms=bad;
      assert(invalid.direct_baseline_ms(97,.5)==0.);
    }
  }
  assert(warm.estimate_ms<cold.estimate_ms);
  assert(cold.estimate_ms<layout(tensor,32,0,false).estimate_ms);
  assert(cold.estimate_ms<layout(tensor,8,0,true).estimate_ms);
  auto slow=tensor;
  slow.int8=100;
  assert(cold.estimate_ms<layout(slow,32,0,true).estimate_ms);
  slow=tensor;
  slow.bandwidth/=2;
  assert(cold.estimate_ms<layout(slow,32,0,true).estimate_ms);
  assert(!std::isfinite(layout(native,32,0,true).estimate_ms));
  auto invalid=tensor;
  invalid.bandwidth=NAN;
  assert(!probe(invalid,96).probe && std::isinf(layout(invalid,1,1000000,true).estimate_ms));
  invalid=tensor;
  invalid.launch_us=-1.;
  assert(!prefer_single(invalid,15000.,4096,512,512));
  assert(!probe(invalid,96).probe && std::isinf(direct_ms(invalid,128,64,8,1,8,.1)));
  assert(layout(tensor,0,4096,true).width==0);
  tensor.sm=16;
  assert(direct_ms(tensor,128,64,8,1,8,.1)<direct_ms(tensor,128,64,7,1,8,.1));
  assert(direct_ms(tensor,128,64,16,1,8,.1)<direct_ms(tensor,128,64,8,1,8,.1));
  assert(!std::isfinite(direct_ms(tensor,128,64,0,1,8,.1)));
  assert(std::isinf(direct_ms(tensor,128,64,8,1,8,NAN)));
  assert(std::abs(direct_ms(tensor,17,64,16,1,8,.1)-.296)<1e-12);
  assert(std::abs(direct_ms(tensor,17,64,16,1,8,.1,2)-.298)<1e-12);
  assert(std::abs(direct_ms(tensor,17,65,16,1,8,.1,4)-.2)<1e-12);
  assert(!std::isfinite(direct_ms(tensor,17,64,16,1,8,.1,3)));
  std::cout<<"projection routes, shared sources, bandwidth, latency and layout tests passed\n";
}
