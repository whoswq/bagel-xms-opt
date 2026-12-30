// SPDX-License-Identifier: GPL-3.0-or-later
// Compare the full CUDA T1 transformation and triples feedback with FP64
// cpu_residual at fixed amplitudes. Different reduction orders are allowed
// up to 1e-11 absolute error in each singles and doubles component.
#include <src/cc/cc3_cpu.h>
#include <src/cc/cuda/cc3_search.cuh>
#include "cc3_input.h"

namespace {
using namespace bagel;
using cc3_test::Vec;
using gpu::check;
using cc::cc3::device_detail::Plan;

template<class F>
__global__ void apply(size_t n,F f) {
  const size_t i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i<n) f(i);
}

// Minimal row-major FP64 backend for the production dressing template.
struct Device {
  cublasHandle_t h;

  static cublasOperation_t op(char c) { return c=='N' ? CUBLAS_OP_N:CUBLAS_OP_T; }
  void gemm(char a,char b,int m,int n,int k,double alpha,
            const double* x,const double* y,double beta,double* z) {
    check(cublasDgemm(h,op(b),op(a),n,m,k,&alpha,y,b=='N'?n:k,x,a=='N'?k:m,&beta,z,n));
  }
  void batch(char a,char b,int m,int n,int k,double alpha,const double* x,const double* y,
             double beta,double* z,size_t count,size_t sx,size_t sy) {
    check(cublasDgemmStridedBatched(h,op(b),op(a),n,m,k,&alpha,y,b=='N'?n:k,sy,
                                   x,a=='N'?k:m,sx,&beta,z,n,size_t(m)*n,count));
  }
  template<class F> void map(size_t n,F f) {
    apply<<<(n+255)/256,256>>>(n,f);
    check(cudaGetLastError());
  }
};

// A zero group asks the solver to time candidates. A nonzero one tests
// reuse of a previously selected plan. Limit slots to force partial tails.
double compare(Device device,int o,int v,int requested,int slots) {
  using namespace cc;
  const cc3_test::Sample sample(o,v,false,.05);
  const Layout& l=sample.l;
  Vec ref=sample.r,actual(l.n),cpu(cc3::cpu_words(l,size_t(1)<<24));
  cc3::cpu_residual(l,sample.g.data(),sample.t.data(),ref.data(),cpu.data(),cpu.size(),false);

  constexpr size_t ample=size_t(1)<<26;
  const int g=requested>0 ? requested : 1;
  const Plan full(l,ample,g);
  const size_t cap=slots ? full.fixed+slots*full.unit : ample;
  const size_t words=requested ? Plan(l,cap,g).words() : cc3::gpu_words(l,cap);
  if (!words || words>cap || (slots && Plan(l,words,g).slots!=slots))
    throw std::runtime_error("Unexpected CC3 test workspace plan");
  gpu::Buffer<> integrals,amps,result,work(cc3::panel_words(l)+std::max(words,cc3::dress_words(l)));
  integrals.upload(sample.g);
  amps.upload(sample.t);
  result.upload(sample.r);
  check(cudaMemset(work.p,0xff,work.count*sizeof(double)));
  const cc3::Panels p(l,work.p);
  cc3::dress(device,l,integrals.p,amps.p,p);
  cc3::Route route{g,requested<0};
  auto run=[&](size_t size) {
    cc3::gpu_residual(device.h,l,integrals.p,amps.p+l.x,p.pairs,p.vvvo,p.ovoo,p.ovvv,
                      p.ooov,result.p,result.p+l.x,p.scratch,size,!requested,route);
  };
  if (slots==6*g*g*g) {
    bool rejected=false;
    try { run(words-1); }
    catch (const std::length_error&) { rejected=true; }
    if (!rejected) throw std::runtime_error("CC3 accepted a short device buffer");
  }
  run(words);
  const int group=route.group;
  result.download(actual.data(),actual.size());
  const double scaled=cc3_test::check_norms(l,actual,ref);
  const Plan selected(l,words,group);
  double singles=0.,doubles=0.;
  for (size_t i=0;i<l.n;++i) {
    const double error=std::abs(actual[i]-ref[i]);
    if (!(error<1.e-11)) {
      std::cerr<<"CC3 mismatch o="<<o<<" v="<<v<<" group="<<group<<" slots="<<selected.slots
               <<" element="<<i<<" error="<<error<<'\n';
      throw std::runtime_error("CC3 CUDA residual check failed");
    }
    double& worst=i<l.x ? singles : doubles;
    worst=std::max(worst,error);
  }
  std::cout<<"CC3_CUDA_CHECK o="<<o<<" v="<<v<<" requested="<<requested<<" group="<<group
           <<" slots="<<selected.slots<<" singles="<<singles<<" doubles="<<doubles
           <<" scaled="<<scaled<<'\n';
  return std::max(singles,doubles);
}

// Cover both shifted and unshifted contractions, including a partial
// final batch and repeated labels. Add onto an existing SD image.
void check_response(Device device,int o,int v) {
  using namespace cc;
  const cc3_test::Sample sample(o,v,false,.05);
  const auto& l=sample.l;
  Vec u=sample.t,ref=sample.r,actual(l.n),cpu(cc3::cpu_sigma_words(l,size_t(1)<<24));
  std::reverse(u.begin(),u.begin()+l.x);
  std::reverse(u.begin()+l.x,u.end());
  const double omega=.17;
  cc3::cpu_sigma(l,sample.g.data(),sample.t.data(),u.data(),omega,ref.data(),cpu.data(),cpu.size());
  const Plan plan(l,size_t(1)<<26);
  const size_t cap=cc3::response_prefix(l)+plan.fixed+18*plan.unit;
  const size_t words=cc3::gpu_sigma_words(l,cap);
  if (!words || words>cap) throw std::runtime_error("CC3 response workspace plan");
  gpu::Buffer<> integrals,amps,direction,result,work(words),integer;
  integrals.upload(sample.g);
  amps.upload(sample.t);
  direction.upload(u);
  for (int route=0;route<3;++route) {
    if (route==2) {
      if (!cc3::tensor::available(v)) continue;
      integer.resize(cc3::tensor::words(v,18));
    }
    check(cudaMemset(work.p,0xff,words*sizeof(double)));
    result.upload(sample.r);
    cc3::gpu_sigma(device,device.h,l,integrals.p,amps.p,direction.p,omega,result.p,
                   work.p,words,route!=0,integer.p);
    result.download(actual.data(),l.n);
    const double error=cc3_test::check_norms(l,actual,ref);
    std::cout<<"CC3_CUDA_SIGMA o="<<o<<" v="<<v<<" route="<<route<<" scaled="<<error<<'\n';
  }
  gpu::Buffer<> single(cc3::shifted_words(l));
  auto shifted=[&]() {
    result.upload(sample.r);
    return cc3::gpu_sigma(device,device.h,l,integrals.p,amps.p,direction.p,omega,result.p,
                          work.p,words,true,nullptr,nullptr,single.p);
  };
  if (!shifted()) throw std::runtime_error("Rejected finite FP32 response");
  result.download(actual.data(),l.n);
  double error=0.,scale=0.;
  for (size_t i=0;i<l.n;++i) {
    error+=std::pow(actual[i]-ref[i],2);
    scale+=std::pow(ref[i]-sample.r[i],2);
  }
  if (!(scale>0 && error<1.e-10*scale)) throw std::runtime_error("Incorrect FP32 response");
  u[l.x]=1025.;
  direction.upload(u);
  if (shifted()) throw std::runtime_error("Missed FP32 range guard");
  std::cout<<"CC3_CUDA_SHIFTED o="<<o<<" v="<<v<<" relative="<<std::sqrt(error/scale)<<'\n';
}

// Build with one batch size and reuse with a different one, including
// changes of direction and frequency. A poisoned cache must not be read
// during the final native verification.
void check_ground_cache(Device device,int o,int v) {
  using namespace cc;
  const cc3_test::Sample sample(o,v,false,.05);
  const auto& l=sample.l;
  const Plan plan(l,size_t(1)<<26);
  auto size=[&](int slots) {
    return cc3::gpu_sigma_words(l,cc3::response_prefix(l)+plan.fixed+slots*plan.unit);
  };
  gpu::Buffer<> integrals,amps,direction,result,work(size(18)),integer;
  integrals.upload(sample.g);
  amps.upload(sample.t);
  const bool split=cc3::tensor::available(v);
  if (split) integer.resize(cc3::tensor::words(v,18));
  Vec cpu(cc3::cpu_sigma_words(l,size_t(1)<<24)),u=sample.t,actual(l.n);
  cc3::ResponseSearch search;
  auto& cache=search.ground;
  const auto small=cache.q_words(l),full=cache.words(l);
  if (cache.prepare(l,small-1)) throw std::runtime_error("CC3 ground cache exceeded budget");
  for (size_t budget:{small,full}) {
    if (cache.prepare(l,budget)!=budget || cache.ready)
      throw std::runtime_error("CC3 ground cache allocation or reset failed");
    if (budget==small) cc3::prime_ground(device,device.h,l,integrals.p,amps.p,work.p,size(6),true,cache);
    double worst=0.;
    for (int step=0;step<4;++step) {
      std::reverse(u.begin(),u.begin()+l.x);
      std::reverse(u.begin()+l.x,u.end());
      direction.upload(u);
      const double omega=.1*step;
      const size_t words=size(step%2 ? 18 : 6);
      Vec ref=sample.r;
      cc3::cpu_sigma(l,sample.g.data(),sample.t.data(),u.data(),omega,ref.data(),cpu.data(),cpu.size());
      check(cudaMemset(work.p,0xff,words*sizeof(double)));
      result.upload(sample.r);
      if (step==3) {
        check(cudaMemset(cache.data.p,0xff,budget*sizeof(double)));
        search.apply(device,device.h,l,integrals.p,amps.p,direction.p,omega,result.p,
                     work.p,words,true,true,0.);
      } else {
        cc3::gpu_sigma(device,device.h,l,integrals.p,amps.p,direction.p,omega,result.p,
                       work.p,words,step!=0,step==1 ? integer.p : nullptr,&cache);
      }
      if (!cache.ready) throw std::runtime_error("CC3 ground cache not populated");
      result.download(actual.data(),l.n);
      worst=std::max(worst,cc3_test::check_norms(l,actual,ref));
    }
    std::cout<<"CC3_GROUND_CACHE o="<<o<<" v="<<v<<" words="<<budget<<" split="<<split
             <<" scaled="<<worst<<'\n';
  }
}

void check_predictor(Device device) {
  using namespace cc;
  const Layout l(2,3,7,true);
  const size_t n=l.n;
  const double tol=1.e-8;
  gpu::Buffer<> cache,amps,result,tmp(2*n);
  Vec data(4*n),t(n),r(n,1.);
  data[n]=2.;
  data[2*n]=4*tol;
  data[3*n]=6.;
  cache.upload(data);
  result.upload(r);
  cc3::Search search;
  search.anchor=cache.p;
  search.active=true;
  search.history=2;
  search.previous=tol;
  auto predict=[&](double a,double b) {
    t[0]=a*tol;
    t[1]=b*tol;
    amps.upload(t);
    return search.predict(device.h,l,amps.p,result.p,tmp.p,tol);
  };
  if (predict(5,4) || predict(8,0) || !predict(5,0) || !predict(3,0) || predict(4,0))
    throw std::runtime_error("CC3 secant trust region or reuse limit");
  result.download(r.data(),n);
  if (std::abs(r[0]-13.)>1.e-12 || r[1]!=1. || !search.refine(tol/2,tol,true) || search.active)
    throw std::runtime_error("CC3 secant value or FP64 verification");
  std::cout<<"CC3_PREDICT_CHECK reused="<<search.reused<<" rechecked="<<search.rechecks<<'\n';
}

// Timing is device-dependent. Force the numerically validated search
// path on the second call, even on a device where DGEMM won the trial.
void check_search(Device device) {
  using namespace cc;
  cc3_test::Sample sample(6,25,false,.05);
  const auto& l=sample.l;
  Vec ref=sample.r,actual(l.n),cpu(cc3::cpu_words(l,size_t(1)<<24));
  cc3::cpu_residual(l,sample.g.data(),sample.t.data(),ref.data(),cpu.data(),cpu.size(),false);
  const size_t words=cc3::feedback_words(l,size_t(1)<<26,true);
  gpu::Buffer<> integrals,amps,result,work(words);
  integrals.upload(sample.g);
  amps.upload(sample.t);
  result.upload(sample.r);
  const cc3::Panels p(l,work.p);
  cc3::dress(device,l,integrals.p,amps.p,p);
  cc3::Search search;
  auto apply=[&](bool first,size_t cap=0) {
    check(cudaMemcpy(result.p,sample.r.data(),l.n*sizeof(double),cudaMemcpyHostToDevice));
    search.apply(device.h,l,integrals.p,amps.p+l.x,p,result.p,
                 cap ? cap : words-cc3::panel_words(l),first,true);
    result.download(actual.data(),l.n);
    double error=0.,norm=0.;
    for (size_t i=0;i<l.n;++i) {
      error+=std::pow(actual[i]-ref[i],2);
      norm+=std::pow(ref[i]-sample.r[i],2);
    }
    return std::sqrt(error/norm);
  };
  if (!(apply(true)<1.e-11) || !search.extra || search.rejected || search.last)
    throw std::runtime_error("CC3 search probe altered the FP64 increment");
  search.active=true;
  const double difference=apply(false);
  const auto eps=sample.g.data()+l.eps;
  const int o=l.o,v=l.v;
  double weighted=0.;
  for (size_t k=0;k<l.n;++k) {
    double d;
    if (k<l.x) d=eps[k/v]-eps[o+k%v];
    else {
      const size_t q=k-l.x;
      d=eps[q/(o*v*v)]+eps[q/(v*v)%o]-eps[o+q/v%v]-eps[o+q%v];
    }
    weighted+=std::pow((actual[k]-ref[k])/d,2);
  }
  if (!(weighted>0. && std::abs(search.noise/std::sqrt(weighted)-1.)<1.e-5))
    throw std::runtime_error("CC3 weighted probe mismatch");
  auto tight=search,resolved=search;
  const double tol=2*search.noise;
  if (tight.refine(tol,tol/4,false) || tight.active ||
      resolved.refine(2*tol,tol,false) || !resolved.active ||
      resolved.refine(2*tol,tol,false) || !resolved.active ||
      resolved.refine(2*tol,tol,false) || resolved.active)
    throw std::runtime_error("CC3 search resolution or stall guard failed");
  if (!(difference<1.e-5) || !search.last || !search.refine(1.e-9,1.e-8,true) ||
      search.active || search.rechecks!=1)
    throw std::runtime_error("CC3 search accepted FP32 convergence");
  if (!(apply(false)<1.e-11) || search.last || search.refine(1.e-9,1.e-8,true))
    throw std::runtime_error("CC3 missing final FP64 increment");
  // Six distinct orbits fit in two batches. An 18-slot pitch also
  // forces a batch spanning the distinct/repeated boundary and a tail.
  const Plan plan(l,words);
  search.active=search.paired=true;
  if (!(apply(false,search.extra+plan.fixed+18*plan.unit)<1.e-5) || !search.last)
    throw std::runtime_error("CC3 paired particle contraction failed");
  search.active=true;
  const double unsafe=2048.;
  check(cudaMemcpy(amps.p+l.x,&unsafe,sizeof(double),cudaMemcpyHostToDevice));
  apply(false);
  if (!search.rejected || search.active || search.last || search.steps!=2 || search.native_steps!=3)
    throw std::runtime_error("CC3 search did not reject out-of-range data");
  std::cout<<"CC3_SEARCH_CHECK relative="<<difference<<" rechecked=1 rejected=1\n";
}
}

int main() {
  gpu::Blas blas;
  check(cublasCreate(&blas.h));
  // Repeated labels only, strict/repeated crossings, padded groups, and
  // an unpadded group of each width. Auto selection also exercises trials.
  const int cases[][4]={{2,5,1,6},{5,2,1,6},{4,7,1,18},{11,9,1,0},
                        {6,11,2,48},{7,9,2,0},{7,13,3,162},{9,7,3,0},
                        {6,25,0,0},{8,24,0,0},{12,38,0,0},
                        {2,5,-1,6},{5,2,-1,6},{6,23,-1,18},{9,29,-1,24},
                        {17,21,-1,60},{25,9,-1,66},{8,34,-1,0}};
  double worst=0.;
  for (auto [o,v,g,slots]:cases)
    worst=std::max(worst,compare({blas.h},o,v,g,slots));
  check_search({blas.h});
  check_predictor({blas.h});
  check_ground_cache({blas.h},2,5);
  check_ground_cache({blas.h},6,25);
  check_response({blas.h},6,25);
  check_response({blas.h},7,29);
  std::cout<<"CC3_CUDA_RESULT cases="<<sizeof(cases)/sizeof(cases[0])<<" max_abs="<<worst<<'\n';
}
