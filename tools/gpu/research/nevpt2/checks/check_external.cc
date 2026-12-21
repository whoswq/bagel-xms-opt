// SPDX-License-Identifier: GPL-3.0-or-later
// From the repository root:
// nvcc -arch=native -std=c++14 -O3 -I. src/pt2/nevpt2/cuda/external.cu tools/gpu/research/nevpt2/checks/check_external.cc -lcublas -o /tmp/check_external
#include <src/pt2/nevpt2/cuda/external.h>
#ifdef NEVPT2_CPU_ONLY
#include <src/pt2/nevpt2/blocked.h>
#else
#include <cuda_runtime.h>
#endif
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using bagel::gpu::Nevpt2ExternalInput;
using bagel::gpu::Nevpt2ExternalResult;
#ifdef NEVPT2_CPU_ONLY
static bool run_external(const Nevpt2ExternalInput& in,Nevpt2ExternalResult& out) {
  out.energy=bagel::nevpt2_cpu::external(in);
  out.tile=in.tile;
  return true;
}
#else
using bagel::gpu::nevpt2_external;
static bool run_external(const Nevpt2ExternalInput& in,Nevpt2ExternalResult& out) {
  return nevpt2_external(in,out);
}
#endif
using Vec = std::vector<double>;

namespace {

double dot(const double* x,const double* y,int n) {
  double s=0.;
  for (int i=0;i<n;++i) s+=x[i]*y[i];
  return s;
}

// Independent orbital loops and direct DF scalar products, no panel layout.
std::array<double,5> reference(const Nevpt2ExternalInput& in) {
  const int a=in.nact,q=in.naux,o=in.nclosed,v=in.nvirt;
  auto vi=[&](int r,int i) { return in.vi+q*(r+v*i); };
  auto va=[&](int t,int r) { return in.va+q*(t+a*r); };
  auto ia=[&](int t,int i) { return in.ia+q*(t+a*i); };
  const auto oe=in.oeig,ve=in.veig;
  std::array<double,5> e{};
  Vec x(a),y(a),g(a*a);
  auto quadratic=[](const Vec& left,const double* matrix,const Vec& right) {
    double val=0.;
    const int n=int(left.size());
    for (int j=0;j<n;++j)
      val+=dot(left.data(),matrix+j*n,n)*right[j];
    return val;
  };
  auto positive=[&](const double* m) {
    return 2.*(quadratic(x,m,x)+quadratic(y,m,y))-quadratic(x,m,y)-quadratic(y,m,x);
  };
  auto negative=[&](const double* m) {
    return quadratic(x,m,x)+quadratic(y,m,y)-quadratic(y,m,x);
  };
  for (int i=0;i<o;++i) for (int j=0;j<=i;++j) {
    for (int r=0;r<v;++r) {
      for (int s=0;s<v;++s) {
        const double f=dot(vi(r,i),vi(s,j),q),h=dot(vi(s,i),vi(r,j),q);
        e[0]+=(i==j ? 1. : 2.)*f*(2.*f-h)/(oe[i]+oe[j]-ve[r]-ve[s]);
      }
      for (int t=0;t<a;++t) {
        x[t]=dot(vi(r,i),ia(t,j),q);
        y[t]=dot(ia(t,i),vi(r,j),q);
      }
      const double n=positive(in.hrdm1),d=positive(in.kmatp);
      if (std::abs(n)>in.norm_thresh)
        e[1]+=(i==j ? .5 : 1.)*n/(-d/n+oe[i]+oe[j]-ve[r]);
    }
    for (int b=0;b<a;++b) for (int t=0;t<a;++t)
      g[t+a*b]=dot(ia(t,i),ia(b,j),q);
    const double w=i==j ? .5 : 1.;
    const double n=w*quadratic(g,in.hrdm2,g),d=w*quadratic(g,in.kmatp2,g);
    if (std::abs(n)>in.norm_thresh) e[3]+=n/(-d/n+oe[i]+oe[j]);
  }
  for (int r=0;r<v;++r) for (int s=r;s<v;++s) {
    for (int i=0;i<o;++i) {
      for (int t=0;t<a;++t) {
        x[t]=dot(vi(s,i),va(t,r),q);
        y[t]=dot(vi(r,i),va(t,s),q);
      }
      const double w=r==s ? 1. : 2.;
      const double n=w*negative(in.rdm1),d=w*negative(in.kmat);
      if (std::abs(n)>in.norm_thresh) e[2]+=n/(d/n+oe[i]-ve[r]-ve[s]);
    }
    for (int b=0;b<a;++b) for (int t=0;t<a;++t)
      g[t+a*b]=dot(va(t,s),va(b,r),q);
    const double w=r==s ? .5 : 1.;
    const double n=w*quadratic(g,in.rdm2,g),d=w*quadratic(g,in.kmat2,g);
    if (std::abs(n)>in.norm_thresh) e[4]+=n/(d/n-ve[s]-ve[r]);
  }
  return e;
}

void require(bool ok,const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

#ifndef NEVPT2_CPU_ONLY
struct Device {
  double* p=nullptr;
  explicit Device(const Vec& v) {
    if (v.empty()) return;
    const auto bytes=v.size()*sizeof(double);
    require(cudaMalloc(&p,bytes)==cudaSuccess,"test device allocation failed");
    require(cudaMemcpy(p,v.data(),bytes,cudaMemcpyHostToDevice)==cudaSuccess,"test device copy failed");
  }
  Device(const Device&)=delete;
  Device& operator=(const Device&)=delete;
  ~Device() { if (p) cudaFree(p); }
};
#ifdef BAGEL_GEMMUL8
bool has_int8() {
  int device;
  cudaDeviceProp p{};
  require(cudaGetDevice(&device)==cudaSuccess && cudaGetDeviceProperties(&p,device)==cudaSuccess,
          "failed to query device");
  return p.major*10+p.minor>=75;
}
#endif

// A repeated large shape crosses the auto threshold. Use the original
// DGEMM route for the five-sector control without timing the scalar loops.
void dispatch() {
  const int q=1537,o=8,a=8,v=301;
  std::mt19937 gen(1001);
  std::uniform_real_distribution<double> rng(-.005,.005);
  Vec vi(q*o*v),va(q*a*v),ia(q*o*a),oe(o,-.8),ve(v,1.);
  for (auto buf:{&vi,&va,&ia}) for (auto& x:*buf) x=rng(gen);
  Vec r(a*a),r2(a*a*a*a),k(a*a),k2(a*a*a*a);
  for (int i=0;i<a;++i) r[i*(a+1)]=1.;
  for (int i=0;i<a*a;++i) r2[i*(a*a+1)]=1.;
  Nevpt2ExternalInput in;
  in.naux=q; in.nclosed=o; in.nact=a; in.nvirt=v; in.tile=100;
  in.vi=vi.data(); in.va=va.data(); in.ia=ia.data(); in.oeig=oe.data(); in.veig=ve.data();
  in.rdm1=in.hrdm1=r.data(); in.kmat=in.kmatp=k.data();
  in.rdm2=in.hrdm2=r2.data(); in.kmat2=in.kmatp2=k2.data();
  Nevpt2ExternalResult ref,out;
  if (!run_external(in,ref)) throw std::runtime_error(ref.reason);
  in.ozaki=1;
  if (!run_external(in,out)) throw std::runtime_error(out.reason);
#ifdef BAGEL_GEMMUL8
  if (has_int8()) require(out.ozaki_probes && !out.ozaki_rejected,"automatic Ozaki path not validated");
#endif
  double worst=0.;
  for (size_t s=0;s<ref.energy.size();++s) {
    const double err=std::abs(ref.energy[s]-out.energy[s]);
    require(err<=1.e-12*std::max(1.,std::abs(ref.energy[s])),"automatic energy mismatch");
    worst=std::max(worst,err);
  }
  std::cout<<"auto max_abs="<<worst<<" probes="<<out.ozaki_probes<<" fp64="<<out.fp64_calls
           <<" ozaki="<<out.ozaki_calls<<" reuse="<<out.ozaki_reuse<<" ratio="<<out.ozaki_ratio
           <<" ozaki_error="<<out.ozaki_error<<" native_s="<<ref.seconds<<" auto_s="<<out.seconds<<'\n';
}
#endif

void boundaries() {
  const double one=1.,minus=-1.,zero=0.;
  Nevpt2ExternalInput in;
  in.naux=in.nclosed=in.nact=in.nvirt=1;
  in.vi=in.va=in.ia=in.veig=&one;
  in.oeig=&minus;
  in.rdm1=in.hrdm1=in.rdm2=in.hrdm2=&one;
  in.kmat=in.kmat2=in.kmatp=in.kmatp2=&zero;
  Nevpt2ExternalResult out;
  // For diagonal pairs the unweighted (+1) norm is tested before the
  // factor 1/2, while the two-electron classes test the weighted norm.
  for (double threshold:{.5,1.,2.}) {
    in.norm_thresh=threshold;
    if (!run_external(in,out)) throw std::runtime_error(out.reason);
    const auto ref=reference(in);
    for (size_t s=0;s<ref.size();++s)
      require(std::abs(ref[s]-out.energy[s])<1.e-14,"incorrect diagonal threshold");
  }
#ifndef NEVPT2_CPU_ONLY
  in.oeig=in.veig;
  require(!nevpt2_external(in,out) && out.energy==std::array<double,5>{},"zero (+0) denominator");
#endif
}

void test(int q,int o,int a,int v,int tile,double threshold,bool stream,int mode=0,bool device=false) {
  std::mt19937 rng(438);
  std::uniform_real_distribution<double> random(-.1,.1);
  auto values=[&](int n) {
    Vec x(n);
    for (double& t:x) t=random(rng);
    return x;
  };
  auto matrix=[&](int n,double scale) {
    Vec x=values(n*n);
    for (int k=0;k<n*n;++k) x[k]*=.2/n;
    for (int i=0;i<n;++i) x[i+n*i]+=scale*(1.+.5*i/n);
    return x;
  };
  auto vi=values(q*o*v),va=values(q*a*v),ia=values(q*a*o),oe=values(o),ve=values(v);
  for (double& x:oe) x-=.65;
  for (double& x:ve) x+=.8;
  auto r1=matrix(a,.9), k1=matrix(a,-.3), r2=matrix(a*a,.5), k2=matrix(a*a,-.2);
  auto h1=matrix(a,1.1),kp=matrix(a,.6),h2=matrix(a*a,.8),kp2=matrix(a*a,.4);
  Nevpt2ExternalInput in;
  in.naux=q; in.nclosed=o; in.nact=a; in.nvirt=v; in.tile=tile; in.norm_thresh=threshold;
  in.vi=vi.data(); in.va=va.data(); in.ia=ia.data(); in.oeig=oe.data(); in.veig=ve.data();
  in.rdm1=r1.data(); in.kmat=k1.data(); in.rdm2=r2.data(); in.kmat2=k2.data();
  in.hrdm1=h1.data(); in.kmatp=kp.data(); in.hrdm2=h2.data(); in.kmatp2=kp2.data();
  in.ozaki=mode;
  const auto ref=reference(in);
  Nevpt2ExternalResult out;
#ifndef NEVPT2_CPU_ONLY
  const Vec empty;
  Device dvi(device ? vi : empty),dva(device ? va : empty),dia(device ? ia : empty);
  if (device) {
    in.device_vi=dvi.p; in.device_va=dva.p; in.device_ia=dia.p;
    in.vi=in.va=in.ia=nullptr;
  }
#endif
  if (!run_external(in,out)) throw std::runtime_error(out.reason);
#ifdef NEVPT2_CPU_ONLY
  (void)stream;
  (void)device;
#else
  if (mode) {
    require((out.fused_pairs>0)==(a*a<=256),"unexpected pair fusion path");
    require(!out.ozaki_rejected && out.ozaki_error<=1.e-12,"Ozaki probe failed");
#ifdef BAGEL_GEMMUL8
    if (mode==2 && has_int8()) {
      require(out.ozaki_calls && out.ozaki_probes,"missing forced Ozaki execution");
      if (tile && v>=2*tile && out.fused_pairs)
        require(out.ozaki_reuse,"missing reuse of encoded left panel");
    }
#else
    require(!out.ozaki_calls && out.fp64_calls,"missing native fallback without GEMMul8");
#endif
    // Device budget with no capacity for even the validation buffer.
    if (mode==2 && a==3 && v==31) {
      Nevpt2ExternalResult native;
      auto tiny=in;
      tiny.ozaki=1;
      if (!run_external(tiny,native)) throw std::runtime_error(native.reason);
      tiny.ozaki=2;
      tiny.max_bytes=native.bytes;
      if (!run_external(tiny,native)) throw std::runtime_error(native.reason);
      require(!native.ozaki_calls && native.fp64_calls && native.bytes<=tiny.max_bytes,
              "INT8 scratch exceeded the memory budget");
      for (size_t s=0;s<ref.size();++s)
        require(std::abs(native.energy[s]-ref[s])<=1.e-12*std::max(1.,std::abs(ref[s])),
                "native fallback energy mismatch");
    }
  }
  if (stream) {
    require(out.resident && v>2*tile,"invalid streaming test dimensions");
    in.max_bytes=out.bytes-size_t(v-2*tile)*(o+a)*q*sizeof(double);
    if (!run_external(in,out)) throw std::runtime_error(out.reason);
    require(!out.resident && out.bytes<=in.max_bytes,"streaming budget ignored");
  }
#endif
  double worst=0.;
  for (size_t i=0;i<ref.size();++i) {
    const double err=std::abs(out.energy[i]-ref[i]);
    require(err<=1.e-12*std::max(1.,std::abs(ref[i])),"energy mismatch, index "+std::to_string(i));
    worst=std::max(worst,err);
  }
  std::cout<<"q="<<q<<" o="<<o<<" a="<<a<<" v="<<v<<" tile="<<out.tile
           <<" resident="<<out.resident<<" max_abs="<<worst<<" device="<<device
           <<" fused="<<out.fused_pairs<<" fp64="<<out.fp64_calls<<" ozaki="<<out.ozaki_calls
           <<" probes="<<out.ozaki_probes<<" reuse="<<out.ozaki_reuse
           <<" ozaki_error="<<out.ozaki_error<<" abs_fallback="<<out.ozaki_abs_fallback<<'\n';
#ifndef NEVPT2_CPU_ONLY
  if (stream) {
    in.max_bytes=1;
    require(!nevpt2_external(in,out) && !out.reason.empty() && out.energy==std::array<double,5>{},
            "allocation refusal did not request CPU fallback");
    in.max_bytes=0;
    r1[0]=std::numeric_limits<double>::quiet_NaN();
    require(!nevpt2_external(in,out) && out.energy==std::array<double,5>{},
            "nonfinite input did not invalidate the group");
  }
#endif
}
} // namespace

int main() {
  try {
    boundaries();
    test(17,0,4,9,5,1.e-13,false);
    test(1,1,1,1,0,0.,false);
    test(13,3,2,7,2,1.e-13,true);
    test(11,5,3,9,4,.001,false);
    test(27,4,5,3,1,1.e-13,false);
    test(31,7,10,33,0,1.e-13,false);
    test(19,5,4,7,3,1.e5,false);
    test(17,0,4,9,5,1.e-13,false,1,true);
    test(11,5,3,9,4,.001,false,1);
    test(257,7,3,31,12,1.e-13,false,2,true);
    test(31,7,10,33,0,1.e-13,false,2);
    test(17,1,17,2,0,1.e-13,false,2,true);
#ifndef NEVPT2_CPU_ONLY
    dispatch();
#endif
    return 0;
  } catch (const std::exception& error) {
    std::cerr<<error.what()<<'\n';
    return 1;
  }
}
