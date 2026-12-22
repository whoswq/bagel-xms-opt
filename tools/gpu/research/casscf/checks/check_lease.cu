// SPDX-License-Identifier: GPL-3.0-or-later
// Link against src/multi/casscf/cuda/casscf.cu. Pass --ozaki to also exercise the
// transposed pair layout when GEMMul8 is available.
#include <src/multi/casscf/cuda/casscf.h>
#include <src/util/cuda/runtime.cuh>
#include <cmath>
#include <iostream>
#include <random>
#include <utility>

using namespace bagel::gpu;
using Array=std::vector<double>;
static int checks=0,failed=0,absolute=0;

static void require(bool test,const char* name) {
  if (!test) throw std::runtime_error(name);
}

static void compare(const char* name,const Array& got,const Array& ref) {
  double err=0.,x=0.,y=0.;
  for (size_t i=0;i<ref.size();++i) {
    const double delta=got.at(i)-ref[i];
    err+=delta*delta;
    x+=got[i]*got[i];
    y+=ref[i]*ref[i];
  }
  const double rel=1.e-12*std::sqrt(std::max(x,y));
  const double norm=std::sqrt(err);
  const bool ok=std::isfinite(norm) && std::isfinite(rel) && norm<=std::max(1.e-12,rel);
  ++checks;
  absolute+=ok && norm>rel;
  if (!ok) {
    ++failed;
    std::cerr<<name<<" error="<<norm<<" relative_limit="<<rel<<'\n';
  }
}

static void check_streamed() {
  constexpr int n=37,q=43,c=5,a=3,o=c+a,m=n*(n+1)/2,count=11;
  Array raw(q*n*n),metric(q*q),x(n*o),w(q*count),white(m*q),spill;
  std::mt19937 rng(71);
  for (auto* v:{&raw,&metric,&x,&w})
    for (auto& z:*v) z=std::uniform_real_distribution<double>(-.25,.25)(rng);
  auto resident=make_cas_df(0,.8,q,n,c,a,false,raw.data(),metric.data(),white.data());
  size_t free,total;
  check(cudaMemGetInfo(&free,&total));
  // The response workspace fits with two small panels but not L(Q,p).
  const double fraction=48000.*sizeof(double)/free;
  bool rejected=false;
  try {
    make_cas_df(0,fraction,q,n,c,a,false,raw.data(),metric.data(),nullptr,{},{},
                {&spill,white.size()*sizeof(double)-1});
  } catch (const CasDFCapacity&) { rejected=true; }
  require(rejected && spill.empty(),"streaming exceeded host budget");
  auto streamed=make_cas_df(0,fraction,q,n,c,a,false,raw.data(),metric.data(),nullptr,{},{},
                            {&spill,white.size()*sizeof(double)});
  require(streamed->streamed(),"missing streamed DF");
  compare("streamed whitening",spill,white);
  Array h(n*q*o),ref(h.size()),src(n*n*count),sref(src.size());
  resident->half(x.data(),n,o,ref.data());
  streamed->half(x.data(),n,o,h.data());
  compare("streamed half",h,ref);
  resident->sources(w.data(),count,sref.data());
  streamed->sources(w.data(),count,src.data());
  compare("streamed sources",src,sref);
}

static void exercise(int n,int q,int c,int a,bool packed,bool ozaki,bool bad_reference,bool spectral=false) {
  std::mt19937 rng(18);
  auto fill=[&](Array& x) {
    for (auto& d:x) d=std::uniform_real_distribution<double>(-.25,.25)(rng);
  };
  const int m=n*(n+1)/2,aa=a*a;
  auto pair=[](int i,int j) {
    const int hi=std::max(i,j);
    return hi*(hi+1)/2+std::min(i,j);
  };
  // Reversed order, with screened entries interleaved. The final slot
  // of every plane is the pipeline's shared zero sentinel.
  std::vector<int> map(n*n);
  Array raw(q*m),metric(q*q),white(q*m),got(q*m);
  fill(raw);
  fill(metric);
  int slots=0;
  for (int j=0;j<n;++j) for (int i=0;i<=j;++i) {
    const int k=pair(i,j);
    if (k%3==0) std::fill_n(raw.data()+q*k,q,0.);
    else ++slots;
    for (int p=0;p<q;++p) for (int r=0;r<q;++r)
      white[p+q*k]+=metric[p+q*r]*raw[r+q*k];
  }
  const int stride=slots+1;
  if (spectral) {
    raw=white;
    std::fill(metric.begin(),metric.end(),0.);
    for (int i=0;i<q;++i) metric[i*(q+1)]=1.;
  }
  Array planes(stride*q);
  for (int j=0;j<n;++j) for (int i=0;i<=j;++i) {
    const int k=pair(i,j),s=k%3 ? --slots : stride-1;
    map[i+n*j]=map[j+n*i]=s;
    for (int p=0;p<q;++p) planes[s+stride*p]=white[p+q*k];
  }
  struct Basis { Buffer<> b,w; };
  struct Packed { Buffer<> data; Buffer<int> map; };
  std::weak_ptr<Basis> retained;
  std::weak_ptr<Packed> transient;
  CasDFLease lease;
  lease.n=n; lease.q=q;
  {
    auto owner=std::make_shared<Basis>();
    owner->b.upload(raw);
    if (!spectral) owner->w.upload(metric);
    lease.whitened=spectral;
    lease.owner=owner;
    retained=owner;
    lease.raw=owner->b.p;
    lease.metric=owner->w.p;
    if (packed) {
      auto storage=std::make_shared<Packed>();
      storage->data.upload(planes);
      storage->map.upload(map);
      lease.packed_owner=storage;
      transient=storage;
      lease.packed=storage->data.p;
      lease.map=storage->map.p;
      lease.stride=stride;
    }
  }
  bool rejected=false;
  try {
    auto mismatch=lease;
    ++mismatch.q;
    make_cas_df(0,.8,q,n,c,a,ozaki,nullptr,nullptr,nullptr,std::move(mismatch));
  } catch (const std::runtime_error&) { rejected=true; }
  require(rejected,"mismatched lease accepted");
  if (spectral) {
    rejected=false;
    try {
      auto mismatch=lease;
      mismatch.metric=mismatch.raw;
      make_cas_df(0,.8,q,n,c,a,ozaki,nullptr,nullptr,nullptr,std::move(mismatch));
    } catch (const std::runtime_error&) { rejected=true; }
    require(rejected,"spectral lease with a second projector accepted");
  }
  size_t free,total;
  check(cudaMemGetInfo(&free,&total));
  const size_t held=(raw.size()+(spectral ? 0 : metric.size()))*sizeof(double)+
      (packed ? planes.size()*sizeof(double)+map.size()*sizeof(int) : 0);
  rejected=false;
  try {
    const double fraction=double(held)/(2.*(free+held));
    make_cas_df(0,fraction,q,n,c,a,ozaki,nullptr,nullptr,nullptr,lease);
  } catch (const std::runtime_error&) { rejected=true; }
  require(rejected,"lease excluded from device budget");
  auto df=make_cas_df(0,.8,q,n,c,a,ozaki,nullptr,nullptr,got.data(),std::move(lease));
  require(transient.expired() && !retained.expired(),"wrong lease lifetime");
  compare("whitening",got,white);

  Array closed(n*c),x(n*a),f(n*n),half(n*q*a),ref(half.size());
  fill(closed);
  auto transform=[&](bool defer,bool store=true) {
    require(df->begin_raw(nullptr,a,0),"lease fell back to host");
    if (store) require(df->deferred_raw()==defer,"unexpected deferral");
    require(df->build_fock(closed.data(),c,-1.,2.,f.data(),store),"closed build failed");
    fill(x);
    std::fill(half.begin(),half.end(),1.);
    std::fill(ref.begin(),ref.end(),0.);
    for (int j=0;j<n;++j) for (int l=0;l<a;++l) for (int p=0;p<q;++p)
      for (int i=0;i<n;++i) {
        auto& z=ref[p+q*(l+a*j)];
        z=std::fma(raw[p+q*pair(i,j)],x[i+n*l],z);
      }
    df->finish_raw(x.data(),half.data());
    if (!defer) compare("raw half",half,ref);
  };
  // For eager transforms raw and staged LA share the same tail. Deferral
  // keeps the raw tensor separately, including after an orbital rotation.
  auto stage=[&](const Array& input) {
    Array staged(input.size()),expected(input.size()),block(q*aa),projected(q*aa);
    for (int j=0;j<a*n;++j) for (int p=0;p<q;++p) for (int r=0;r<q;++r)
      expected[p+q*j]+=metric[p+q*r]*input[r+q*j];
    for (int j=0;j<a;++j) for (int i=0;i<n;++i) for (int p=0;p<q*a;++p)
      projected[p+q*a*j]+=expected[p+q*a*i]*x[i+n*j];
    require(df->stage_active(half.data(),nullptr,x.data(),block.data()),"staging failed");
    df->copy_active(staged.data());
    compare("staged half",staged,expected);
    compare("staged active block",block,projected);
  };
  transform(false);
  stage(ref);
  if (a<=16) {
    transform(false);
    Array pairs(q*aa),applied(q*aa),eri(aa*aa),answer(aa*aa);
    auto second=[&] {
      std::fill(pairs.begin(),pairs.end(),0.);
      std::fill(applied.begin(),applied.end(),0.);
      std::fill(eri.begin(),eri.end(),0.);
      for (int j=0;j<a;++j) for (int l=0;l<a;++l) for (int p=0;p<q;++p)
        for (int i=0;i<n;++i) {
          auto& z=pairs[p+q*(l+a*j)];
          z=std::fma(ref[p+q*(l+a*i)],x[i+n*j],z);
        }
      for (int j=0;j<aa;++j) for (int p=0;p<q;++p) for (int i=0;i<q;++i)
        applied[p+q*j]+=metric[i+q*p]*pairs[i+q*j];
      for (int j=0;j<aa;++j) for (int i=0;i<aa;++i) for (int p=0;p<q;++p)
        eri[i+aa*j]+=applied[p+q*i]*applied[p+q*j];
    };
    second();
    require(!df->active_eri(half.data(),x.data(),nullptr,true,answer.data(),nullptr),
            "skipped first ERI verification");
    if (bad_reference) pairs[0]+=1.;
    df->active_eri(half.data(),x.data(),nullptr,true,eri.data(),pairs.data());
    transform(!bad_reference);
    second();
    const bool direct=df->active_eri(half.data(),x.data(),nullptr,true,answer.data(),nullptr);
    require(direct!=bad_reference,"incorrect ERI verification result");
    if (direct) {
      compare("active ERI",answer,eri);
      Array rotation(aa),rotated(ref.size());
      fill(rotation);
      for (int j=0;j<n;++j) for (int l=0;l<a;++l) for (int p=0;p<q;++p)
        for (int i=0;i<a;++i)
          rotated[p+q*(l+a*j)]+=ref[p+q*(i+a*j)]*rotation[i+a*l];
      require(df->rotate_raw(half.data(),rotation.data()),"rotation failed");
      stage(rotated);
      require(half==Array(half.size(),1.),"early host transfer");
      df->materialize_raw(half.data());
      compare("deferred rotation",half,rotated);
      transform(true);
      df->materialize_raw(half.data());
      compare("immediate materialization",half,ref);
      transform(false,false);
      require(!df->rotate_raw(half.data(),rotation.data()),"store=false used stale closed data");
    }
  }
  df.reset();
  require(retained.expired(),"lease retained past CASSCF");
}

int main(int argc,char** argv) {
  check(cudaSetDevice(0));
  const auto live=device_traffic().live;
  require(cas_df_min_bytes(33,13,8,5)==std::numeric_limits<size_t>::max(),"invalid shape allowed");
  require(cas_df_min_bytes(31,131,6,4)>31*131*132*4,"missing triangular storage");
  exercise(37,43,5,3,false,false,false);
  exercise(37,43,5,3,false,false,false,true);
  exercise(37,43,5,3,true,false,true);
  exercise(43,19,3,17,true,false,false);
  check_streamed();
  if (argc==2 && std::string(argv[1])=="--ozaki") {
    exercise(131,31,6,4,true,true,false);
    exercise(131,31,6,4,false,true,false);
    exercise(131,31,6,4,false,true,false,true);
  }
  require(device_traffic().live==live,"unbalanced device accounting");
  std::cout<<"checks="<<checks<<" abs_fallback="<<absolute<<" failed="<<failed<<'\n';
  return failed!=0;
}
