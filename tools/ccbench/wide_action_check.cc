// SPDX-License-Identifier: GPL-3.0-or-later
// Exercise a full tiled Jacobian at a specified shape without an SCF solve.
// Synthetic operator test, not a molecular energy or a convergence test.
#include <src/cc/wide_eom.h>
#include <charconv>
#include <iostream>
#include <vector>

namespace {
using namespace bagel::cc;
using Clock=std::chrono::steady_clock;
using Buffer=std::unique_ptr<double[]>;

// Fault in even the unused history columns. A successful lazy allocation
// alone says very little about the actual size of a restart.
Buffer allocate(size_t words) {
  Buffer mem(new double[words]);
  #pragma omp parallel for schedule(static)
  for (size_t i=0;i<words;++i) mem[i]=0.;
  return mem;
}

size_t number(const char* arg) {
  const std::string s(arg);
  size_t n=0;
  const auto parsed=std::from_chars(s.data(),s.data()+s.size(),n);
  if (parsed.ec!=std::errc() || parsed.ptr!=s.data()+s.size() || !n || n>size_t(-1)>>20)
    throw std::invalid_argument("Expected a positive dimension or capacity");
  return n;
}

void check(size_t o,size_t v,size_t q,size_t ao,size_t host,size_t device) {
  const Options opt{60,7,1.e-10,1.e-8,host,device,.9,0,true,0,14,{1,80,32,1.e-8}};
  const auto l=wide::ground_plan(o,v,q,ao,opt);
  const wide::ExcitedPlan p(l,opt);
  l.print();
  p.print();
  auto engine=wide::make_cuda(0,opt.fraction,device,l.side);
  if (!engine) throw std::runtime_error("No CUDA staging lane");
  const size_t x=l.x;
  auto df=allocate(l.factors),eri=allocate(l.integrals),amp=allocate(l.amps),small=allocate(l.small);
  auto oo=df.get(),ov=oo+o*o*q,vv=ov+x*q;
  auto oooo=eri.get(),ovoo=oooo+o*o*o*o,ovov=ovoo+x*o*o,oovv=ovov+x*x;
  auto eps=small.get(),fov=eps+l.n,foo=fov+x,fvv=foo+o*o;
  const wide::Data d{o,v,q,l.tile,eps,oooo,ovoo,ovov,oovv,fov,foo,fvv,oo,ov,vv,l.compact};
  auto arena=allocate(2*p.space*p.dim+p.arena),stripe=allocate(wide::residual_extra(d));
  const wide::ExcitedBuffers buf(arena.get(),l,p);
  double *r=buf.V,*image=buf.AV+(p.space-1)*p.dim;
  std::vector<double> diag(x),f(v),u(x);
  // Zero T and zero four-index input blocks isolate the bare particle
  // ladder and the spin trace of Z. Choose (ac|Q)=delta_ac*f[a]/sqrt(q)
  // and (kd|Q)=u[kd]/sqrt(q), so both terms have a direct reference.
  const double norm=1./std::sqrt(double(q));
  for (size_t a=0;a<v;++a) {
    f[a]=.125+(a%17)*.03125;
    std::fill_n(vv+(a*v+a)*q,q,f[a]*norm);
  }
  #pragma omp parallel for schedule(static)
  for (size_t i=0;i<x;++i) {
    u[i]=(int(i%23)-11)*.001;
    std::fill_n(ov+i*q,q,u[i]*norm);
    for (size_t j=0;j<=i;++j) r[x+pairs(i)+j]=(int((73*i+11*j)%131)-65)*.001;
  }
  const auto start=Clock::now();
  engine->begin_eom(d,14);
  wide::wide_prepare(*engine,d,amp.get(),buf.work,diag.data(),stripe.get());
  const auto prepared=Clock::now();
  std::cout<<"WIDE_ACTION_PREPARED seconds="<<std::chrono::duration<double>(prepared-start).count()<<std::endl;
  engine->search_precision(14);
  wide::wide_sigma(*engine,d,amp.get(),r,buf.s,buf.work,stripe.get(),false,true);
  eom::HostVectors vectors;
  buf.compress(vectors,p,{int(o),int(v),int(x),eps},r,image);
  const int moduli=engine->search_precision(0);
  engine->end_ccsd();
  const auto end=Clock::now();
  auto doubles=[&](size_t a,size_t b) {
    return r[x+pairs(std::max(a,b))+std::min(a,b)]*(a==b ? 1. : 0.7071067811865475244);
  };
  double worst=0.;
  #pragma omp parallel for schedule(dynamic) reduction(max:worst)
  for (size_t ia=0;ia<x;++ia) {
    const size_t i=ia/v,a=ia%v;
    auto compare=[&](double actual,double ref) {
      const double e=std::abs(actual-ref);
      worst=std::max(worst,std::isfinite(e) ? e : std::numeric_limits<double>::infinity());
    };
    double trace=0.;
    for (size_t k=0;k<o;++k)
      for (size_t c=0;c<v;++c)
        trace+=u[k*v+c]*(2*doubles(k*v+c,ia)-doubles(i*v+c,k*v+a));
    compare(image[ia],trace*f[a]);
    for (size_t jb=0;jb<=ia;++jb) {
      const size_t pos=x+pairs(ia)+jb;
      compare(image[pos],r[pos]*f[a]*f[jb%v]);
    }
  }
  std::cout<<"WIDE_ACTION_CHECK synthetic=1 o="<<o<<" v="<<v<<" q="<<q<<" moduli="<<moduli
           <<" gpu_tiles="<<engine->stats.launches<<" mixed_panels="<<engine->stats.mixed_panels
           <<" seconds="<<std::chrono::duration<double>(end-prepared).count()
           <<" max_abs="<<worst<<std::endl;
  if (!engine->stats.launches || !engine->stats.mixed_panels || !(worst<1.e-10))
    throw std::runtime_error("Wide device action check failed");
}
}

int main(int argc,char** argv) {
  try {
    if (argc==1) check(16,257,29,273,4ul<<30,2ul<<30);
    else if (argc==6) check(number(argv[1]),number(argv[2]),number(argv[3]),number(argv[4]),number(argv[5])<<20,0);
    else throw std::invalid_argument("Usage: wide_action_check [o v q ao host_mib]");
  } catch (const std::exception& e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
  }
}
