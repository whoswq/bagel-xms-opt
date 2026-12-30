// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/adc/driver.h>
#include <src/adc/host.h>
#include <src/df/df.h>
#ifdef BAGEL_CUDA
#include <src/df/cuda/resident_df.h>
#endif
#include <src/util/constants.h>
#include <src/util/cuda/options.h>
#include <src/util/parallel/thread_budget.h>
#include <chrono>
#include <cstdio>
#include <iomanip>
#include <sstream>

namespace bagel { namespace adc {
using namespace std;
namespace {
using Clock=chrono::steady_clock;
using gpu::dispatch::read;

void cpu(const Input& s,Result& result) {
  const auto start=Clock::now();
  const size_t q=s.q,o=s.o,v=s.v,na=s.nao,n=o+v;
  Plan l;
  if (!l.fit(s,s.host/8,0) || l.factors+(na+n)*q>s.host/8)
    throw gpu::CapacityError("Insufficient host memory for DF-ADC(2)");
  cout<<"ADC_PLAN backend=cpu tile="<<l.tile<<" bytes="<<(l.factors+l.work)*8<<endl;
  unique_ptr<double[]> df(new double[l.factors]);
  double* oo=df.get(),*ov=oo+o*o*q,*vv=ov+o*v*q;
  {
    const size_t tile=min({n,(s.host/8-l.factors-n*q)/(na*q),size_t(64)});
    Vector half(tile*na*q), work(n*q);
    for (size_t first=0;first<n;first+=tile) {
      const size_t count=min(tile,n-first);
      dgemm_("N","N",na*q,count,na,1.,s.ao,na*q,s.coeff+first*na,na,0.,half.data(),na*q);
      for (size_t i=first;i<first+count;++i) {
        double* h=half.data()+(i-first)*na*q;
        const size_t skip=i<o ? 0:o;
        dgemm_("N","N",q,n-skip,na,1.,h,q,s.coeff+skip*na,na,0.,work.data(),q);
        dgemm_("N","N",q,n-skip,q,1.,s.metric,q,work.data(),q,0.,h,q);
        if (i<o) {
          copy_n(h,o*q,oo+i*o*q);
          copy_n(h+o*q,v*q,ov+i*v*q);
        } else copy_n(h,v*q,vv+(i-o)*v*q);
      }
    }
  }
  result.transform=chrono::duration<double>(Clock::now()-start).count();
  if (!s.dump.empty()) write_factors(s,oo,ov,vv);
  Host h;
  unique_ptr<double[]> work(new double[l.work]);
  Action<Host> op(h,s,l,df.get(),work.get());
  result.corr=op.prepare();
  davidson(s,op,result);
}
} // namespace

// Independent spin-orbital validation uses the exact same orbitals and RI
// integrals. Only an explicit diagnostic request creates an output file.
void write_factors(const Input& s,const double* oo,const double* ov,const double* vv) {
  const size_t q=s.q,o=s.o,v=s.v;
  auto close=[](FILE* stream) { fclose(stream); };
  unique_ptr<FILE,decltype(close)> f(fopen(s.dump.c_str(),"wbx"),close);
  if (!f) throw runtime_error("Cannot create ADC(2) diagnostic dump (new path required)");
  auto write=[&](const double* p,size_t n) {
    if (fwrite(p,sizeof(double),n,f.get())!=n) throw runtime_error("ADC(2) dump write failed");
  };
  write(s.eps.data(),s.eps.size());
  for (size_t i=0;i<o;++i) {
    write(oo+i*o*q,o*q); write(ov+i*v*q,v*q);
  }
  for (size_t a=0;a<v;++a) {
    for (size_t i=0;i<o;++i) write(ov+(i*v+a)*q,q);
    write(vv+a*v*q,v*q);
  }
  if (fclose(f.release())) throw runtime_error("ADC(2) dump close failed");
}

void energy(const PTree& input,const Reference& ref,const Matrix& fock) {
  const auto geom=ref.geom();
  const auto df=geom->df();
  if (mpi__->size()!=1 || !df || !df->data2() || ref.nact() || ref.coeffB() ||
      !ref.coeff() || !isfinite(ref.energy(0)))
    throw runtime_error("ADC(2) requires a single-rank real closed-shell DF-RHF reference");
  const int core=read(input,"ncore",read(input,"frozen",false) ? geom->num_count_ncore_only()/2 : 0);
  if (core<0 || core>=ref.nocc() || ref.nvirt()<=0 || read(input,"nspin",0)!=0)
    throw invalid_argument("ADC(2) requires singlet excitations, valid frozen core and virtual space");
  Input s{};
  const size_t o=s.o=ref.nocc()-core,v=s.v=ref.nvirt(),nao=s.nao=geom->nbasis(),q=s.q=df->naux();
  const size_t n=o+v,x=o*v,lp=numeric_limits<int>::max();
  if (nao>46340 || !q || n>nao || q>lp/nao || x>46340 || x>lp/q)
    throw gpu::CapacityError("ADC(2) dimensions exceed LP64 panel bounds");
  if (df->block().size()==1 && df->block(0)->size()==nao*nao*q) s.ao=df->block(0)->data();
  s.metric=df->data2()->data();
  s.coeff=ref.coeff()->data()+core*nao;
  s.roots=read(input,"nroots",1);
  s.tol=read(input,"thresh",1.e-8);
  s.limit=read(input,"maxiter",80);
  s.space=read(input,"space",32);
  s.fraction=read(input,"memory_fraction",.95);
  s.device=read(input,"device",0);
  s.dump=read(input,"dump_df",string());
  const int host=read(input,"memory_mb",48000),dev=read(input,"device_mib",0);
  const bool gpu_requested=read(input,"gpu",false);
  const auto mode=gpu::dispatch::precision(input,"fp64");
  s.fast=gpu_requested && mode=="fast" && s.tol>=1.e-10;
  if (s.roots<1 || size_t(s.roots)>x || s.limit<1 || s.space>256 || s.space<2*(s.roots+1)
      || !(s.tol>0 && isfinite(s.tol)) || !(s.fraction>0 && s.fraction<=1) ||
      s.device<0 || host<=0 || dev<0 || (!gpu_requested && mode!="fp64"))
    throw invalid_argument("Invalid ADC(2) setting: CPU FP64, 1 <= nroots <= ov, 2*(nroots+1) <= space <= 256, positive limits required");
  const size_t reserved=8*(x*(6*s.space+12)+8*256*256+2*nao*nao);
  const size_t available=min(size_t(host)<<20,thread_budget::available_extra_worker_bytes(0,size_t(4)<<30));
  if (available<reserved) throw gpu::CapacityError("Insufficient RAM for ADC(2) subspace");
  s.host=available-reserved;
  s.device_cap=size_t(dev)<<20;
  s.eps.resize(n);
  s.gap.resize(x);
  Matrix f=*ref.coeff() % fock * *ref.coeff();
  double off=0;
  for (size_t i=0;i<n;++i) for (size_t j=0;j<n;++j) {
    const double e=f(i+core,j+core);
    if (!isfinite(e)) throw runtime_error("Nonfinite Fock matrix");
    if (i==j) s.eps[i]=e;
    else off=max(off,abs(e));
  }
  for (size_t p=0;p<x;++p) s.gap[p]=s.eps[o+p%v]-s.eps[p/v];
  const double gap=*min_element(s.gap.begin(),s.gap.end());
  if (off>1.e-7 || !(gap>1.e-10)) throw runtime_error("ADC(2) needs a canonical RHF reference with a positive gap");
  cout<<scientific<<setprecision(8)<<"ADC_DIM o="<<o<<" v="<<v<<" q="<<q<<" frozen="<<core<<" gap="<<gap
      <<" max_offdiag="<<off<<" host_budget="<<s.host<<endl;
  const auto begin=Clock::now();
  Result r;
  bool device=false;
  unique_ptr<double[]> restored;
  if (gpu_requested) {
#ifdef BAGEL_CUDA
    gpu::CasDFLease lease;
    const auto resident=dynamic_pointer_cast<const gpu::ResidentDF>(df);
    if (resident && resident->available()) {
      lease=resident->take();
      lease.packed_owner.reset();
      s.lease=&lease;
    }
    if (!s.ao && !s.lease) throw runtime_error("Missing ADC(2) three-center tensor");
    device=solve_gpu(s,r);
    if (!device && !s.ao) {
      const size_t words=nao*nao*q;
      if (words>s.host/8) throw gpu::CapacityError("Insufficient RAM to restore ADC(2) AO factors");
      s.host-=8*words;
      restored.reset(new double[words]);
      restore_ao(s,restored.get());
      s.ao=restored.get();
    }
    s.lease=nullptr;
    if (!device) cout<<"ADC_FALLBACK stage=adc reason=device_capacity backend=cpu"<<endl;
#else
    throw runtime_error("ADC(2) GPU requested in a CPU build");
#endif
  }
  if (!device) {
    if (!s.ao) throw runtime_error("ADC(2) requires a local three-center tensor");
    s.fast=false;
    cpu(s,r);
  }
  const double elapsed=chrono::duration<double>(Clock::now()-begin).count();
  const double mp2=ref.energy(0)+r.corr;
  ostringstream report;
  report<<setprecision(17);
  int index=0;
  for (const auto& root:r.roots) {
    if (!isfinite(mp2+root.omega)) throw runtime_error("Nonfinite ADC energy");
    report<<"ADC_ROOT root="<<++index<<" omega="<<root.omega<<" eV="<<root.omega*au2eV__
          <<" total="<<mp2+root.omega<<" residual="<<root.residual<<" singles="<<root.singles<<'\n';
  }
  report<<"ADC_RESULT backend="<<(device?"gpu":"cpu")<<" precision="<<(r.mixed?"fast":"fp64")<<" verification=fp64 converged=1 nroots="<<index
        <<" mp2="<<mp2<<" correlation="<<r.corr<<" matvecs="<<r.matvecs<<" iterations="<<r.iterations
        <<" adc_s="<<elapsed-r.transform<<" transform_s="<<r.transform;
  cout<<report.str()<<endl;
}
} }
