// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/cc/driver.h>
#include <src/cc/wide_plan.h>
#include <src/cc/wide_iterate.h>
#include <src/df/df.h>
#include <src/util/string_util.h>
#include <chrono>

namespace bagel { namespace cc { namespace wide {
using namespace std;
namespace {
using Clock=chrono::steady_clock;

// Transform one first-index panel at a time. The unsliced AO pair can
// exceed INT_MAX elements. Its (AO,Q) stride is checked by Plan.
void factors(const Reference& ref,const Matrix& fock,const Plan& l,size_t core,
             double* eps,double* oo,double* ov,double* vv) {
  const size_t o=l.o,v=l.v,n=l.n,q=l.q,nao=l.nao,rows=nao*q;
  const auto df=ref.geom()->df();
  if (df->block().size()!=1 || df->block(0)->size()!=rows*nao)
    throw runtime_error("Wide CCSD requires a single AO density-fitting block");
  const auto c=ref.coeff()->data()+core*nao;
  {
    Matrix f=*ref.coeff() % fock * *ref.coeff();
    for (size_t i=0;i<n;++i) {
      eps[i]=f(i+core,i+core);
      for (size_t j=0;j<n;++j) {
        const double x=f(i+core,j+core);
        if (!isfinite(x) || (i!=j && abs(x)>1.e-7)) throw runtime_error("Wide CCSD requires canonical RHF");
      }
    }
    const double gap=*min_element(eps+o,eps+n)-*max_element(eps,eps+o);
    if (!(gap>1.e-10)) throw runtime_error("Wide CCSD singular denominator or inverted RHF gap");
    cout<<"CC_REFERENCE gap="<<gap<<endl;
  }
  unique_ptr<double[]> half(new double[rows*l.tile]), work(new double[n*q]);
  for (size_t start=0;start<n;start+=l.tile) {
    const size_t take=min(l.tile,n-start);
    dgemm_("N","N",rows,take,nao,1.,df->block(0)->data(),rows,c+start*nao,nao,0.,half.get(),rows);
    for (size_t i=start;i<start+take;++i) {
      auto h=half.get()+(i-start)*rows;
      const size_t skip=i<o ? 0 : o;
      dgemm_("N","N",q,n-skip,nao,1.,h,q,c+skip*nao,nao,0.,work.get(),q);
      dgemm_("N","N",q,n-skip,q,1.,df->data2()->data(),q,work.get(),q,0.,h,q);
      if (i<o) {
        copy_n(h,o*q,oo+i*o*q);
        copy_n(h+o*q,v*q,ov+i*v*q);
      } else copy_n(h,v*q,vv+(i-o)*v*q);
    }
  }
}

bool route(Engine& engine,const char* stage) {
  const auto s=engine.stats;
  cout<<"CC_WIDE_ROUTE stage="<<stage<<" gpu_tiles="<<s.launches<<" cpu_products="<<s.cpu
      <<" gpu_flops="<<s.flops<<" h2d_bytes="<<s.h2d<<" d2h_bytes="<<s.d2h
      <<" reuse="<<s.reuse<<endl;
  engine.stats={};
  return s.launches>0;
}
} // namespace

double solve(const PTree& input,const Reference& ref,const Matrix& fock,int core,const Options& opt,bool triples) {
  const auto begin=Clock::now();
  const auto dir=input.get<string>("scratch_dir","");
  const Plan l(ref.nocc()-core,ref.nvirt(),ref.geom()->df()->naux(),ref.geom()->nbasis(),
               opt.host_bytes,opt.history,opt.gpu,triples);
  l.print();
  if (l.file_words) {
    if (dir.empty()) throw gpu::CapacityError("Wide CCSD requires scratch_dir for the reported file-backed storage");
    struct statvfs volume;
    if (statvfs(dir.c_str(),&volume)!=0) throw system_error(errno,generic_category(),"Check CC scratch_dir");
    const size_t bs=volume.f_frsize ? volume.f_frsize : volume.f_bsize;
    if (!bs || (8*l.file_words-1)/bs+1>volume.f_bavail)
      throw gpu::CapacityError("Insufficient file space for wide CCSD");
  }
  const size_t o=l.o,v=l.v,x=l.x,q=l.q;
  cout<<"CC_DIM o="<<o<<" v="<<v<<" q="<<q<<" frozen="<<core<<" host_budget="<<opt.host_bytes<<endl;
  unique_ptr<Engine> engine;
#ifdef BAGEL_CUDA
  if (opt.gpu && l.side) engine=make_cuda(opt.device,opt.fraction,opt.device_bytes,l.side);
#endif
  if (!engine) {
    if (opt.gpu) cout<<"CC_FALLBACK stage=wide reason=device_capacity"<<endl;
    engine=make_unique<Engine>();
  }
  vector<double> small(l.small);
  auto eps=small.data(), fov=eps+l.n, foo=fov+x, fvv=foo+o*o;
  Storage df(l.factors,l.df_disk,dir),eri(l.integrals,l.eri_disk,dir),amp(l.amps,l.t_disk,dir);
  auto oo=df.data(),ov=oo+o*o*q,vv=ov+x*q;
  auto oooo=eri.data(),ovoo=oooo+o*o*o*o,ovov=ovoo+x*o*o,oovv=ovov+x*x;
  factors(ref,fock,l,core,eps,oo,ov,vv);
  engine->gemm('N','T',o*o,o*o,q,1.,oo,oo,0.,oooo);
  engine->gemm('N','T',x,o*o,q,1.,ov,oo,0.,ovoo);
  engine->gemm('N','T',x,x,q,1.,ov,ov,0.,ovov);
  engine->gemm('N','T',o*o,v*v,q,1.,oo,vv,0.,oovv);
  route(*engine,"transform");
  const Data d{o,v,q,l.tile,eps,oooo,ovoo,ovov,oovv,fov,foo,fvv,oo,ov,vv};
  const auto prepared=Clock::now();
  Solution sol;
  {
    Storage r(l.amps,l.r_disk,dir);
    unique_ptr<Storage> scratch;
    iterate_wide(*engine,d,opt,amp.data(),r.data(),l.history_words,dir,sol,
      [&](Engine& e,const Data& data,const double* t,double* residual) {
        if (e.device_residual()) return e.evaluate(data,t,residual);
        if (!scratch) scratch=make_unique<Storage>(l.scratch,l.work_disk,dir);
        residual_wide(e,data,t,residual,scratch->data());
      });
  }
  const bool on_gpu=route(*engine,"ccsd");
  const auto converged=Clock::now();
  const double et=triples ? triples_wide(*engine,d,amp.data()) : 0.;
  const bool t_gpu=triples && route(*engine,"triples");
  const auto done=Clock::now();
  const double total=ref.energy(0)+sol.corr+et;
  if (!isfinite(total)) throw runtime_error("Nonfinite wide CCSD energy");
  ostringstream report;
  report<<setprecision(17)<<"CC_RESULT method="<<to_lower(input.get<string>("title"))
        <<" backend="<<(on_gpu ? "hybrid":"cpu")<<" triples="<<(triples ? (t_gpu?"hybrid":"cpu"):"skipped")
        <<" converged=1 iterations="<<sol.iterations<<" hf="<<ref.energy(0)<<" corr="<<sol.corr
        <<" et="<<et<<" total="<<total<<" transform_s="<<chrono::duration<double>(prepared-begin).count()
        <<" ccsd_s="<<chrono::duration<double>(converged-prepared).count()
        <<" triples_s="<<chrono::duration<double>(done-converged).count()
        <<" o="<<o<<" v="<<v<<" precision="
        <<(on_gpu && opt.iteration_moduli ? (opt.iteration_moduli==14 ? "fast":"accurate") : "fp64")
        <<" storage=tiled";
  cout<<report.str()<<endl;
  return total;
}
} } }
