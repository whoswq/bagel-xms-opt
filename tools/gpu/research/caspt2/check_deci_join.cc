// SPDX-License-Identifier: GPL-3.0-or-later
// Link with the same CUDA + SMITH build and host libraries as check_density.cc.
#include <bagel_config.h>
#include <src/global.h>
#include <src/smith/queue.h>
#include <src/smith/caspt2/deci_join.h>
#include <src/smith/caspt2/fast_density_deci.h>

using namespace bagel;
using namespace bagel::SMITH;

namespace {
using Result = std::array<std::vector<double>,5>;

void check_teams() {
  smith_opt::SmithOptConfig cfg;
  cfg.state_parallel="auto";
  const size_t mb=1ull<<20;
  auto teams=[&](size_t t,size_t work,size_t ci) {
    return v2_rt::ci_density_teams(cfg,t*mb,work*mb,ci*mb);
  };
  if (teams(512,768,128)!=1 || teams(512,768,64)!=2 || teams(512,769,128) ||
      teams(512,512,129) || teams(255,128,128) || teams(512,512,0))
    throw std::runtime_error("CI result or worker cap");
  for (auto flag:{&cfg.gpu_verify,&cfg.fast_density_deci_check,&cfg.state_memory_mb_set,
                  &cfg.density_state_memory_mb_set,&cfg.deci_state_memory_mb_set,
                  &cfg.memory_residency_mb_set,&cfg.state_check}) {
    *flag=true;
    if (teams(512,512,64)) throw std::runtime_error("explicit planner override");
    *flag=false;
  }
  cfg.gpu_device_mib=4096;
  if (teams(512,512,64)) throw std::runtime_error("explicit device limit");
  cfg.gpu_device_mib=0;
  cfg.state_teams=1;
  if (teams(512,512,64)) throw std::runtime_error("explicit state teams");
  std::cout<<"CI worker budget checks passed"<<std::endl;
}

// Build identical tensors for all active partitions. Values use global
// coordinates, with no symmetry that would hide an index transposition.
std::shared_ptr<Tensor_<double>> tensor(std::vector<IndexRange> ranges,int seed) {
  auto t=std::make_shared<Tensor_<double>>(ranges);
  t->allocate();
  t->zero();
  auto& w=t->storage_window();
  std::vector<Index> index(ranges.size());
  std::function<void(size_t)> fill=[&](size_t i) {
    if (i<ranges.size()) {
      for (const auto& b:ranges[i]) {
        index[i]=b;
        fill(i+1);
      }
      return;
    }
    const auto key=v2_rt::hash_key_n(index.data(),index.size());
    const auto [rank,off,count]=w.locate(key);
    if (rank || off+count>w.localsize()) throw std::logic_error("invalid test tile");
    std::unique_ptr<double[]> block(new double[count]);
    for (size_t k=0;k<count;++k) {
      size_t q=k, value=seed;
      for (const auto& axis:index) {
        value=(value*83 + axis.offset()+q%axis.size())%997;
        q/=axis.size();
      }
      block[k]=seed ? (double(value)-478.)/32768. : 0.;
    }
    if (index.size()==2) t->put_block(block,index[0],index[1]);
    else t->put_block(block,index[0],index[1],index[2],index[3]);
  };
  fill(0);
  t->fence();
  return t;
}

Result evaluate(int tile,double mix,double e0,bool zero_l,bool limited=false,bool density=false) {
  smith_opt::SmithOptConfig cfg;
  cfg.enabled=cfg.local_rma=cfg.gpu_subspace=cfg.caspt2_iter_profile=true;
  cfg.gpu_device_mib=limited ? 1 : 0;
  smith_opt::ScopedSmithOptGuard options(cfg);
  const int nc=density ? 17 : 9;
  auto c=std::make_shared<IndexRange>(nc,6,0,2);
  auto x=std::make_shared<IndexRange>(5,tile,c->nblock(),nc+2);
  auto v=std::make_shared<IndexRange>(31,13,c->nblock()+x->nblock(),nc+7);
  IndexRange cx=*c, xv=*x;
  cx.merge(*x);
  xv.merge(*v);
  IndexRange all=cx;
  all.merge(*v);
  auto t=tensor({cx,xv,cx,xv},7), l=tensor({cx,xv,cx,xv},zero_l ? 0 : 19);
  auto f=tensor({all,all},31);
  auto eig=std::make_shared<std::vector<double>>(nc+38);
  for (size_t i=0;i<eig->size();++i) eig->at(i)=0.005*i;
  gpu::deci::Batch batch;
  for (const auto& input:{t,l}) {
    const auto& w=input->storage_window();
    batch.inputs.push_back({w.local_data(),w.localsize()});
    batch.input_words+=w.localsize();
  }
  Result result;
  result[0].push_back(42.);
  const bool success=v2_rt::joined_deci(batch,mix,e0,{{c,x,v}},t,l,f,eig,result,{});
  if (success==limited || (limited && result[0]!=std::vector<double>{42.}))
    throw std::runtime_error("unexpected placement or partial CI output");
#ifdef BAGEL_CUDA
  if (density) {
    // The full batch must produce the same density and direct4 weights
    // as the host operator, and the same CI terms as the separate graph.
    using T=Tensor_<double>;
    T r0({},false,{},true), r1({*x,*x},false,{},true), r2({*x,*x,*x,*x},false,{},true);
    T r3({*x,*x,*x,*x,*x,*x},false,{},true), out({all,all},false,{},true);
    for (auto* tensor:{&r0,&r1,&r2,&r3}) {
      auto& w=tensor->storage_window();
      RMAWindow<double>::visit_local({&w},{&w},[](size_t n,const auto&,const auto& dst) {
        for (size_t i=0;i<n;++i) dst[0][i]=(int((i*37+13)%191)-91)/8192.;
      });
    }
    Result combined;
    combined[0].push_back(42.);
    size_t attempts=0;
    MSCASPT2::fast_dd::DensityJoin tail;
    tail.run=[&](gpu::deci::Batch& b,double w,const auto& links) {
      ++attempts;
      return v2_rt::joined_deci(b,w,e0,{{c,x,v}},t,l,f,eig,combined,links);
    };
    auto run=[&](bool gpu_on) {
      gpu::Caspt2Device scope(0,gpu_on);
      RDM<3> weight(x->size());
      size_t products=0;
      MSCASPT2::fast_dd::eval_density2_direct4_fast(out,true,&weight,&r0,&r1,&r2,&r3,
          *t,*l,mix,t.get(),*c,*x,*v,&products,gpu_on ? &tail : nullptr);
      if (products!=(gpu_on && !limited ? 56 : 0)) throw std::runtime_error("unexpected density path");
      auto& dst=out.storage_window();
      auto* data=dst.local_data();
      std::vector<double> values(data,data+dst.localsize());
      values.insert(values.end(),weight.data(),weight.data()+weight.size());
      return values;
    };
    auto ref=run(false), actual=run(true);
    if (attempts!=1 || ref.size()!=actual.size()) throw std::runtime_error("missing joint execution");
    for (size_t i=0;i<result.size();++i) {
      if (combined[i].size()!=result[i].size()) throw std::runtime_error("partial joint derivative");
      ref.insert(ref.end(),result[i].begin(),result[i].end());
      actual.insert(actual.end(),combined[i].begin(),combined[i].end());
    }
    double peak=0.;
    for (size_t i=0;i<ref.size();++i) {
      const double err=std::abs(ref[i]-actual[i]);
      if (!(err<=1.e-12*std::max(1.,std::abs(ref[i])))) throw std::runtime_error("joint mismatch");
      peak=std::max(peak,err);
    }
    std::cout<<"joint limited="<<limited<<" checked="<<ref.size()<<" max_abs="<<peak<<std::endl;
  }
#endif
  return result;
}
}

int main() try {
  check_teams();
  static_variables();
  if (mpi__->size()!=1) throw std::runtime_error("expected one rank");
  gpu::Caspt2Device device(0,true);
  for (bool zero_l:{false,true}) {
    const double e0=zero_l ? 0. : .25;
    const auto reference=evaluate(5,-.17,e0,zero_l);
    for (int tile:{3,2}) {
      const auto split=evaluate(tile,-.17,e0,zero_l);
      for (size_t i=0;i<5;++i) {
        if (reference[i].empty() || reference[i].size()!=split[i].size())
          throw std::runtime_error("incomplete flat derivative");
        double err=0.,scale=1.;
        for (size_t j=0;j<reference[i].size();++j) {
          err=std::hypot(err,reference[i][j]-split[i][j]);
          scale=std::hypot(scale,reference[i][j]);
        }
        std::cout<<"tile="<<tile<<" zero_l="<<zero_l<<" den="<<i<<" norm="<<err<<std::endl;
        if (!(err<=1.e-12*scale)) throw std::runtime_error("multi-tile CI mismatch");
      }
    }
  }
  evaluate(3,.23,.25,false,true);
#ifdef BAGEL_CUDA
  for (bool limited:{false,true}) evaluate(3,-.17,.25,false,limited,true);
#endif
  return 0;
} catch (const std::exception& e) {
  std::cerr<<e.what()<<std::endl;
  return 1;
}
