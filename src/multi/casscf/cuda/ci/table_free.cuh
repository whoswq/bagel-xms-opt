// SPDX-License-Identifier: GPL-3.0-or-later
// Included once from ci.cu, after the Davidson primitives.
#pragma once
#include "table_free.h"
#include "plan.h"
#ifdef BAGEL_CAS_SOLVER
#include "tiled/walk.cuh"
#include "tiled/stream.cuh"
#endif

namespace bagel { namespace gpu {

size_t ci_available_bytes(double fraction) {
  size_t free,total;
  check(cudaMemGetInfo(&free,&total));
  return MemoryBudget{free,total}.remaining(fraction,device_traffic().live);
}

size_t ci_available_bytes(double fraction,int device) {
  check(cudaSetDevice(device));
  return ci_available_bytes(fraction);
}

#ifdef BAGEL_CAS_SOLVER
namespace {
struct TableFreeSolver final : TableFreeCI {
  const int n,electrons,states,p;
  const TableFreeSingletGuess guess;
  const double fraction;
  const size_t host_limit,initial_rss;
  bool correction=false;
  int m;
  size_t ndet;
  Blas blas;
  std::unique_ptr<tiled::Operator> graph;

  TableFreeSolver(int n_,int electrons_,int states_,TableFreeSingletGuess guess_,double fraction_,size_t host_limit_)
      : n(n_),electrons(electrons_),states(states_),p(n>=2 && n<=16 ? n*(n+1)/2 : 0),
        guess(std::move(guess_)),fraction(fraction_),
        host_limit(host_limit_),initial_rss(host_limit ? cold::field("/proc/self/status","VmRSS:") : 0) {
    if (!plan::tiled_singlet(n,electrons) || states<1 || states>ci_dav::qr_limit ||
        !guess || !(fraction>0. && fraction<=1.))
      throw std::invalid_argument("Unsupported table-free singlet CI configuration");
    const auto dims=plan::ci_dimensions(n,electrons);
    ndet=dims.ndet;
    m=int(dims.rows);
    if (m<states) throw std::invalid_argument("More roots than singlet configurations");
    check(cublasCreate(&blas.h));
  }

  void begin_correction() override {
    if (correction) return;
    correction=true;
    if (graph) {
      graph->trial_hv.clear();
      graph->gram_route=tiled::Gram{};
#ifdef BAGEL_GEMMUL8
      graph->scratch.clear();
      graph->right.clear();
      graph->reference.clear();
      graph->packed=false;
#endif
    }
    std::printf("  CUDA_CI_TILED correction=fp64\n");
  }

  size_t host_room() const {
    const size_t available=cold::available(false);
    if (!host_limit) return available;
    const size_t rss=cold::field("/proc/self/status","VmRSS:");
    return std::min(available,cold::remaining(host_limit,cold::remaining(rss,initial_rss)));
  }

  static void require_room(const char* stage,size_t available,size_t need) {
    if (available<need)
      throw CapacityError(std::string("Insufficient memory for table-free CI ")+stage+
                          ": available="+std::to_string(available)+" required="+std::to_string(need));
  }

  // Reserve a diagonal, both Ritz blocks and at least three Q/HQ blocks
  // before choosing the row tile. Never reduce the number of roots.
  void prepare(const vector<double>& ints) {
    const size_t minimum=sizeof(double)*size_t(m)*(8*states+1);
    if (!graph) {
      const tiled::Paths paths(n,electrons);
      if (paths.csf.size()!=size_t(m)) throw runtime_error("Invalid singlet dimension");
      const size_t fixed=tiled::Graph::bytes(n,paths)+ints.size()*(sizeof(double)+(correction ? 0 : sizeof(float)));
      const auto available=ci_available_bytes(fraction);
      const size_t reserve=fixed+minimum+2*cold::GiB;
      require_room("GPU graph and panel",available,reserve+sizeof(double)*std::min(m,128)*(2*p+1));
      const size_t room=available-reserve;
      const int tile=int(std::min<size_t>(131072,room/sizeof(double)/(2*p+1)));
      graph=std::make_unique<tiled::Operator>(n,tile,paths,ints);
#ifdef BAGEL_GEMMUL8
      // An optional encoded product must not displace the minimum solve.
      if (!correction && graph->tile>=128 &&
          !graph->try_oz(blas.h,minimum+ints.size()*sizeof(float),ozaki::Policy("fast").iteration,fraction))
        std::printf("  CUDA_CI_TILED product=fp64 reason=workspace\n");
#endif
    } else {
      graph->hv.upload(ints);
#ifdef BAGEL_GEMMUL8
      // The right factor is tied to the active integrals, not to the graph.
      graph->packed=false;
#endif
    }
    if (!correction) graph->prepare_trial(ints);
    require_room("GPU Davidson vectors",ci_available_bytes(fraction),minimum+2*cold::GiB);
  }

  // Each state is checked before it contributes to the average. MOFile h
  // contains the one-body normal-order correction, so energy uses the
  // ordered Gram. BAGEL expects the normal-ordered density in i,j,k,l order.
  void densities(const vector<double>& ints,const double* roots,TableFreeResult& out) {
    const int k=n*n;
    Buffer<> one(k),gram(k*k),overlap(states*states);
    vector<double> d(k),g(k*k),two(k*k),metric(states*states);
    const double alpha=1.,zero=0.;
    check(cublasDgemm(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,states,states,m,&alpha,
                      roots,m,roots,m,&zero,overlap.p,states));
    overlap.download(metric.data(),metric.size());
    double orth=0.;
    for (int i=0;i<states*states;++i) {
      const double e=metric[i]-double(i%(states+1)==0);
      orth+=e*e;
    }
    if (!(orth<=states*1.e-24)) throw runtime_error("Lost orthogonality of table-free CI roots");

    out.one.assign(k,0.);
    out.two.assign(k*k,0.);
    auto pair=[](int i,int j) {
      if (i>j) std::swap(i,j);
      return j*(j+1)/2+i;
    };
    for (int s=0;s<states;++s) {
      graph->densities(blas.h,roots+size_t(m)*s,one.p,gram.p,tiled::Gram::automatic);
      one.download(d.data(),d.size());
      gram.download(g.data(),g.size());
      double tr=0.,norm=0.,energy=0.,exchange=0.;
      double one_norm=0.,two_norm=0.,one_diff=0.,adj_diff=0.,pair_diff=0.;
      for (int i=0;i<n;++i) tr+=d[i*(n+1)];
      for (int i=0;i<k;++i) {
        norm+=g[i*(k+1)];
        const int a=i%n,b=i/n,x=pair(a,b);
        energy+=.5*d[i]*ints[p*p+x];
        out.one[i]+=d[i];
        one_norm+=d[i]*d[i];
        const double delta=d[i]-d[b+n*a];
        one_diff+=delta*delta;
        for (int j=0;j<k;++j) {
          const int c=j%n,l=j/n;
          energy+=.5*g[i+j*k]*ints[x+p*pair(c,l)];
          two[i+j*k]=g[b+a*n+j*k]-(b==c ? d[a+l*n] : 0.);
        }
      }
      double trace_diff=0.,trace_norm=0.;
      for (int i=0;i<k;++i) {
        const int adj=i/n+n*(i%n);
        exchange+=two[i+k*adj];
        double contracted=0.;
        for (int j=0;j<n;++j) contracted+=two[i+k*(n+1)*j];
        const double delta=contracted-(electrons-1)*d[i];
        trace_diff+=delta*delta;
        trace_norm+=contracted*contracted;
        for (int j=0;j<k;++j) {
          const double value=two[i+k*j];
          const double a=value-two[adj+k*(j/n+n*(j%n))],b=value-two[j+k*i];
          two_norm+=value*value;
          adj_diff+=a*a;
          pair_diff+=b*b;
          out.two[i+k*j]+=value;
        }
      }
      // Sum_pq <E_pq E_qp> = n N + sum_pq Gamma_pq,qp.
      // The normal-ordered exchange sum for a singlet is N(2-N/2).
      const double spin=electrons*(2-electrons/2);
      const double expected=n*electrons+spin;
      if (!std::isfinite(tr+norm+energy+out.energies[s]+exchange+one_norm+two_norm+trace_norm) ||
          one_diff>1.e-24*one_norm || std::max(adj_diff,pair_diff)>1.e-24*two_norm ||
          trace_diff>1.e-24*std::max(trace_norm,one_norm*(electrons-1)*(electrons-1)) ||
          std::abs(exchange-spin)>1.e-12*expected || std::abs(tr-electrons)>electrons*1.e-12 ||
          std::abs(norm-expected)>expected*1.e-12 ||
          std::abs(energy-out.energies[s])>1.e-12*std::max(1.,std::abs(energy)))
        throw runtime_error("Table-free CI density invariant failed");
    }
    for (auto& x:out.one) x/=states;
    for (auto& x:out.two) x/=states;
  }

  TableFreeResult solve(const double* h,const double* v,double core,int maxiter,
                        double tol,const double* previous) override {
    if (!h || !v || !std::isfinite(core) || !(tol>0.) || !std::isfinite(tol) || maxiter<1)
      throw std::invalid_argument("Invalid table-free CI inputs");
    const size_t block=size_t(m)*states;
    const size_t host_need=block*sizeof(double)+(graph ? cold::GiB : 2*cold::GiB+24*size_t(m));
    require_room("host vectors and graph",host_room(),host_need);
    vector<double> ints(p*(p+1));
    std::copy_n(v,p*p,ints.data());
    for (int i=0;i<p;++i) ints[p*p+i]=2.*h[i];
    for (double x:ints) if (!std::isfinite(x)) throw runtime_error("Nonfinite active integral");
    const bool reused=bool(graph);
    prepare(ints);
    TableFreeResult out;
    out.rows=m;
    out.energies.resize(states);
    if (previous) out.roots=std::make_shared<vector<double>>(previous,previous+block);
    else out.roots=std::make_shared<vector<double>>(guess(n,electrons,states,h,v,core));
    if (out.roots->size()!=block) throw runtime_error("Wrong table-free initial root dimensions");
    auto& roots=*out.roots;
    ci_dav::State dav;
    dav.strict_fp64=correction;
    int device;
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&dav.hardware.sm,cudaDevAttrMultiProcessorCount,device));
    dav.diagonal.resize(m);
    graph->diagonal(dav.diagonal.p);

    const size_t free=ci_available_bytes(fraction),available=host_room();
    // The established tiled solver has fourteen expansion blocks plus the
    // roots. Only the storage split is selected from current resource data.
    const int requested=15*states;
    auto bounds=cold::plan(m,states,requested,requested,free,available);
    cold::Layout layout{};
    if (bounds.capacity>bounds.resident) {
      const auto rates=cold::calibrate(*graph,blas.h,roots.data(),available,false);
      layout=cold::schedule(m,states,bounds,free,available,rates,previous ? (states+1)/2 : states,45);
      bounds.capacity=layout.capacity;
    }
    std::printf("  CUDA_CI_TILED rows=%d states=%d tile=%d reused_graph=%d device=%zu host=%zu "
                "resident=%d capacity=%d streamed=%d\n",m,states,graph->tile,int(reused),free,
                available,bounds.resident,bounds.capacity,int(layout.q!=0));

    auto apply=[&](const double* c,double* y,int count,bool=false,bool trial=false) {
      const bool verify=y==dav.products.p;
      if (verify) out.audits+=count;
      for (int i=0;i<count;++i)
        graph->apply(blas.h,c+size_t(m)*i,y+size_t(m)*i,verify,0,trial);
    };
    if (layout.q) {
      cold::streamed(dav,blas.h,m,states,layout,ndet,apply,maxiter,roots,out.energies,
                     out.rms,out.audit_s,out.iterations,out.actions,!correction,tol,false,true,2);
    } else {
      if (!dav.solve(blas.h,m,apply,states,maxiter,bounds.capacity/states-1,ndet,tol,
                     roots.data(),roots.data(),out.energies.data(),out.rms,out.audit_s,
                     out.iterations,out.actions))
        throw runtime_error("Table-free Davidson failed");
      // Generalized Davidson may leave the solution in the basis instead.
      dav.vectors.upload(roots);
    }
    out.restarts=dav.restarts;
    if (out.audits<size_t(states) || !std::isfinite(out.rms) || out.rms>=tol ||
        !std::is_sorted(out.energies.begin(),out.energies.end()))
      throw runtime_error("Table-free CI failed the FP64 root audit");
    dav.basis.clear();
    dav.images.clear();
    dav.products.clear();
    dav.diagonal.clear();
    densities(ints,dav.vectors.p,out);
    for (auto& e:out.energies) e+=core;
    return out;
  }
};
} // namespace
#endif

std::unique_ptr<TableFreeCI> make_table_free_ci(int n,int electrons,int states,TableFreeSingletGuess guess,
                                                double fraction,size_t host_limit) {
#ifdef BAGEL_CAS_SOLVER
  return std::make_unique<TableFreeSolver>(n,electrons,states,std::move(guess),fraction,host_limit);
#else
  throw runtime_error("Table-free GUGA CI requires a CUDA build with cuSOLVER");
#endif
}

std::unique_ptr<TableFreeCI> make_table_free_ci(int n,int states,TableFreeGuess guess,double fraction,size_t host_limit) {
  if (!guess) throw std::invalid_argument("Missing table-free guess");
  return make_table_free_ci(n,n,states,[guess](int n,int,int states,const double* h,const double* v,double core) {
    return guess(n,states,h,v,core);
  },fraction,host_limit);
}

} }
