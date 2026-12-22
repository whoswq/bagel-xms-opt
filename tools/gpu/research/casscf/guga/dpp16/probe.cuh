// SPDX-License-Identifier: GPL-3.0-or-later
// Standalone fixed-orbital, half-filled singlet test, no BGCSF01 at scale.
#include "walk.cuh"
#include "budget.h"
#include "overlap.cuh"
#include <unistd.h>
#include <iostream>
#include "stream.cuh"
#include <fstream>
#include <random>

using namespace bagel::gpu;
constexpr int states=5;
static int binomial(int n,int k) {
  int r=1;
  for (int i=1;i<=k;++i) r=r*(n+1-i)/i;
  return r;
}

double elapsed(Clock::time_point start) {
  check(cudaDeviceSynchronize());
  return std::chrono::duration<double>(Clock::now()-start).count();
}

void memory(const char* where) {
  size_t free,total;
  check(cudaMemGetInfo(&free,&total));
  std::printf("%s allocated_peak=%zu global_used=%zu free=%zu total=%zu\n",
              where,device_traffic().peak,total-free,free,total);
}

template<class T> void dump(std::ofstream& file,const T* data,size_t count) {
  file.write(reinterpret_cast<const char*>(data),count*sizeof(T));
}

// A worker is bound to one GPU, CSF ordering, tile size and spin sector.
// Only the graph, work buffers and the previous roots survive a new H.
struct Session {
  Blas blas;
  std::unique_ptr<tiled::Operator> graph;
  Buffer<> previous;
  vector<double> candidate,accepted;
  int last=-1,parent=-1;
  bool resident=false,reuse=false,checkpoint=true;
  double tolerance=0.;

  void save(const std::string& path) const {
    std::ofstream out(path,std::ios::binary);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    dump(out,candidate.data(),candidate.size());
    out.close();
  }
};

int solve_packet(int argc,char** argv,Session& session) {
  if (argc<6 || argc>8) throw runtime_error("Usage: probe NORB ACTIVE.bin TILE SUBSPACE MAXITER [guess.bin [oz]]");
  const int n=std::stoi(argv[1]),tile=std::stoi(argv[3]),space=std::stoi(argv[4]),limit=std::stoi(argv[5]);
  if (n<4 || n>16 || n%2 || space<2 || space>20 || limit<0 || limit>100 ||
      tile<=0 || tile>(1<<22) || (!limit && n>10)) throw runtime_error("Invalid dimensions");
  if (limit && argc<7) throw runtime_error("Provide a checked model or restart for the five roots");
  const int p=n*(n+1)/2,k=n*n,b=binomial(n,n/2),a=binomial(n,n/2-1),m=b*b-a*a;
  const size_t block=size_t(states)*m;
  std::ifstream file(argv[2],std::ios::binary);
  vector<double> ints(p*(p+1));
  double core;
  if (!file.read(reinterpret_cast<char*>(&core),8) ||
      !file.read(reinterpret_cast<char*>(ints.data()+p*p),p*8) ||
      !file.read(reinterpret_cast<char*>(ints.data()),8*p*p) || file.peek()!=EOF)
    throw runtime_error("Wrong packed active integral length");
  for (int j=p*p;j<p*(p+1);++j) ints[j]*=2.;
  for (double x:ints) if (!std::isfinite(x)) throw runtime_error("Nonfinite integral");

  const auto wall=Clock::now();
  auto& blas=session.blas;
  const bool first=!session.graph;
  if (first) {
    if (cold::host_room(cold::available())<2*cold::GiB+8*block+24*size_t(m))
      throw runtime_error("Insufficient host memory before CSF setup");
    check(cublasCreate(&blas.h));
  }
  memory("start");
  size_t free,total;
  if (first) {
    const tiled::Paths paths(n,n);
    if (paths.csf.size()!=size_t(m)) throw runtime_error("Invalid singlet dimension");
    check(cudaMemGetInfo(&free,&total));
    const size_t bytes=12*size_t(m)+4*(paths.base.size()+paths.pattern.size()+paths.off.size()+paths.edge.size())
        +8*paths.lut.size()+8*size_t(std::min(m,tile))*(2*p+1)
        +8*(block*8+m);
    if (bytes+(size_t(2)<<30)>cold::device_room(free,device_traffic().live))
      throw runtime_error("CI workspace exceeds device budget with reserve");
    session.graph=std::make_unique<tiled::Operator>(n,tile,paths,ints);
  } else {
    session.graph->hv.upload(ints);
#ifdef BAGEL_GEMMUL8
    session.graph->packed=false;  // the cached right factor belongs to the previous H
#endif
    session.graph->gram_route=tiled::Gram{};
  }
  std::printf("n=%d rows=%d states=%d tile=%d capacity=%d paths_seconds=%.6f reused_graph=%d\n",
              n,m,states,tile,states*(space+1),elapsed(wall),int(!first));
  auto& op=*session.graph;
  ci_dav::State dav;
  check(cudaDeviceGetAttribute(&dav.hardware.sm,cudaDevAttrMultiProcessorCount,0));
  dav.diagonal.resize(m);
  const auto diag_start=Clock::now();
  op.diagonal(dav.diagonal.p);
  double hf;
  dav.diagonal.download(&hf,1); // first occupation is doubly filled, low orbitals first
  std::printf("diag_seconds=%.6f reference=%.15f\n",elapsed(diag_start),hf+core);
  auto& roots=session.candidate;
  roots.resize(block);
  vector<double> energies(states);
  const int gram_mode=cold::setting("GUGA_RDM_AUTO",0) ? tiled::Gram::automatic : tiled::Gram::dense;
  if (!limit) {
    std::mt19937 gen(4711);
    std::normal_distribution<double> normal(0.,1./sqrt(double(m)));
    for (auto& x:roots) x=normal(gen);
    Buffer<> c,y(m),one(k),gram(k*k);
    vector<double> data(std::max(m,k*k));
    std::ofstream out("fixed.bin",std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    dav.diagonal.download(data.data(),m); dump(out,data.data(),m);
    for (int s=0;s<states;++s) {
      const auto* x=roots.data()+size_t(s)*m;
      c.upload(x,m); dump(out,x,m);
      op.apply(blas.h,c.p,y.p);
      y.download(data.data(),m); dump(out,data.data(),m);
      op.densities(blas.h,c.p,one.p,gram.p,gram_mode);
      one.download(data.data(),k); dump(out,data.data(),k);
      gram.download(data.data(),k*k); dump(out,data.data(),k*k);
    }
    memory("fixed");
    return 0;
  }
  if (!first) {
    if (session.accepted.size()!=block) throw runtime_error("No accepted CI roots");
    roots=session.accepted;
    std::printf("restart_vectors=%d resident_restart=%d\n",states,int(session.reuse));
  } else if (argc>=7 && std::string(argv[6])=="roots.bin") {
    std::ifstream input(argv[6],std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(roots.data()),8*block) || input.peek()!=EOF)
      throw runtime_error("Incorrect restart dimension");
    for (int s=0;s<states;++s) {
      double norm=0.;
      const double* x=roots.data()+size_t(s)*m;
      for (int i=0;i<m;++i) norm+=x[i]*x[i];
      if (!(std::abs(norm-1.)<1.e-8)) throw runtime_error("Invalid restart norm");
    }
    std::printf("restart_vectors=%d\n",states);
  } else if (argc>=7) {
    std::ifstream guess(argv[6],std::ios::binary);
    guess.exceptions(std::ios::failbit|std::ios::badbit);
    int count;
    guess.read(reinterpret_cast<char*>(&count),4);
    if (count<states || count>m) throw runtime_error("Invalid model");
    vector<int> ids(count);
    vector<double> small(count);
    guess.read(reinterpret_cast<char*>(ids.data()),4*count);
    if (ids.front()<0 || ids.back()>=m || !std::is_sorted(ids.begin(),ids.end()) ||
        std::adjacent_find(ids.begin(),ids.end())!=ids.end()) throw runtime_error("Invalid model rows");
    for (int s=0;s<states;++s) {
      guess.read(reinterpret_cast<char*>(small.data()),8*count);
      for (int i=0;i<count;++i) roots[size_t(s)*m+ids[i]]=small[i];
    }
    std::printf("model_size=%d\n",count);
  }
  if (argc==8) {
#ifdef BAGEL_GEMMUL8
    if (std::string(argv[7])!="oz") return 2;
    if (first) op.enable_oz(blas.h,8*block*8);
#else
    throw runtime_error("Rebuild with GEMMul8");
#endif
  }

  const bool mixed=cold::setting("GUGA_TRIAL_FP32",0)!=0;
  const char* requested_tol=std::getenv("GUGA_CI_TOL");
  const double tol=session.resident ? session.tolerance : requested_tol ? std::stod(requested_tol) : 1.e-10;
  if (!(tol>0. && tol<=1.e-10)) throw runtime_error("Invalid CI tolerance");
  std::printf("target_rms=%.15g\n",tol);
  if (mixed) op.prepare_trial(ints);
  int calls=0,it=0;
  size_t actions=0;
  double rms=0.,audit=0.,sigma=0.;
  int audits=0;
  auto apply=[&](const double* c,double* y,int count,bool=false,bool trial=false) {
    const double previous=calls ? dav.read_status().max_rms : -1.;
    const auto start=Clock::now();
    // Both Davidson routes write the independent final Hc into products.
    const bool verify=y==dav.products.p;
    if (verify) ++audits;
    for (int s=0;s<count;++s) op.apply(blas.h,c+size_t(m)*s,y+size_t(m)*s,verify,0,trial);
    const double sec=elapsed(start);
    sigma+=sec;
    std::printf("block=%d count=%d sigma_s=%.6f prev_rms=%.7g fp64_audit=%d trial_fp32=%d\n",++calls,count,sec,previous,int(verify),int(trial));
    if (calls==1) memory("first");
  };
  check(cudaMemGetInfo(&free,&total));
  free=cold::device_room(free,device_traffic().live);
  // The previous root allocation substitutes for the new Ritz output.
  free+=session.previous.count*sizeof(double);
  const auto available=cold::host_room(cold::available());
  const int requested=states*(space+1);
  const auto max_columns=std::min<size_t>(requested,cold::setting("GUGA_RESIDENT_COLUMNS",requested));
  auto plan=cold::plan(m,states,requested,max_columns,free,available);
  cold::Layout layout{};
  const auto percent=cold::setting("GUGA_TRANSFER_PCT",25);
  if (percent>100) throw runtime_error("Invalid GUGA_TRANSFER_PCT");
  if (!percent || !cold::setting("GUGA_H2D_BPS",SIZE_MAX) || !cold::setting("GUGA_D2H_BPS",SIZE_MAX))
    plan.capacity=plan.resident;
  if (cold::setting("GUGA_ADAPT",0) && plan.capacity>plan.resident) {
    const auto rates=cold::calibrate(op,blas.h,roots.data(),available);
    const bool restart=argc>=7 && std::string(argv[6])=="roots.bin";
    const int batch=restart ? (states+1)/2 : states;
    layout=cold::schedule(m,states,plan,free,available,rates,batch,percent);
    std::printf("schedule ceiling=%d batch=%d fraction_pct=%zu effective_up=%.0f effective_down=%.0f "
                "effective_pin_up=%.0f effective_pin_down=%.0f estimated_copy_s=%.6f\n",
                plan.capacity,batch,percent,rates.up,rates.down,rates.pin_up,rates.pin_down,layout.seconds);
    plan.capacity=layout.capacity;
  }
  std::printf("gram_mode=%d\n",gram_mode);
  std::printf("host_free_budget=%zu gpu_free_budget=%zu requested=%d resident=%d selected=%d\n",
              available,free,requested,plan.resident,plan.capacity);
  if (cold::setting("GUGA_PLAN_ONLY",0)) {
    std::printf("preview keep_q=%d keep_h=%d pin_q=%d pin_h=%d\n",
                layout.q ? layout.q : plan.resident,layout.h ? layout.h : plan.resident,
                int(layout.pin_q),int(layout.pin_h));
    return 0;
  }
  const auto solve_start=Clock::now();
  if (session.reuse && session.previous.count!=block) throw runtime_error("Missing device guess");
  std::swap(dav.vectors.p,session.previous.p);
  std::swap(dav.vectors.count,session.previous.count);
  if (layout.q)
    cold::streamed(dav,blas.h,m,states,layout,size_t(b)*b,apply,limit,roots,energies,rms,audit,it,actions,mixed,tol,session.reuse);
  else if (plan.capacity>plan.resident)
    cold::solve(dav,blas.h,m,states,plan.capacity,plan.resident,size_t(b)*b,apply,limit,
                roots,energies,rms,audit,it,actions,tol);
  else if (!dav.solve(blas.h,m,apply,states,limit,plan.capacity/states-1,size_t(b)*b,tol,
                      roots.data(),roots.data(),energies.data(),rms,audit,it,actions))
    throw runtime_error("Davidson failed");
  if (!audits || !std::isfinite(rms) || rms>=tol) throw runtime_error("Missing FP64 audit");
  std::printf("converged iterations=%d restarts=%zu actions=%zu max_rms=%.12g audit_s=%.6f sigma_s=%.6f ci_s=%.6f\n",
              it,dav.restarts,actions,rms,audit,sigma,elapsed(solve_start));
  memory("solved");
  if (argc>=7 && session.checkpoint) session.save("solution.bin");
  if (session.resident) {
    if (!layout.q) dav.vectors.upload(roots);
    if (!first) {
      dav.products.upload(session.accepted);
      std::unique_ptr<FILE,decltype(&fclose)> out(std::fopen("transport.log","w"),fclose);
      if (!out) throw runtime_error("Cannot write transport audit");
      check_overlap(out.get(),blas.h,m,states,dav.products.p,dav.vectors.p);
      if (std::fflush(out.get())) throw runtime_error("Failed to write transport audit");
    }
    std::swap(dav.vectors.p,session.previous.p);
    std::swap(dav.vectors.count,session.previous.count);
  }
  // Release the subspace before building ordered density products.
  dav.basis.clear(); dav.images.clear();
  Buffer<> one(k),gram(k*k);
  vector<double> d(k),g(k*k);
  const auto begin=Clock::now();
  std::ofstream densities("density.bin",std::ios::binary);
  densities.exceptions(std::ios::failbit | std::ios::badbit);
  double avg=0.;
  for (int s=0;s<states;++s) {
    if (!session.resident) dav.vectors.upload(roots.data()+size_t(m)*s,m);
    const double* c=session.resident ? session.previous.p+size_t(m)*s : dav.vectors.p;
    op.densities(blas.h,c,one.p,gram.p,gram_mode);
    one.download(d.data(),k); gram.download(g.data(),k*k);
    dump(densities,d.data(),k); dump(densities,g.data(),k*k);
    double tr=0.,norm=0.,energy=0.;
    for (int i=0;i<n;++i) tr+=d[i*(n+1)];
    for (int i=0;i<k;++i) norm+=g[i*(k+1)];
    auto pair=[](int i,int j) { if (i>j) std::swap(i,j); return j*(j+1)/2+i; };
    for (int i=0;i<k;++i) {
      const int x=pair(i%n,i/n);
      energy+=.5*d[i]*ints[p*p+x];
      for (int j=0;j<k;++j) energy+=.5*g[i+j*k]*ints[x+p*pair(j%n,j/n)];
    }
    std::printf("root=%d total=%.15f trace=%.13f casimir=%.13f contraction_error=%.6g\n",
                s,core+energies[s],tr,norm,std::abs(energy-energies[s]));
    if (!std::isfinite(tr+norm+energy+energies[s]) || std::abs(tr-n)>n*1.e-12 ||
        std::abs(norm-n*(n/2+2))>n*(n/2+2)*1.e-12 ||
        std::abs(energy-energies[s])>1.e-12*std::max(1.,std::abs(energy)))
      throw runtime_error("Ordered density invariant failed");
    avg+=(core+energies[s])/states;
  }
  std::printf("average=%.15f density_s=%.6f total_s=%.6f\n",avg,elapsed(begin),elapsed(wall));
  memory("end");
  return 0;
}

// A private socketpair inherited from the launcher. Only integer step IDs
// and tolerances cross it. Any failure closes the channel and stops CAS.
int main(int argc,char** argv) try {
  std::setvbuf(stdout,nullptr,_IOLBF,0);
  Session session;
  if (argc!=8 || std::string(argv[6])!="--serve") return solve_packet(argc,argv,session);
  session.resident=true;
  const size_t every=cold::setting("GUGA_SAVE_EVERY",10);
  std::unique_ptr<FILE,decltype(&fclose)> reply(fdopen(dup(STDOUT_FILENO),"w"),fclose);
  if (!reply || cold::setting("GUGA_PLAN_ONLY",0) || std::stoi(argv[5])<=0)
    throw runtime_error("Invalid resident worker configuration");
  int step,parent;
  double tol;
  while (std::cin>>step>>parent>>tol) {
    if (step==-1) {
      if (parent!=session.last || parent<0) throw runtime_error("Unexpected final checkpoint");
      if (!session.checkpoint) session.save("macro-"+std::to_string(parent)+"/solution.bin");
      return 0;
    }
    if (step!=session.last+1 || !((step==0 && parent==-1) ||
        (parent>=0 && (parent==session.last || parent==session.parent))) || !(tol>0. && tol<=1.e-10))
      throw runtime_error("Invalid resident trajectory");
    session.reuse=step>0 && parent==session.last;
    if (session.reuse) session.accepted.swap(session.candidate);
    session.parent=parent;
    session.tolerance=tol;
    session.checkpoint=every && size_t(step)%every==0;
    const std::string dir="macro-"+std::to_string(step);
    if (chdir(dir.c_str()) || !std::freopen("ci.log","w",stdout)) throw runtime_error("No CI log");
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    char model[]="guess.bin",roots[]="roots.bin";
    argv[6]=step==0 ? model : roots;
    if (solve_packet(argc,argv,session) || std::fflush(stdout) || chdir(".."))
      throw runtime_error("Resident solve failed");
    session.last=step;
    if (std::fprintf(reply.get(),"ok %d\n",step)<0 || std::fflush(reply.get())) return 1;
  }
  throw runtime_error("Unfinished resident job");
} catch (const std::exception& e) {
  std::fprintf(stderr,"probe failed: %s\n",e.what());
  return 1;
}
