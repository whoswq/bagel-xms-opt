// SPDX-License-Identifier: GPL-3.0-or-later
// Capacity tests use allocation plans only. No device or file storage.
// --plan HOST_MiB reads one "name o v q ao" per line. HOST_MiB is
// additional RAM after RHF and the thread_budget safety reservation.
#include <src/cc/wide_eom.h>
#include <charconv>
#include <iostream>
#include <sstream>
#include <string>

namespace {
using namespace bagel::cc;
using bagel::gpu::CapacityError;
constexpr size_t MiB=size_t(1)<<20;

Options options(size_t bytes) {
  return {60,7,1.e-10,1.e-8,bytes,0,.9,0,true,0,0,{1,80,32,1.e-8}};
}

// Plan retains floor(capacity/8) words. Round the inverse up to whole MiB.
size_t host_mib(size_t words) {
  constexpr size_t unit=MiB/sizeof(double);
  return (words+(words-1)/7+unit-1)/unit;
}

void report(const std::string& name,size_t o,size_t v,size_t q,size_t ao,size_t bytes) {
  const Options opt=options(bytes);
  // Zero panel allowance selects the smallest tile and staging lanes.
  // The trial has unlimited RAM so no allocations become file-backed.
  const auto unlimited=options(std::numeric_limits<size_t>::max());
  const wide::Plan ground(o,v,q,ao,unlimited.host_bytes,opt.history,opt.gpu,false,0,true);
  const wide::ExcitedPlan minimum(ground,unlimited,true);
  const size_t mib=host_mib(std::max(ground.ram,minimum.ram));
  std::cout<<"EOM_MEMORY_PLAN name="<<name<<" host_mib="<<bytes/MiB
           <<" ground_min_bytes="<<ground.ram*sizeof(double)
           <<" eom_min_bytes="<<minimum.ram*sizeof(double)
           <<" min_host_mib="<<mib;
  bool ground_ok=false;
  try {
    const auto current=wide::ground_plan(o,v,q,ao,opt);
    ground_ok=!current.file_words;
    if (ground_ok) {
      std::cout<<" tile="<<current.tile<<" side="<<current.side
               <<" ground_bytes="<<current.ram*sizeof(double);
      const wide::ExcitedPlan actual(current,opt);
      std::cout<<" ground_ok=1 eom_ok=1 space="<<actual.space<<" eom_bytes="<<actual.ram*sizeof(double)
               <<" ritz_reused_bytes="<<actual.saved*sizeof(double)
               <<" image_reused_bytes="<<actual.overlap*sizeof(double)<<'\n';
      return;
    }
  } catch (const CapacityError&) {
    // The current budget can fail at either the first tile or Davidson.
  }
  std::cout<<" ground_ok="<<ground_ok<<" eom_ok=0 space=0\n";
}

void check() {
  const Layout l(16,72,160);
  auto opts=options(1ul<<30);
  const auto& e=opts.eom;
  const eom::Plan all(l,e,size_t(-1));
  auto require=[](bool ok) { if (!ok) throw std::runtime_error("invalid EOM memory plan"); };
  require(all.words && !all.host && all.space==e.space && all.plan.cached);
  require(all.ladder-all.fold==eom_fold_size(l.o,l.v));
  const size_t p=l.P,gram=p*p+4*l.I*p;
  const size_t budget=all.ladder+gram+2*l.v*p-1;
  const eom::Plan partial(l,e,budget,all.words);
  require(partial.words<=budget && partial.space==e.space && partial.host && partial.host<=all.words);
  require(partial.shares_ladder(all.plan));
  require(partial.direction==partial.dim);
  const eom::Plan short_space(l,e,budget,1);
  require(short_space.space<e.space && !short_space.host && short_space.words<=budget);
  require(!eom::Plan(l,e,1,all.words).words);
  const LadderPlan a(l,gram+2*l.v*p,true),b(l,gram+6*l.v*p,true);
  require(a.gram_words && b.gram_words && a.tile!=b.tile);
  eom::Plan different=all;
  different.plan=a;
  require(different.shares_ladder(b) && !different.shares_ladder(all.plan));

  // A complete tiled calculation must keep both phases within RAM.
  const auto ground=wide::ground_plan(l.o,l.v,l.q,l.o+l.v,opts);
  const size_t column=l.x+pairs(l.x);
  require(ground.compact && ground.history_words==14*column && ground.shared==2*column);
  require(ground.integrals==l.o*l.o*(l.o*l.o+l.x)+l.x*l.x+pairs(l.o)*pairs(l.v));
  require(ground.ram==ground.extra+ground.factors+ground.integrals+2*ground.amps+
                      ground.scratch+ground.history_words-ground.shared);
  const wide::Plan ordinary(l.o,l.v,l.q,l.o+l.v,opts.host_bytes,opts.history,true,false);
  require(!ordinary.compact && !ordinary.shared && ordinary.ram>ground.ram);
  const wide::ExcitedPlan excited(ground,opts);
  require(excited.space==e.space && !ground.file_words && excited.ram*8<=opts.host_bytes);
  const size_t ritz=(excited.keep+excited.block)*excited.dim;
  require(excited.saved==ritz && excited.overlap==column);
  require(excited.arena+column==excited.work+ground.amps);
  require(excited.arena-ritz>=eom_detail::Compact{l.o,l.v}.dot_s);
  // The final AV column is the only aliased destination. Validate both
  // a short Ritz block and a block needing all of the image for restart.
  for (int roots : {1,3}) {
    auto test=opts;
    test.eom.roots=roots;
    const wide::ExcitedPlan plan(ground,test);
    require(plan.overlap==(roots==1 ? column : 0));
    const size_t count=2*plan.space*column+plan.arena;
    std::unique_ptr<double[]> mem(new double[count]);
    const wide::ExcitedBuffers b(mem.get(),ground,plan);
    require(b.x>=b.work+eom_detail::Compact{l.o,l.v}.dot_s);
    require(b.r+plan.block*column==mem.get()+count);
    require(b.s+ground.amps<=mem.get()+count && b.work+plan.work<=mem.get()+count);
    double* last=b.AV+(plan.space-1)*column;
    require((b.s==last)==bool(plan.overlap));
    std::vector<double> eps(l.o+l.v,0.),expected(column);
    const eom::Gaps gap{int(l.o),int(l.v),int(l.x),eps.data()};
    eom::HostVectors host;
    std::fill_n(b.V,column,0.);
    for (size_t i=0;i<ground.amps;++i) b.s[i]=double(i%101);
    host.map(column,eom::Compress{gap,b.V,b.s,expected.data()});
    last[-1]=-17.;
    b.compress(host,plan,gap,b.V,last);
    require(last[-1]==-17. && std::equal(expected.begin(),expected.end(),last));
  }
  auto rejected=[&](const wide::Plan& g) {
    try { wide::ExcitedPlan unused(g,opts); }
    catch (const bagel::gpu::CapacityError&) { return true; }
    return false;
  };
  auto unavailable=ground;
  unavailable.file_words=1;
  require(rejected(unavailable));
  const size_t least=wide::ExcitedPlan(ground,opts,true).ram;
  opts.host_bytes=sizeof(double)*(least+(least-1)/7);
  const wide::ExcitedPlan tight(ground,opts);
  require(tight.space==2*int(tight.block) && tight.ram<excited.ram);
  require(tight.saved==(tight.keep+tight.block)*tight.dim);
  --opts.host_bytes;
  require(rejected(ground));
  opts.host_bytes=1;
  require(rejected(ground));
  // Grow through staging and tile transitions. A viable RAM-only solve
  // must remain viable when granted more RAM.
  bool fit=false;
  for (size_t mb=1;mb<=512;++mb) {
    opts.host_bytes=mb*MiB;
    try {
      const auto current=wide::ground_plan(l.o,l.v,l.q,l.o+l.v,opts);
      const wide::ExcitedPlan trial(current,opts);
      require(!current.file_words && trial.space>=4);
      fit=true;
    } catch (const CapacityError&) { require(!fit); }
  }
  require(fit);
  std::cout<<"EOM_MEMORY_CHECK host_vectors=1 cache_reuse=1 ram_guard=1 ritz_reuse=1"
           <<" image_reuse=1 diis_reuse=1 packed_oovv=1"<<std::endl;
}
} // namespace

int main(int argc,char** argv) {
  try {
    if (argc==1) {
      check();
      return 0;
    }
    if (argc!=3 || std::string(argv[1])!="--plan")
      throw std::invalid_argument("Usage: eom_memory_check [--plan HOST_MiB]");
    size_t mib=0;
    const std::string arg=argv[2];
    const auto end=arg.data()+arg.size();
    const auto parsed=std::from_chars(arg.data(),end,mib);
    if (parsed.ec!=std::errc() || parsed.ptr!=end || !mib || mib>std::numeric_limits<size_t>::max()/MiB)
      throw std::invalid_argument("Expected a positive integer HOST_MiB");
    std::string line,name,extra;
    while (std::getline(std::cin,line)) {
      std::istringstream row(line);
      if (!(row>>name)) continue;
      size_t o,v,q,ao;
      if (!(row>>o>>v>>q>>ao) || row>>extra)
        throw std::invalid_argument("Expected name o v q ao");
      report(name,o,v,q,ao,mib*MiB);
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
  }
}
