// SPDX-License-Identifier: GPL-3.0-or-later
// Link against the SMITH build of BAGEL. Run on one rank:
//   check_rdm_window TABLE.bgcsf [--large|--gpu-verify|--contract|--full-cache]
// --large never builds RDMs. --contract computes one bra with a transition.
#include <bagel_config.h>
#include <src/global.h>
#include <src/ci/fci/fci.h>
#include <src/ci/fci/native_csf/native_context.h>
#include <src/smith/smith_opt_config.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace bagel;

namespace {
using Cache=csf_rdm4::StateRdmCache;
using Fock=std::shared_ptr<const Matrix>;
constexpr int states=3;

void require(bool ok,const char* message) {
  if (!ok) throw std::runtime_error(message);
}

double coefficient(int s,size_t r,size_t rows) {
  return std::sqrt(2./rows)*std::cos(std::acos(-1.)*(s+1)*(r+.5)/rows);
}

struct Fixture final : FCI {
  Fixture(const csf_rdm4::Table& table,int electrons_per_spin) {
    norb_=table.norb();
    ncore_=0;
    nstate_=states;
    nelea_=neleb_=electrons_per_spin;
    det_=std::make_shared<Determinants>(norb_,nelea_,neleb_,true,true);
    require(det_->size()==table.ndet(),"unexpected determinant count");
    cc_=std::make_shared<Dvec>(det_,nstate_);
    std::vector<double> root(table.ncsf());
    for (int s=0;s<nstate_;++s) {
      for (size_t r=0;r<root.size();++r) root[r]=coefficient(s,r,root.size());
      table.expand(root.data(),cc_->data(s)->data());
    }
  }
  void const_denom() override { throw std::logic_error("unexpected const_denom"); }
  void update(std::shared_ptr<const Matrix>) override { throw std::logic_error("unexpected update"); }
  std::shared_ptr<Dvec> form_sigma(std::shared_ptr<const Dvec>,std::shared_ptr<const MOFile>,
                                   const std::vector<int>&) const override {
    throw std::logic_error("unexpected form_sigma");
  }
};

struct Errors {
  size_t checked=0;
  double peak=0.;
  void add(double value,double ref,const char* what) {
    const double error=std::abs(value-ref);
    if (!(error<=1.e-11)) throw std::runtime_error(std::string(what)+" mismatch");
    peak=std::max(peak,error);
    ++checked;
  }
  void compare(const double* v,const double* ref,size_t count,const char* what) {
    for (size_t i=0;i<count;++i) add(v[i],ref[i],what);
  }
  template<class T> void tensor(const std::shared_ptr<T>& v,const std::shared_ptr<T>& ref,const char* what) {
    require(v && ref && v->size()==ref->size() && v->size(),"missing tensor or shape mismatch");
    compare(v->data(),ref->data(),v->size(),what);
  }
};

// Independent scalar expressions for selected source rows, including both
// ends of the CSF range. Evaluate E_kl (sum_ij f_ij E_ij C) from the CSR
// without creating another full D, F or weighted root.
void sample(const Cache& job,const Matrix& fock,Errors& errors,int state=0) {
  const size_t rows=job.rows,n=job.n;
  const auto& ex=job.table->excitations();
  auto d=[&](size_t c,size_t r) { return ex.dot(c*rows+r,job.c_ptr(state)); };
  for (size_t r : {size_t(0),rows/7,rows/2,rows-2,rows-1}) {
    for (size_t c=0;c<job.p;++c) {
      const size_t pos=c*rows+r;
      errors.add(job.d_ptr(state)[pos],d(c,r),"sample D");
      if (job.nstates==2)
        errors.add(job.d_ptr(1)[pos],ex.dot(pos,job.c_ptr(1)),"sample transition D");
      double f=0.;
      for (auto i=ex.offsets[pos];i<ex.offsets[pos+1];++i) {
        double weighted=0.;
        for (size_t a=0;a<job.p;++a) weighted+=fock.data()[a]*d(a,ex.columns[i]);
        f+=ex.values[i]*weighted;
      }
      for (size_t j=0;j<n;++j) f-=fock.element(c/n,j)*d(c%n+n*j,r);
      errors.add(job.f_ptr(state)[pos],f,"sample F");
    }
  }
}

// Trace over one electron. Contracted 4f reduces to the Fock contraction
// of 3-RDM, and the diagonal and transition 3-RDM reduce to their own 2-RDM.
void contract(const FCI& fci,const Fock& fock,const Cache& window,int electrons,Errors& errors) {
  std::vector<std::shared_ptr<const RDM<2>>> two;
  for (int k:{0,1}) two.push_back(std::get<1>(fci.rdm12_from_csf_cache(window,0,k)));
  auto out=fci.rdm34f_bra_batch_canonical(0,{0,1},{1,0},two,fock,window);
  require(out.size()==2 && std::get<1>(out[0]) && !std::get<1>(out[1]),"wrong contracted outputs");
  const size_t n=window.n,p=window.p;
  auto trace=[&](const double* x,size_t ab) {
    double sum=0.;
    for (size_t u=0;u<n;++u) sum+=x[ab+p*p*(n+1)*u];
    return sum;
  };
  for (size_t ab=0;ab<p*p;++ab) {
    for (int k:{0,1})
      errors.add(trace(std::get<0>(out[k])->data(),ab)/(electrons-2),two[k]->data()[ab],"3-RDM trace");
    double ref=0.;
    for (size_t c=0;c<p;++c) ref+=fock->data()[c]*std::get<0>(out[0])->data()[ab+p*p*c];
    errors.add(trace(std::get<1>(out[0])->data(),ab)/(electrons-3),ref,"4f-RDM trace");
  }
}

// Compare with global state labels. The full cache and window use
// different slab boundaries to exercise independent accumulation orders.
void compare_batch(const FCI& fci,const Fock& fock,const Cache& full,const Cache& window,
                   const std::vector<int>& global,int bra,const std::vector<int>& kets,
                   const std::vector<uint8_t>& need4,Errors& errors) {
  std::vector<int> refs;
  std::vector<std::shared_ptr<const RDM<2>>> two,ref_two;
  for (int k:kets) {
    refs.push_back(global.at(k));
    auto a=fci.rdm12_from_csf_cache(window,bra,k);
    auto b=fci.rdm12_from_csf_cache(full,global.at(bra),global.at(k));
    errors.tensor(std::get<0>(a),std::get<0>(b),"1-RDM");
    errors.tensor(std::get<1>(a),std::get<1>(b),"2-RDM");
    two.push_back(std::get<1>(a));
    ref_two.push_back(std::get<1>(b));
  }
  auto out=fci.rdm34f_bra_batch_canonical(bra,kets,need4,two,fock,window,0,127);
  auto ref=fci.rdm34f_bra_batch_canonical(global.at(bra),refs,need4,ref_two,fock,full);
  require(out.size()==kets.size() && ref.size()==kets.size(),"wrong batch size");
  for (size_t i=0;i<kets.size();++i) {
    errors.tensor(std::get<0>(out[i]),std::get<0>(ref[i]),"3-RDM");
    if (need4[i]) errors.tensor(std::get<1>(out[i]),std::get<1>(ref[i]),"4f-RDM");
    else require(!std::get<1>(out[i]) && !std::get<1>(ref[i]),"unexpected 4f-RDM");
  }
}

size_t transitions(const FCI& fci,const Fock& fock,const Cache& roots,const Cache& full,
                   int b,int k,bool diagonal,Errors& errors) {
  const auto window=FCI::csf_rdm_window(roots,*fock,b,k,diagonal);
  const size_t words=roots.rows*roots.p;
  require(window.nstates==2 && window.c_all.size()==2*roots.rows &&
          window.df_all.size()==3*words,"wrong transition window size");
  errors.compare(window.d_ptr(0),full.d_ptr(b),words,"bra D");
  errors.compare(window.d_ptr(1),full.d_ptr(k),words,"ket D");
  if (diagonal) {
    errors.compare(window.f_ptr(0),full.f_ptr(b),words,"bra F");
    compare_batch(fci,fock,full,window,{b,k},0,{0,1},{1,0},errors);
  } else {
    compare_batch(fci,fock,full,window,{b,k},0,{1},{0},errors);
  }
  // A window never has F(1), including when the diagonal was requested.
  auto two=std::get<1>(fci.rdm12_from_csf_cache(window,0,1));
  try {
    fci.rdm34f_bra_batch_canonical(0,{1},{1},{two},fock,window);
  } catch (const std::invalid_argument& e) {
    if (std::string(e.what()).find("missing Fock panel")!=std::string::npos) return window.bytes();
    throw;
  }
  throw std::runtime_error("canonical contraction accepted missing F(1)");
}
} // namespace

int main(int argc,char** argv) try {
  const bool run_contract=argc==3 && std::string(argv[2])=="--contract";
  const bool full_only=argc==3 && std::string(argv[2])=="--full-cache";
  const bool large=full_only || run_contract || (argc==3 && std::string(argv[2])=="--large");
  const bool verify=argc==3 && std::string(argv[2])=="--gpu-verify";
  require(argc==2 || large || verify,
          "Usage: check_rdm_window TABLE.bgcsf [--large|--gpu-verify|--contract|--full-cache]");
  static_variables();
  require(mpi__->size()==1,"requires a single MPI rank");
  smith_opt::SmithOptConfig cfg;
  uint64_t h[7];
  csf_rdm4::Reader file(argv[1]);
  file.read(h,7);
  require(h[2]==h[3] && h[2]<=h[1] && h[5]>states &&
          ((large && h[1]==14 && h[2]==7) || (h[1]>=3 && h[1]<=8 && (!run_contract || h[2]>=2))),
          "unsupported table for this mode");
  cfg.enabled=cfg.gpu_rdm=verify || run_contract;
  cfg.gpu_verify=verify || (run_contract && h[1]<=8);
  smith_opt::ScopedSmithOptGuard options(cfg);
  native_csf::Context context;
  context.table_path=argv[1];
  context.table=csf_rdm4::load(argv[1],h[1],h[2],h[3],h[4]);
  native_csf::TargetScope scope(&context);
  Fixture fci(*context.table,h[2]);
  const size_t n=h[1],rows=h[5];
  auto fock=std::make_shared<Matrix>(n,n,true);
  for (size_t j=0;j<n;++j)
    for (size_t i=0;i<=j;++i)
      fock->element(i,j)=fock->element(j,i)=(int((11*i+5*j+3)%31)-15)/32.;
  Errors errors;
  // Separate process for the baseline RSS. Never keep a full cache
  // alongside the large window and never materialize a 4-RDM here.
  if (full_only) {
    const auto full=fci.build_csf_rdm_cache(fock);
    require(full && full->df_all.size()==2*states*rows*n*n,"missing baseline panels");
    for (int s=0;s<states;++s) {
      for (size_t r=0;r<rows;++r) errors.add(full->c_ptr(s)[r],coefficient(s,r,rows),"full CI roundtrip");
      sample(*full,*fock,errors,s);
    }
    std::cout<<"RDM_FULL_PASS rows="<<rows<<" full_bytes="<<full->bytes()
             <<" checked="<<errors.checked<<" max_abs="<<errors.peak<<std::endl;
    return 0;
  }
  const auto roots=fci.build_csf_rdm_cache(fock,0);
  require(roots && roots->nstates==states && roots->rows==rows &&
          roots->c_all.size()==states*rows && roots->df_all.empty(),"expected roots only");
  std::shared_ptr<const Cache> full;
  if (!large) {
    full=fci.build_csf_rdm_cache(fock);
    require(full && full->df_all.size()==2*states*rows*n*n,"expected full cache");
    errors.compare(roots->c_all.data(),full->c_all.data(),states*rows,"roots");
  }
  size_t peak=0;
  for (int s=0;s<states;++s) {
    for (size_t r=0;r<rows;++r) errors.add(roots->c_ptr(s)[r],coefficient(s,r,rows),"CI roundtrip");
    const int transition=large && s ? (s+1)%states : s;
    const int local=1+(transition!=s);
    const auto window=FCI::csf_rdm_window(*roots,*fock,s,transition,true);
    require(window.nstates==local && window.c_all.size()==rows*local &&
            window.df_all.size()==(local+1)*rows*n*n,"wrong window size");
    peak=std::max(peak,window.bytes());
    errors.compare(window.c_ptr(0),roots->c_ptr(s),rows,"window C");
    if (local==2) errors.compare(window.c_ptr(1),roots->c_ptr(transition),rows,"transition C");
    sample(window,*fock,errors);
    if (run_contract && s==1) contract(fci,fock,window,2*h[2],errors);
    if (!large) compare_batch(fci,fock,*full,window,{s},0,{0},{1},errors);
    std::cout<<"state="<<s<<" transition="<<transition<<" panels="<<local+1
             <<" window_bytes="<<window.bytes()<<" checked="<<errors.checked
             <<" max_abs="<<errors.peak<<std::endl;
  }
  if (!large) {
    for (int b=0;b<states;++b)
      for (int k=0;k<states;++k) if (b!=k)
        for (bool diag:{false,true})
          peak=std::max(peak,transitions(fci,fock,*roots,*full,b,k,diag,errors));
  }
  std::cout<<"RDM_WINDOW_PASS rows="<<rows<<" roots_bytes="<<roots->bytes()
           <<" peak_window_bytes="<<peak<<" roots_and_window_bytes="<<roots->bytes()+peak
           <<" full_bytes="<<(full ? full->bytes() : 0)<<" checked="<<errors.checked
           <<" max_abs="<<errors.peak<<std::endl;
  return 0;
} catch (const std::exception& e) {
  std::cerr<<e.what()<<std::endl;
  return 1;
}
