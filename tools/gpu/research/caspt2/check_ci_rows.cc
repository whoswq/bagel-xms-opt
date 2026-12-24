// SPDX-License-Identifier: GPL-3.0-or-later
// Link against the current SMITH libbagel as for check_density.cc.
// No GPU is required. Use OMP_NUM_THREADS=1 and 4 to exercise both modes.
#include <bagel_config.h>
#include <src/ci/fci/native_csf/csf_ci_rows.h>
#include <src/smith/smith_info.h>
#include <iostream>
#include <random>

namespace {
using std::size_t;
using Vec=std::vector<double>;

void require(bool pass, const char* why) {
  if (!pass) throw std::runtime_error(why);
}

struct EmptyReference : bagel::Reference {
  EmptyReference() { nact_=0; energy_.push_back(0.); }
};

size_t read_chunk(const std::string& value) {
  auto input=std::make_shared<bagel::PTree>();
  input->put("method",std::string("caspt2"));
  input->put("frozen",false);
  if (!value.empty()) input->put("cimaxchunk",value);
  return bagel::SMITH_Info<double>(std::make_shared<EmptyReference>(),input).cimaxchunk();
}

void check_limits() {
  require(read_chunk("")==317520001,"changed default cimaxchunk");
  require(read_chunk("2733028156")==2733028156ULL,"narrow cimaxchunk");
  for (auto text: {"0","-3","2.5","2305843009213693952","18446744073709551616"}) {
    bool rejected=false;
    try { read_chunk(text); } catch (const std::exception&) { rejected=true; }
    require(rejected,"invalid cimaxchunk accepted");
  }
  const auto dense=csf_ci::plan_rows(2760615,196,3,70956,2733028156ULL);
  require(!dense.streamed && dense.slab==1 && dense.words==2733028156ULL,"dense boundary");
  const auto stream=csf_ci::plan_rows(2760615,196,3,8264,317520001);
  require(stream.streamed && stream.words<=317520001 && stream.slab && stream.outer<2760615 &&
          stream.cache && stream.cache<2760615,"large streamed plan");
  std::cout<<"large plan outer="<<stream.outer<<" slab="<<stream.slab
           <<" singles="<<stream.cache<<" words="<<stream.words<<'\n';
  require(!csf_ci::plan_rows(size_t(INT_MAX)+1,196,3,100,317520001).slab,"LP64 rows");
  require(!csf_ci::plan_rows(1,65536,1,1,317520001).slab,"LP64 pairs");
  require(!csf_ci::plan_rows(1,196,INT_MAX,1,317520001).slab,"LP64 columns");
}

struct Fock {
  size_t n;
  Vec f;
  size_t ndim() const { return n; }
  const double* data() const { return f.data(); }
  double element(size_t i,size_t j) const { return f[i+j*n]; }
};

// Include cross-block edges in both directions, empty rows and duplicate
// columns. No symmetry or transpose identity is imposed on the CSR.
struct Table {
  size_t n, rows;
  bagel::csf_rdm4::CSR ops;
  size_t norb() const { return n; }
  size_t ncsf() const { return rows; }
  const bagel::csf_rdm4::CSR& excitations() const { return ops; }
  void first(const double* input,double* out) const {
    for (size_t i=0; i<rows*n*n; ++i) out[i]=ops.dot(i,input);
  }
  void double_slab_transposed_hi_outer(const double* x,const double* xt,size_t b,size_t count,double* out) const {
    bagel::csf_double_plan::fill_from_transposed_hi_outer(ops,x,xt,n,rows,b,count,out);
  }
};

double compare(const Vec& a,const Vec& b) {
  double scale=1.,err=0.;
  for (size_t i=0; i<a.size(); ++i) {
    err=std::hypot(err,a[i]-b[i]);
    scale=std::hypot(scale,b[i]);
  }
  require(err<=2.e-12*scale,"streamed projection mismatch");
  return err/scale;
}

void check(size_t n,size_t rows,size_t states,int diag,bool direct,bool minimum) {
  const size_t p=n*n, pairs=p*(p+1)/2;
  const size_t lower=rows*(3*states+4)+p*p+pairs+2*p+states*(p+1)+p+1;
  const size_t budget=minimum ? lower : rows*(states*(p+1)+2*p+2*states+1)*2/3;
  const auto plan=csf_ci::plan_rows(rows,p,states,rows,budget);
  require(plan.streamed && plan.slab && plan.outer<rows && plan.words<=budget,"expected streamed projection");
  if (minimum) {
    require(plan.slab==1 && plan.cache==1 && plan.outer==1,"minimum workspace");
    require(!csf_ci::plan_rows(rows,p,states,rows,lower-1).slab,"undersized workspace accepted");
  }
  std::mt19937 rng(73);
  auto sample=[&] { return (double(rng()%1001)-500.)/1001.; };
  Table t{n,rows,{}};
  t.ops.offsets.push_back(0);
  for (size_t r=0; r<rows*p; ++r) {
    const int nnz=rng()%5;
    for (int j=0; j<nnz; ++j) {
      t.ops.columns.push_back(rng()%rows);
      t.ops.values.push_back(sample());
    }
    t.ops.offsets.push_back(t.ops.values.size());
  }
  Fock f{n,Vec(p)};
  Vec ket(rows), weights(direct ? p*p*p : 0), init(rows*states), init4(p);
  csf_ci::CanonicalWeights w(n,states,diag!=-2,diag==-2 ? -1 : diag,3);
  for (auto* vec:{&ket,&weights,&init,&init4,&f.f,&w.one,&w.zero,&w.two_col0,&w.three_col0})
    std::generate(vec->begin(),vec->end(),sample);
  for (auto* blocks:{&w.two_blocks,&w.three_blocks})
    for (auto& block:*blocks) std::generate(block.begin(),block.end(),sample);
  Vec d(rows*p), weighted(rows), second(rows*p);
  t.first(ket.data(),d.data());
  for (size_t i=0; i<p; ++i)
    for (size_t r=0; r<rows; ++r) weighted[r]+=f.f[i]*d[r+i*rows];
  t.first(weighted.data(),second.data());
  for (size_t kl=0; kl<p; ++kl)
    for (size_t j=0; j<n; ++j)
      for (size_t r=0; r<rows; ++r) second[kl*rows+r]-=f.element(kl/n,j)*d[(kl%n+n*j)*rows+r];
  auto gemm=[](int m,int n,int k,const double* a,const double* b,double beta,double* c,int ldc) {
    csf_ci::direct4::blas_dgemm("N","N",m,n,k,1.,a,m,b,k,beta,c,ldc);
  };
  csf_ci::direct4::CanonicalRdm4Plan d4;
  if (direct) d4=csf_ci::direct4::build_canonical_rdm4_plan(weights.data(),n,w.bw);
  csf_ci::FusedDirect4State fused;
  Vec ref=init,ref4=init4;
  fused.plan=&d4;
  fused.out_p=ref4.data();
  csf_ci::contract_canonical(t,ket.data(),f,w,rows,-.38,ref.data(),gemm,nullptr,nullptr,direct ? &fused : nullptr);
  double err=0.;
  for (int cached=0; cached<=2; ++cached) {
    Vec out=init, out4=init4;
    fused.out_p=out4.data();
    csf_ci::contract_rows(t,ket.data(),f,w,plan,-.38,out.data(),gemm,cached ? d.data() : nullptr,
                          cached==2 ? second.data() : nullptr,direct ? &fused : nullptr);
    err=std::max({err,compare(out,ref),compare(out4,ref4)});
  }
  std::cout<<"rows="<<rows<<" states="<<states<<" diag="<<diag<<" direct="<<direct
           <<" outer="<<plan.outer<<" slab="<<plan.slab<<" cache="<<plan.cache<<" rel="<<err<<'\n';
}
}

int main() {
  check_limits();
  check(3,29,3,1,true,true);
  check(4,137,1,-2,false,false);
  check(4,137,2,0,true,false);
  check(4,137,3,-1,true,false);
  check(4,137,9,8,false,false);
  check(4,6149,3,-1,false,false);
  check(12,229,1,-2,false,false);
}
