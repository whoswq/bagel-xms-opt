// SPDX-License-Identifier: GPL-3.0-or-later
// Standalone host check. Define BAGEL_CI_GUESS_CHECK and link libbagel
// for the initial subspace diagonalization and two-pass normalization.
#include <src/multi/casscf/cuda/ci/capacity.h>
#include <src/multi/casscf/cuda/ci/table_free_model.h>
#ifdef BAGEL_CI_GUESS_CHECK
#include <src/global.h>
#include <src/multi/casscf/cuda/ci/table_free_guess.h>
#endif
#include <iostream>
#include <numeric>

using namespace bagel::gpu;

static void require(bool ok) {
  if (!ok) throw std::runtime_error("Table-free singlet invariant failed");
}

static void reject(int n,int electrons,int states) {
  try { plan::ci_capacity(n,electrons,states,""); }
  catch (const std::invalid_argument&) { return; }
  throw std::runtime_error("Unexpected CI capacity");
}

template<int N>
static void reject_graph(int n,int ne) {
  try { guga::PathSet<N> graph(n,ne); }
  catch (const std::invalid_argument&) { return; }
  throw std::runtime_error("Unexpected GUGA graph");
}

static int pair(int i,int j) { return j*(j+1)/2+i; }

static void check_model(int n,int ne) {
  const int p=n*(n+1)/2,k=ne/2;
  const guga::PathSet<16> paths(n,ne);
  std::vector<double> h(p),v(p*p);
  // The diagonal of sum_{p<=q} (E_pq + E_qp)^2, counting E_pp only
  // once, is the singlet Casimir. In particular n and N are independent.
  for (int i=0;i<p;++i) v[i+p*i]=2.;
  const auto gram=singlet_model(n,ne,h.data(),v.data());
  const size_t d=gram.rows.size();
  const int expected=ne*(n+2-k);
  require(gram.dimension==paths.csf.size());
  for (size_t i=0;i<d;++i)
    require(std::abs(gram.matrix[i*(d+1)]-expected)<1.e-11);
  // A ladder with powers of three separates two-electron occupations
  // by tiny unique gaps. A constant density term gives N^2/2.
  std::fill(v.begin(),v.end(),0.);
  for (int i=0;i<n;++i) {
    h[pair(i,i)]=i>=k ? k-1+1.e-7*std::pow(3.,i-k) : i;
    for (int j=0;j<n;++j) v[pair(i,i)+p*pair(j,j)]=.03125;
  }
  const auto model=singlet_model(n,ne,h.data(),v.data());
  require(model.rows==gram.rows);
  std::vector<std::pair<double,int>> ordered;
  size_t same=0;
  for (size_t i=0;i<paths.csf.size();++i) {
    const auto code=paths.csf[i];
    int rank=0;
    double energy=.015625*ne*ne;
    for (int j=0;j<n;++j) {
      const int occ=((code>>j)&1)+2*((code>>(16+j))&1);
      if (j<k) rank+=2-occ;
      energy+=h[pair(j,j)]*occ;
    }
    if (rank>2) continue;
    require(same<d && size_t(model.rows[same])==i);
    for (size_t j=0;j<d;++j)
      require(std::abs(model.matrix[same*d+j]-(j==same ? energy : 0.))<1.e-11);
    ordered.emplace_back(energy,i);
    ++same;
  }
  require(same==d);
  std::sort(ordered.begin(),ordered.end());
  const int states=std::min(8,(n-k+1)*(n-k+2)/2);
  constexpr int offsets[]={0,1,2,3,4,6,9,10};
  for (int s=1;s<states;++s)
    require(std::abs(ordered[s].first-ordered[0].first-offsets[s]*1.e-7)<1.e-12);
#ifdef BAGEL_CI_GUESS_CHECK
  const auto x=table_free_singlet_guess(n,ne,states,h.data(),v.data(),0.);
  const auto m=paths.csf.size();
  require(x.size()==states*m);
  for (int s=0;s<states;++s) {
    require(std::abs(x[s*m+ordered[s].second])>.90);
    for (int t=0;t<=s;++t) {
      const double ov=std::inner_product(x.data()+s*m,x.data()+(s+1)*m,x.data()+t*m,0.);
      require(std::abs(ov-(s==t))<1.e-12);
    }
  }
  if (ne==n) require(x==table_free_guess(n,states,h.data(),v.data(),0.));
#endif
  std::cout<<"electrons="<<ne<<" orbitals="<<n<<" rows="<<paths.csf.size()
           <<" model="<<d<<" states="<<states<<"\n";
}

int main() {
#ifdef BAGEL_CI_GUESS_CHECK
  bagel::static_variables();
#endif
  reject(8,6,3);
  reject(10,12,3);
  reject(2,2,2);
  reject_graph<12>(10,14);
  reject_graph<14>(10,16);
  reject_graph<16>(10,17);
  reject_graph<16>(10,22);
  {
    plan::DirectCsfScope direct;
    reject(10,22,1);
    reject(5,12,1);
    reject(4,8,2);
    require(!plan::tiled_singlet(8,7));
    for (int n=2;n<=12;++n) for (int e=2;e<=2*n;e+=2) {
      const auto plan=plan::ci_capacity(n,e,1,"");
      const auto dims=plan::ci_dimensions(n,e);
      const guga::PathSet<16> paths(n,e);
      require(plan.rows==paths.csf.size() && dims.rows==plan.rows);
      // Weyl dimension formula, including the fully occupied irrep.
      require(dims.rows*(e/2+1)*(n-e/2+1)==dims.ndet*(n+1));
      require(plan.direct_route(plan.compressed_host,plan.compressed_device)==plan::CapacityRoute::compressed);
      const size_t limit=plan.compressed_device+(size_t(256)<<20);
      require(plan.direct_df_fraction(.8,0)==0. && plan.direct_df_fraction(.8,limit)==0.);
      require(std::abs(plan.direct_df_fraction(.8,2*limit)-.4)<1.e-15);
    }
  }
  reject(8,6,3);
  for (const auto& [n,e]:std::vector<std::pair<int,int>>{
      {2,2},{3,2},{3,4},{4,2},{4,8},{5,4},{5,6},{6,6},
      {8,6},{10,12},{12,16},{10,18},{12,20},{12,24}})
    check_model(n,e);
  std::cout<<"Table-free singlet checks passed\n";
}
