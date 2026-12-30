// SPDX-License-Identifier: GPL-3.0-or-later
// A two-electron singlet has no connected triples. Both CCSD and its
// EOM Jacobian should reproduce exact diagonalization in this model.
#include <src/cc/eom_host.h>
#include <src/util/f77.h>
#include <numeric>
#include <random>

// Equal energies need not imply duplicate roots. A 2x2 Jordan block
// has two tiny residuals but only one independent right eigenvector.
static bool repeated_root(bool defective) {
  using namespace bagel::cc;
  eom::HostVectors host;
  EomResult result;
  const double eps[]={0.,1.,1.},diag[]={1.,1.};
  const int n=2+pairs(2),space=6,keep=3;
  eom::Vector V(n*space),AV(n*space),x(n*keep),r(n*keep),small(space*space);
  V[0]=V[n+1]=1.;
  auto apply=[&](const double* in,double* out,eom::Pass) {
    host.copy(out,in,n);
    if (defective) out[0]+=in[1];
  };
  try {
    eom::davidson(host,host,apply,{2,1,space,1.e-8},result,{1,2,2,eps},diag,
                  2,space,keep,V.data(),AV.data(),x.data(),r.data(),small.data());
  } catch (const std::runtime_error& error) {
    return defective && std::string(error.what())=="EOM linearly dependent Ritz vectors";
  }
  return !defective && result.omega.size()==2 && result.matvecs==4;
}

// Two nonorthogonal right eigenvectors in a complete SD subspace.
// Eliminating a level at 4 adds the same rational term to both roots.
static bool folded_roots(bool corrupt) {
  using namespace bagel::cc;
  eom::HostVectors host;
  EomResult result;
  const double eps[]={0.,1.,2.},diag[]={3.,3.};
  const int n=2+pairs(2),space=6,keep=3;
  eom::Vector V(n*space),AV(n*space),x(n*keep),r(n*keep),small(space*space),tmp(n);
  V[0]=V[n+1]=1.;
  int checks=0;
  auto apply=[&](const double* in,double* out,eom::Pass) {
    host.copy(out,in,n);
    out[0]+=.1*in[1];
    out[1]*=2.;
  };
  auto folded=[&](const double* in,double* out,double omega,eom::Evaluation mode) {
    const bool verify=mode.verify;
    apply(in,out,eom::Pass::search);
    if (verify) ++checks;
    for (int j=0;j<2;++j) out[j]+=.04/(omega-4.)*in[j];
    if (corrupt && verify) out[0]+=.01;
  };
  try {
    eom::davidson(host,host,apply,{2,60,space,1.e-11},result,{1,2,2,eps},diag,
                  2,space,keep,V.data(),AV.data(),x.data(),r.data(),small.data(),false,folded,tmp.data());
  } catch (const std::runtime_error& error) {
    return corrupt && checks==2 && std::string(error.what())=="EOM-CC3 final Jacobian residual check failed";
  }
  for (int j=1;j<=2;++j) {
    const double expected=.5*(j+4-std::sqrt((4-j)*(4-j)+.16));
    if (!(std::abs(result.omega.at(j-1)-expected)<1.e-11)) return false;
  }
  return !corrupt && checks==2 && result.iterations>1;
}

// The diagonal inverse returns a vector parallel to the Ritz vector.
// The Olsen denominator vanishes, but the raw residual spans the missing root.
static bool singular_constraint() {
  using namespace bagel::cc;
  eom::HostVectors host;
  EomResult result;
  const double eps[]={0.,1.,3.},diag[]={1.,3.};
  const int n=2+pairs(2),space=6,keep=3;
  eom::Vector V(n*space),AV(n*space),x(n*keep),r(n*keep),small(space*space),tmp(n);
  V[0]=V[1]=std::sqrt(.5);
  int checks=0;
  auto apply=[&](const double* in,double* out,eom::Pass) {
    host.copy(out,in,n);
    out[1]*=3.;
  };
  auto folded=[&](const double* in,double* out,double,eom::Evaluation mode) {
    apply(in,out,eom::Pass::search);
    if (mode.verify) ++checks;
  };
  eom::davidson(host,host,apply,{1,12,space,1.e-9},result,{1,2,2,eps},diag,
                1,space,keep,V.data(),AV.data(),x.data(),r.data(),small.data(),false,folded,tmp.data());
  return checks==1 && std::abs(result.omega.at(0)-1.)<1.e-12;
}

// The first root is exact from the first refresh. The second needs
// two new directions. Both must receive a full image and a separate
// verification at the end, even when a deferred root is unchanged.
static bool settled_root() {
  using namespace bagel::cc;
  eom::HostVectors host;
  EomResult result;
  const double eps[]={0.,1.,2.},diag[]={1.,2.};
  const int n=2+pairs(2),space=6,keep=3;
  eom::Vector V(n*space),AV(n*space),x(n*keep),r(n*keep),small(space*space),tmp(n);
  V[0]=V[n+1]=1.;
  int calls[2]={},checks[2]={};
  auto apply=[&](const double* in,double* out,eom::Pass) {
    for (int i=0;i<n;++i) out[i]=(1.+i)*in[i];
    out[1]+=.1*in[2];
    out[2]+=.02*in[3];
    out[3]+=.02*in[2];
  };
  auto folded=[&](const double* in,double* out,double omega,eom::Evaluation mode) {
    const int j=omega>1.5;
    if (mode.verify) ++checks[j];
    else ++calls[j];
    apply(in,out,eom::Pass::search);
    out[2]+=.1*in[1];
  };
  eom::davidson(host,host,apply,{2,12,space,1.e-10},result,{1,2,2,eps},diag,
                2,space,keep,V.data(),AV.data(),x.data(),r.data(),small.data(),false,folded,tmp.data());
  return checks[0]==1 && checks[1]==1 && calls[0]>=2 && calls[0]<calls[1];
}

static bool projected_secants() {
  using namespace bagel::cc::eom;
  const Ritz y{{1.,2.},{0.,0.},{1.,0.,0.,0.,0., .6,.8,0.,0.,0.}};
  const Vector old{.6,0.,.8,0., 0.,.8,0.,.6};
  int used=0;
  const auto d=secant_basis(y,5,old,4,1.e-9,used);
  if (used!=1) return false;
  for (int i=0;i<2;++i) for (int j=0;j<2;++j) {
    if (std::abs(ddot_(5,d.data()+5*i,1,y.coeff.data()+5*j,1)-(i==j))>1.e-13 ||
        std::abs(ddot_(4,d.data()+5*i,1,old.data()+4*j,1))>1.e-13) return false;
  }
  const auto plain=secant_basis(y,5,{},0,1.e-9,used);
  // The previous block is either unchanged or deficient after projection.
  const Vector deficient{.6,0.,.8,0., 0.,.6,.8,0.};
  return secant_basis(y,5,y.coeff,5,1.e-9,used)==plain &&
         secant_basis(y,5,deficient,4,1.e-9,used)==plain && used==1;
}

int main() {
  using namespace bagel::cc;
  using std::vector;
  const int n=6, q=12;
  const Layout l(1,n-1,q);
  vector<double> g(l.count), factors(n*n*q), h(n*n);
  std::mt19937 rng(632);
  std::uniform_real_distribution<double> dist(-.06,.06);
  for (int i=0;i<n;++i) {
    g[i]=i ? .1*i : -.8;
    for (int j=0;j<=i;++j)
      for (int k=0;k<q;++k)
        factors[(i*n+j)*q+k]=factors[(j*n+i)*q+k]=dist(rng);
  }
  auto df=[&](int i,int j){return factors.data()+(i*n+j)*q;};
  auto eri=[&](int i,int j,int a,int b) {
    return std::inner_product(df(i,j),df(i,j)+q,df(a,b),0.);
  };
  // Choose h so orbital 0 is doubly occupied and the Fock is diagonal.
  for (int i=0;i<n;++i) for (int j=0;j<n;++j)
    h[i*n+j]=(i==j ? g[i]:0.)-2.*eri(i,j,0,0)+eri(i,0,0,j);
  const double hf=2.*h[0]+eri(0,0,0,0);

  // Independent Hamiltonian in the normalized symmetric spatial product
  // basis. <ij|H|ab> = h_ia delta_jb + h_jb delta_ia + (ia|jb).
  const int m=pairs(n);
  vector<double> mat(m*m), eig(m), work(64*m);
  for (int i=0;i<n;++i) for (int j=0;j<n;++j)
    for (int a=0;a<n;++a) for (int b=0;b<n;++b) {
      const double hij=(j==b ? h[i*n+a]:0.)+(i==a ? h[j*n+b]:0.)+eri(i,a,j,b);
      mat[packed(i,j)+m*packed(a,b)]+=hij/std::sqrt((i==j ? 1.:2.)*(a==b ? 1.:2.));
    }
  int info=0;
  dsyev_("N","U",m,mat.data(),m,eig.data(),work.data(),work.size(),info);
  if (info) return 1;
  g[l.oooo]=eri(0,0,0,0);
  for (int a=1;a<n;++a) {
    g[l.ovoo+a-1]=eri(0,a,0,0);
    for (int b=1;b<n;++b) {
      const size_t ab=(a-1)*l.v+b-1;
      g[l.ovov+ab]=eri(0,a,0,b);
      g[l.oovv+ab]=eri(0,0,a,b);
      std::copy_n(df(a,b),q,g.data()+l.vv+ab*q);
      for (int c=1;c<n;++c) g[l.ovvv+ab*l.v+c-1]=eri(0,a,b,c);
    }
  }
  Options opt{60,7,1.e-13,1.e-12,1ul<<28,0,.9,0,false};
  // Dense storage must fit the two phases, not just the integrals.
  // A small host solver budget can still support a resident device.
  {
    auto trial=opt;
    trial.eom={1,80,32,1.e-8};
    if (!dense_eom_fits(l,trial)) return 1;
    trial.host_bytes=8*(l.count+l.n+1);
    if (dense_eom_fits(l,trial) || dense_eom_fits(l,trial,l.count+l.n+17,17) ||
        !dense_eom_fits(l,trial,1ul<<24,17)) return 1;
    trial.host_bytes-=8;
    if (dense_eom_fits(l,trial,1ul<<24,17)) return 1;
  }
  Solution sol;
  sol.t.resize(l.n);
  solve_cpu(l,opt,g.data(),sol);
  double worst=std::abs(hf+sol.corr-eig[0]);
  for (int space:{8,12,32}) {
    opt.eom={3,80,space,1.e-10};
    sol.eom={};
    solve_eom_cpu(l,opt,g.data(),sol);
    for (int k=0;k<opt.eom.roots;++k) {
      const double error=std::abs(sol.eom.omega.at(k)-(eig[k+1]-eig[0]));
      if (!(error<1.e-9 && sol.eom.residual.at(k)<=opt.eom.threshold)) return 1;
      worst=std::max(worst,error);
    }
  }
  // A conjugate pair straddling the cutoff must not turn into a real root.
  auto complex=eom::project({0.,1.,-1.,0.},2,1);
  if (complex.imag.size()!=2 || !(complex.imag[0]>0 && complex.imag[1]<0)) return 1;
  if (!repeated_root(false) || !repeated_root(true)) return 1;
  if (!folded_roots(false) || !folded_roots(true)) return 1;
  if (!singular_constraint() || !projected_secants() || !settled_root()) return 1;
  const double permuted[]={-1.,-5.,-2.,3.,1.},degenerate[]={-1.,-1.,-4.,2.,1.};
  if (eom::triples_pole(3,2,permuted)!=7. || eom::triples_pole(3,2,degenerate)!=6.) return 1;
  std::cout<<"EOM_FCI_CHECK max_abs="<<worst<<std::endl;
  return !(worst<1.e-9);
}
