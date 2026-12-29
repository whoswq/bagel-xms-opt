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
    return defective && std::string(error.what())=="EOM-CCSD linearly dependent Ritz vectors";
  }
  return !defective && result.omega.size()==2 && result.matvecs==4;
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
  std::cout<<"EOM_FCI_CHECK max_abs="<<worst<<std::endl;
  return !(worst<1.e-9);
}
