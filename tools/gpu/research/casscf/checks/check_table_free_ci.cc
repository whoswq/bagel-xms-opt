// SPDX-License-Identifier: GPL-3.0-or-later
// From the repository root, using the production CI object:
// test_src=tools/gpu/research/casscf/checks/check_table_free_ci.cc
// nvcc -std=c++17 -I. "$test_src" "$build/src/cuda_ci.o" $gemmul8_libs -lcublasLt -lcublas -lcusolver -o "$build/check_table_free_ci"
// "$build/check_table_free_ci"
// Set gemmul8_libs to the link flags of the CI object, or leave it empty
// for a cuSOLVER build without GEMMul8. No CSF file or molecule is needed.
#include <src/multi/casscf/cuda/ci/paths.h>
#include <src/multi/casscf/cuda/ci/table_free.h>
#include <src/util/cuda/resources.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace {
using std::vector;
using bagel::gpu::make_table_free_ci;
constexpr int n=6,states=2,rows=175,p=n*(n+1)/2;
constexpr double tol=1.e-10;
constexpr double a[n]={0.,0.,.8,.6,0.,0.},b[n]={0.,0.,-.6,.8,0.,0.};
int calls=0;
int pair(int i,int j) { return std::max(i,j)*(std::max(i,j)+1)/2+std::min(i,j); }

// Two closed core orbitals, then a singlet in rotated orbitals a,b.
// The states aa and ab are exact. Mix bb into the second seed to exercise
// the Davidson correction and keep the first Ritz residual zero.
vector<double> roots(double mix) {
  bagel::gpu::guga::PathSet<16> paths(n,n);
  if (paths.csf.size()!=rows) throw std::runtime_error("Unexpected test singlet dimension");
  vector<double> result(states*rows);
  const double inv=1./std::sqrt(1.+mix*mix);
  for (int i=2;i<=3;++i) for (int j=i;j<=3;++j) {
    const uint64_t code=(3u<<16) | (i==j ? (1u<<(16+i)) : (1u<<i)|(1u<<j));
    const auto row=std::find(paths.csf.begin(),paths.csf.end(),code)-paths.csf.begin();
    if (row==rows) throw std::runtime_error("Missing test CSF");
    const double weight=i==j ? 1. : std::sqrt(2.);
    result[row]=weight*a[i]*a[j];
    result[rows+row]=inv*weight*((a[i]*b[j]+b[i]*a[j])/std::sqrt(2.)+mix*b[i]*b[j]);
  }
  return result;
}

vector<double> seed(int orbitals,int count,const double*,const double*,double) {
  if (orbitals!=n || count!=states || ++calls!=1) throw std::runtime_error("Unexpected cold start");
  return roots(.1);
}

void require_rejection(double fraction,size_t limit,const char* reason) {
  vector<double> h(p),v(p*p);
  try {
    auto ci=make_table_free_ci(n,states,seed,fraction,limit);
    ci->solve(h.data(),v.data(),0.,10,tol,nullptr);
  } catch (const bagel::gpu::CapacityError& e) {
    if (std::string(e.what()).find(reason)==std::string::npos) throw;
    std::printf("rejected=%s\n",e.what());
    return;
  }
  throw std::runtime_error("Accepted an impossible memory budget");
}

void validate(const bagel::gpu::TableFreeResult& result,double base,double gap) {
  if (result.rows!=rows || result.audits<states || !(result.rms<tol) || result.iterations<1 ||
      result.energies.size()!=states || !result.roots || result.roots->size()!=rows*states ||
      result.one.size()!=n*n || result.two.size()!=n*n*n*n)
    throw std::runtime_error("Incomplete CI result or residual audit");
  double peak=0.;
  auto compare=[&](double got,double expected,const char* name) {
    const double error=std::abs(got-expected);
    if (!(error<1.e-9)) throw std::runtime_error(std::string("Mismatch in ")+name);
    peak=std::max(peak,error);
  };
  const auto exact=roots(0.);
  for (int s=0;s<states;++s) {
    compare(result.energies[s],base+s*gap,"energy");
    double dot=0.;
    for (int r=s*rows;r<(s+1)*rows;++r) dot+=exact[r]*(*result.roots)[r];
    for (int r=s*rows;r<(s+1)*rows;++r)
      compare((*result.roots)[r],dot<0. ? -exact[r] : exact[r],"CSF coefficients");
  }
  // Independent spin-summed RDM from the two-electron symmetric spatial
  // functions. Cross terms use the closed-shell exchange factor of 1/2.
  auto core=[](int i,int j) { return i==j && i<2 ? 2. : 0.; };
  auto act=[](int i,int j) { return 1.5*a[i]*a[j]+.5*b[i]*b[j]; };
  auto singlet=[](int i,int j) { return (a[i]*b[j]+b[i]*a[j])/std::sqrt(2.); };
  auto direct=[&](int i,int j,int k,int l) {
    return core(i,j)*(core(k,l)+act(k,l))+act(i,j)*core(k,l);
  };
  for (int j=0;j<n;++j) for (int i=0;i<n;++i) {
    compare(result.one[i+n*j],core(i,j)+act(i,j),"RDM1");
    for (int l=0;l<n;++l) for (int k=0;k<n;++k) {
      const double gamma=direct(i,j,k,l)-.5*direct(i,l,k,j)
                        +a[i]*a[k]*a[j]*a[l]+singlet(i,k)*singlet(j,l);
      compare(result.two[i+n*(j+n*(k+n*l))],gamma,"RDM2");
    }
  }
  std::printf("iterations=%d actions=%zu audits=%zu rms=%.6g max_error=%.6g\n",
              result.iterations,result.actions,result.audits,result.rms,peak);
}
} // namespace

int main() try {
  require_rejection(1.,1,"host vectors");
  require_rejection(1.e-12,0,"GPU graph");
  auto ci=make_table_free_ci(n,states,seed);
  bagel::gpu::TableFreeResult result;
  for (int step=0;step<3;++step) {
    if (step==2) ci->begin_correction();
    const double ea=-1.-.1*step,eb=.5+.1*step,core=2.3+.5*step,g=.125+.05*step;
    const double diag[n]={-8.,-4.,0.,0.,3.,7.};
    vector<double> h(p),v(p*p);
    for (int j=0;j<n;++j) for (int i=0;i<=j;++i)
      h[pair(i,j)]=(i==j ? diag[i] : 0.)+ea*a[i]*a[j]+eb*b[i]*b[j];
    // Uniform density-density operator, g N^2/2 in the packed convention.
    for (int j=0;j<n;++j) for (int i=0;i<n;++i) v[pair(i,i)+p*pair(j,j)]=g;
    result=ci->solve(h.data(),v.data(),core,30,tol,result.roots ? result.roots->data() : nullptr);
    validate(result,core+.5*g*n*n+2.*(diag[0]+diag[1]+ea),eb-ea);
  }
  if (calls!=1) throw std::runtime_error("Incorrect count of initial guesses");
  std::puts("Table-free CI checks passed");
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr,"%s\n",e.what());
  return 1;
}
