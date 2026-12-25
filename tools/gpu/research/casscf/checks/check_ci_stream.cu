// SPDX-License-Identifier: GPL-3.0-or-later
// Compile this standalone. It exercises private kernels in their owning TU.
#include <src/multi/casscf/cuda/ci/ci.cu>

using namespace bagel::gpu;
using Array=std::vector<double>;
static int checks=0,failed=0,absolute=0;

static void compare(const char* name,const Array& expected,const Array& actual) {
  double err=0.,a=0.,b=0.;
  for (size_t i=0;i<expected.size();++i) {
    err=std::hypot(err,expected[i]-actual.at(i));
    a=std::hypot(a,expected[i]);
    b=std::hypot(b,actual[i]);
  }
  const double relative=1.e-12*std::max(a,b);
  const bool ok=std::isfinite(err) && std::isfinite(a) && std::isfinite(b)
                && err<=std::max(1.e-12,relative);
  ++checks;
  failed+=!ok;
  absolute+=ok && err>relative;
  std::cout<<name<<" size="<<expected.size()<<" norm_error="<<err<<" failed="<<!ok<<'\n';
}

// Nonuniform pair order, signed rotations, an identity step, an idle
// thread and a final phase mask. Compare each complete state separately.
static void rotate(int na,int nb,int states,int threads,bool share=false) {
  constexpr int steps=9;
  vector<CiPair> pairs[2];
  vector<uint32_t> mask[2];
  Buffer<CiPair> map[2];
  Buffer<uint32_t> bits[2];
  CiStrings strings[2];
  for (int s=0;s<2;++s) {
    const int len=s ? nb : na;
    const int offset=share ? 0 : s;
    for (int i=0;i<len;++i) mask[s].push_back((i*37)^5^offset);
    for (int k=0;k<steps;++k)
      for (int i=0;i<len/2;++i)
        pairs[s].push_back({(2*i+k)%len,(2*i+k+1)%len,(i+k+offset)%2 ? -1 : 1});
    if (!pairs[s].empty()) map[s].upload(pairs[s]);
    bits[s].upload(mask[s]);
    strings[s]={len,len/2,bits[s].p,map[s].p};
  }
  const auto a=strings[0],b=share ? a : strings[1];
  vector<double2> rotations;
  for (int k=0;k<steps;++k) {
    const double angle=k==1 ? 0. : .31*(k+1);
    rotations.push_back(make_double2(std::cos(angle),std::sin(angle)));
  }
  Array host(na*nb*states);
  for (size_t i=0;i<host.size();++i) host[i]=std::sin(.41*i);
  Buffer<> data,stream;
  Buffer<double2> rot;
  Buffer<uint32_t> negative;
  data.upload(host);
  stream.upload(host);
  rot.upload(rotations);
  const uint32_t phase=11;
  negative.upload(&phase,1);
  ci_rdm::rotate_strings<false><<<dim3(nb,states),threads,na*sizeof(double)>>>(
    a,b,steps,rot.p,negative.p,data.p);
  ci_rdm::rotate_strings<true><<<dim3(na,states),threads,nb*sizeof(double)>>>(
    a,b,steps,rot.p,negative.p,data.p);
  for (int beta=0;beta<2;++beta) {
    const auto m=beta ? b : a;
    if (!m.count) continue;
    const int size=(beta ? na : nb)*m.count;
    for (int k=0;k<steps;++k)
      ci_rdm::givens<<<dim3((size+127)/128,states),128>>>(
        na,nb,m.count,beta!=0,m.pairs+k*m.count,rot.p+k,stream.p);
  }
  ci_rdm::phase<<<(host.size()+127)/128,128>>>(a,b,host.size(),negative.p,stream.p);
  check(cudaGetLastError());
  Array actual(host.size()),streamed(host.size());
  data.download(actual.data(),actual.size());
  stream.download(streamed.data(),streamed.size());
  for (int s=0;s<states;++s) {
    const int first=s*na*nb;
    for (int beta=0;beta<2;++beta) for (int k=0;k<steps;++k)
      for (int j=0;j<strings[beta].count;++j) for (int i=0;i<(beta ? na : nb);++i) {
        const auto p=pairs[beta][k*strings[beta].count+j];
        const double c=rotations[k].x,t=rotations[k].y*p.sign;
        const int ia=first+(beta ? i*nb+p.i : p.i*nb+i);
        const int ib=first+(beta ? i*nb+p.j : p.j*nb+i);
        const double x=host[ia],y=host[ib];
        host[ia]=c*x+t*y;
        host[ib]=c*y-t*x;
      }
    for (int i=0;i<na*nb;++i)
      if (__builtin_parity((mask[1][i%nb]^mask[0][i/nb])&phase)) host[first+i]*=-1.;
    const Array expected(host.begin()+first,host.begin()+first+na*nb);
    compare("rotation",expected,Array(actual.begin()+first,actual.begin()+first+na*nb));
    compare("streamed_rotation",expected,Array(streamed.begin()+first,streamed.begin()+first+na*nb));
  }
}

static void multiply(cublasHandle_t blas,int m,int p,int stride) {
  const int ld=m+stride;
  Array b(ld*p),v(p*(p+1)),wanted(m*(p+1)),actual(wanted.size());
  for (size_t i=0;i<b.size();++i) b[i]=std::sin(i*.17);
  for (size_t i=0;i<v.size();++i) v[i]=std::cos(i*.33);
  for (int j=0;j<=p;++j) for (int k=0;k<p;++k) for (int i=0;i<m;++i)
    wanted[i+j*m]+=.5*b[i+k*ld]*v[k+p*j];
  Buffer<> left,right,out(wanted.size());
  left.upload(b);
  right.upload(v);
  ci_sigma::SparsePlan plan;
  plan.tiled=true;
  plan.multiply(blas,m,p,left.p,right.p,out.p,ld);
  out.download(actual.data(),actual.size());
  compare("sigma",wanted,actual);
}

// Exercise partial reductions, in-place replacement and selection. The
// middle state is already converged. Neither of the other two is.
static void correct(int n,int sm,int scratch) {
  constexpr int states=3;
  ci_dav::State solver;
  solver.hardware.sm=sm;
  solver.temp.resize(scratch);
  solver.status.resize(1);
  solver.active.resize(states);
  solver.rms.resize(states);
  solver.inv_norm.resize(states);
  const Array energies={-2.,-1.,.25};
  Array c(states*n),hc(states*n),diag(n),expected(states*n),actual(states*n);
  Array rms(states),inv(states),got_rms(states),got_inv(states);
  for (int i=0;i<n;++i) diag[i]=std::cos(i*.01);
  for (int s=0;s<states;++s) {
    double rr=0.,dd=0.;
    for (int i=0;i<n;++i) {
      const int j=s*n+i;
      c[j]=std::sin(j*.73);
      hc[j]=energies[s]*c[j]+(s==1 ? 0. : std::cos(i*.11));
      const double r=hc[j]-energies[s]*c[j];
      expected[j]=r/std::min(-.1,energies[s]-diag[i]);
      rr+=r*r;
      dd+=expected[j]*expected[j];
    }
    rms[s]=std::sqrt(rr/n);
    inv[s]=dd>0. ? 1./std::sqrt(dd) : 0.;
  }
  solver.diagonal.upload(diag);
  solver.values.upload(energies);
  Buffer<> x,y;
  x.upload(c);
  y.upload(hc);
  solver.correct(x.p,y.p,y.p,n,states,n,1.e-10);
  check(cudaGetLastError());
  ci_dav::Status status;
  solver.status.download(&status,1);
  int active[2];
  solver.active.download(active,2);
  if (status.active!=2 || active[0]!=0 || active[1]!=2) ++failed;
  y.download(actual.data(),actual.size());
  solver.rms.download(got_rms.data(),states);
  solver.inv_norm.download(got_inv.data(),states);
  compare("correction",expected,actual);
  compare("rms",rms,got_rms);
  compare("inverse_norm",inv,got_inv);
  hc[0]=NAN;
  y.upload(hc);
  solver.correct(x.p,y.p,y.p,n,states,n,1.e-10);
  solver.status.download(&status,1);
  if (status.active!=-1) ++failed;
}

int main() {
  Blas blas;
  check(cublasCreate(&blas.h));
  for (int p:{3,15,21,36,55,78,91}) {
    multiply(blas.h,257,p,13);
    multiply(blas.h,384,p,0);
  }
  correct(131,1,64);
  correct(7901,37,48);
  correct(100003,128,512);
  rotate(11,11,2,32,true);
  rotate(513,513,3,128,true);
  rotate(3,3,3,32);
  rotate(15,6,3,32);
  rotate(6,15,2,32);
  rotate(7,1,2,32);
  std::cout<<"checks="<<checks<<" failed="<<failed<<" abs_fallback="<<absolute<<'\n';
  return failed!=0;
}
