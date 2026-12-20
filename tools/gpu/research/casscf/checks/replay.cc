// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/df/cuda/df_jk.h>
#include <fstream>
#include <iomanip>
using namespace bagel::gpu;
int main(int argc,char** argv) {
  if (argc != 3 && argc != 4) return 2;
  std::ifstream in(argv[1],std::ios::binary);
  in.exceptions(std::ios::failbit | std::ios::badbit);
  int dims[4];
  in.read(reinterpret_cast<char*>(dims),sizeof(dims));
  auto [q,n,c,a]=dims;
  size_t o=c+a, nc=size_t(n)*c, nt=n*o;
  auto read=[&](size_t size) {
    vector<double> v(size);
    in.read(reinterpret_cast<char*>(v.data()),size*sizeof(double));
    return v;
  };
  auto l=read(triangle(n)*q);
  for (auto& event:stages) check(cudaEventCreate(&event));
  if (argc==4) {
    // Fixed closed orbitals from short_probe.py. Only time build_fock,
    // including the host transfers and the retained closed half.
    const bool write=std::string(argv[2])=="fock-reference";
    if (!write && std::string(argv[2])!="fock-test") return 2;
    std::ifstream snap(argv[3],std::ios::binary);
    snap.exceptions(std::ios::failbit | std::ios::badbit);
    std::string label;
    size_t count;
    snap>>label>>count;
    if (label!="coeff" || count<nc || snap.get()!='\n') return 2;
    vector<double> coeff(nc), f(size_t(n)*n), ref(f.size());
    snap.read(reinterpret_cast<char*>(coeff.data()),nc*sizeof(double));
    auto df=make_cas_df(0,.8,q,n,c,a,true,l.data());
    if (!write) {
      std::ifstream data("fock.bin",std::ios::binary);
      data.exceptions(std::ios::failbit | std::ios::badbit);
      data.read(reinterpret_cast<char*>(ref.data()),ref.size()*sizeof(double));
    }
    int failed=0, fallback=0;
    for (int j=-1;j<8;++j) {
      std::fill(f.begin(),f.end(),0.);
      const auto start=Clock::now();
      if (!df->build_fock(coeff.data(),c,-1.,2.,f.data(),true)) return 2;
      const double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
      if (j<0 && write) {
        ref=f;
        std::ofstream data("fock.bin",std::ios::binary);
        data.exceptions(std::ios::failbit | std::ios::badbit);
        data.write(reinterpret_cast<const char*>(ref.data()),ref.size()*sizeof(double));
      }
      Norms norm;
      for (size_t i=0;i<f.size();++i) norm.add(f[i],ref[i]);
      double err=sqrt(norm.diff), scale=sqrt(std::max(norm.a,norm.b));
      bool ok=std::isfinite(err)&&std::isfinite(scale)&&err<=std::max(1.e-12,1.e-12*scale);
      failed+=!ok;
      fallback+=ok && err>1.e-12*scale;
      std::cout<<std::setprecision(10)<<"FOCK "<<j<<" "<<ms;
      for(int i=0;i<3;++i) {
        float dt;
        check(cudaEventElapsedTime(&dt,stages[i],stages[i+1]));
        std::cout<<" "<<dt;
      }
      std::cout<<" "<<err<<" "<<scale<<std::endl;
    }
    std::cout<<"failed="<<failed<<" abs_fallback="<<fallback<<" peak_bytes="<<traffic.peak<<"\n";
    for(auto event:stages) check(cudaEventDestroy(event));
    return failed!=0;
  }
  auto lc=read(nc*q), la=read(size_t(n)*a*q);
  auto cc=read(size_t(q)*c*c), ca=read(size_t(q)*c*a), ac=read(size_t(q)*a*c);
  auto trials=read(8*nt);
  bool ref=std::string(argv[2])=="reference";
  auto df=make_cas_df(0,.8,q,n,c,a,!ref,l.data());
  // Legacy captures end with the weighted trials. New captures append
  // the macro RDMs and use raw Ta to exercise the fused Q response.
  if (in.peek()==std::char_traits<char>::eof()) {
    df->pairs(lc.data(),la.data(),cc.data(),ca.data(),ac.data());
  } else {
    size_t aa=size_t(a)*a;
    auto g=read(aa), g2=read(aa*aa), aag=read(q*aa);
    df->pairs(lc.data(),la.data(),cc.data(),ca.data(),ac.data(),g.data(),g2.data(),aag.data());
    std::cout<<"FUSED_Q 1\n";
  }
  std::fstream file("fp64.bin",std::ios::binary|(ref ? std::ios::out|std::ios::trunc : std::ios::in));
  file.exceptions(std::ios::failbit | std::ios::badbit);
  vector<double> y(nt), yr(nt);
  int failed=0, fallback=0;
  for(int j=-1;j<8;++j) {
    auto t=trials.data()+std::max(j,0)*nt;
    auto start=Clock::now();
    df->response(t,t+nc,y.data(),y.data()+nc);
    double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    if(j<0) continue;
    if(ref) {
      file.write(reinterpret_cast<char*>(y.data()),nt*sizeof(double));
      yr=y;
    } else file.read(reinterpret_cast<char*>(yr.data()),nt*sizeof(double));
    std::cout<<std::setprecision(10)<<"STEP "<<j<<" "<<ms;
    for(int i=0;i<5;++i) {
      float dt;
      check(cudaEventElapsedTime(&dt,stages[i],stages[i+1]));
      std::cout<<" "<<dt;
    }
    for (int b=0;b<2;++b) {
      Norms norm;
      for (size_t i=b?nc:0;i<(b?nt:nc);++i) norm.add(y[i],yr[i]);
      double err=sqrt(norm.diff), scale=sqrt(std::max(norm.a,norm.b));
      bool ok=std::isfinite(err)&&std::isfinite(scale)&&err<=std::max(1.e-12,1.e-12*scale);
      failed+=!ok;
      fallback+=ok && err>1.e-12*scale;
      std::cout<<" "<<err<<" "<<scale;
    }
    std::cout<<std::endl;
  }
  std::cout<<"failed="<<failed<<" abs_fallback="<<fallback<<" peak_bytes="<<traffic.peak<<"\n";
  for(auto event:stages) check(cudaEventDestroy(event));
  return failed!=0;
}
