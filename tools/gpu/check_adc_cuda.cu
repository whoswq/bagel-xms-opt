// SPDX-License-Identifier: GPL-3.0-or-later
// On one visible device, check the streamed folding kernel, the search
// back-projection and non-contiguous mixed GEMM against native products.
#include <src/adc/action.h>
#include <src/adc/search.cuh>
#include <src/adc/accelerate.cuh>
#include <numeric>
#include <random>

namespace {
using namespace bagel;
using namespace adc;
using gpu::Buffer;
using gpu::check;

Vector values(size_t n) {
  static std::mt19937 gen(481);
  std::normal_distribution<double> dist(0.,.04);
  Vector a(n);
  for (auto& x:a) x=dist(gen);
  return a;
}
double error(const Vector& a,const Vector& b) {
  double d=0,x=0,y=0;
  for (size_t i=0;i<a.size();++i) {
    d+=(a[i]-b.at(i))*(a[i]-b[i]);
    x+=a[i]*a[i];
    y+=b[i]*b[i];
  }
  return std::sqrt(d/std::max({1.,x,y}));
}
double norm(Buffer<>& sums) {
  Vector a(sums.count);
  sums.download(a.data(),a.size());
  return std::accumulate(a.begin(),a.end(),0.);
}

void folds(cublasHandle_t h) {
  constexpr size_t o=11,v=105,x=o*v,q=192;
  constexpr double one=1.,zero=0.,omega=.25;
  Vector gaps(x),reference(x*x),input(x*x),tmp(x*x),got(x*q),expect(x*q);
  for (size_t i=0;i<x;++i) gaps[i]=.4+.002*(i%v)+.01*(i/v);
  Buffer<> d,ov,w,u(x*x),p(x*x),back(x*q),sums(pairs::blocks);
  d.upload(gaps);
  ov.upload(values(x*q));
  const auto direction=values(x*q);
  w.upload(direction);
  check(cublasDgemm(h,CUBLAS_OP_T,CUBLAS_OP_N,x,x,q,&one,ov.p,q,w.p,q,&zero,u.p,x));
  u.download(input.data(),x*x);
  Fold fold{v,x,x,0,gaps.data(),input.data(),reference.data(),omega,true};
  double correct=0.;
  for (size_t i=0;i<x*x;++i) correct+=fold(i);
  p.upload(reference);
  check(cublasDgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,q,x,x,&one,ov.p,q,p.p,x,&zero,back.p,q));
  back.download(expect.data(),got.size());
  for (int tile:{11,3,1}) {
    double maxerr=0.;
    for (size_t first=0;first<x;first+=tile*v) {
      const int nr=std::min(x-first,tile*v),nc=first+nr;
      const bool full=tile==o;
      for (int i=0;i<nr;++i) for (int j=0;j<nc;++j)
        tmp[i*nc+j]=input[(first+i)*x+j]+(full?0.:input[j*x+first+i]);
      u.upload(tmp.data(),size_t(nr)*nc);
      pairs::launch(v,nr,nc,first,d.p,u.p,p.p,omega,full,sums.p);
      p.download(tmp.data(),size_t(nr)*nc);
      for (int i=0;i<nr;++i) for (int j=0;j<nc;++j) {
        const double diff=tmp[i*nc+j]-reference[(first+i)*x+j];
        if (!std::isfinite(diff)) throw std::runtime_error("Nonfinite ADC panel");
        maxerr=std::max(maxerr,std::abs(diff));
      }
    }
    const double de=std::abs(norm(sums)/correct-1.);
    if (!(maxerr<=1.e-11 && de<=1.e-11)) throw std::runtime_error("Native CUDA folding mismatch");
    std::cout<<"ADC_FOLD_TEST tile="<<tile<<" p_max="<<maxerr<<" norm_relative="<<de<<std::endl;
    search::Products fast;
    fast.active=true;
    for (int iter=0;iter<2;++iter) {
      w.upload(direction);
      if (!fast.direct(h,o,v,q,tile,d.p,ov.p,w.p,u.p,p.p,back.p,omega,sums.p))
        throw std::runtime_error("Missing ADC search action");
      back.download(got.data(),got.size());
      const double rel=error(expect,got),dn=std::abs(norm(sums)/correct-1.);
      // The FP32 image only generates trial vectors. No root is accepted
      // against this bound. Its exact residual always uses native FP64.
      if (!(rel<5.e-6 && dn<5.e-6 && fast.reused==size_t(iter)))
        throw std::runtime_error("Compressed ADC search mismatch");
      std::cout<<"ADC_SEARCH_TEST tile="<<tile<<" reuse="<<fast.reused
               <<" relative="<<rel<<" norm_relative="<<dn<<std::endl;
    }
  }
}

void amplitudes() {
  constexpr int rows=117,cols=1131,x=1301;
  auto t=values(rows*cols),a=values(2*x),b=values(2*x),c=values(2*x),d=values(2*x);
  Buffer<> mat,u,w,r,s;
  mat.upload(t);
  u.upload(a);
  w.upload(b);
  for (int count:{1,2}) for (bool trans:{false,true}) {
    if (count==1 && trans) continue;
    r.upload(c);
    s.upload(d);
    if (count==1) search::apply_t<false,1><<<rows,256>>>(
        rows,cols,x,mat.p,u.p,w.p,r.p,s.p,false);
    else if (trans) search::apply_t<true,2><<<(rows+31)/32,256>>>(
        rows,cols,x,mat.p,u.p,w.p,r.p,s.p,false);
    else search::apply_t<false,2><<<rows,256>>>(
        rows,cols,x,mat.p,u.p,w.p,r.p,s.p,true);
    check(cudaGetLastError());
    Vector out(2*x),other(2*x);
    r.download(out.data(),out.size());
    s.download(other.data(),other.size());
    auto p=c,q=d;
    for (int offset=0;offset<count*x;offset+=x) for (int i=0;i<rows;++i) {
      if (trans || count==1) p[offset+i]=q[offset+i]=0.;
      for (int j=0;j<cols;++j) {
        const auto z=t[trans ? j*rows+i:i*cols+j];
        p[offset+i]+=z*a[offset+j];
        q[offset+i]+=z*b[offset+j];
      }
    }
    const double e=std::max(error(out,p),error(other,q));
    if (!(e<1.e-12)) throw std::runtime_error("ADC amplitude pair mismatch");
    std::cout<<"ADC_T_TEST trials="<<count<<" transpose="<<trans<<" error="<<e<<std::endl;
  }
}

void paired_search(cublasHandle_t h) {
  constexpr size_t o=11,v=105,x=o*v,q=192,n=x*q;
  const double shifts[]={.21,.32};
  const auto trials=values(2*n);
  Vector gaps(x),expect(2*n),actual(2*n),norms(2*pairs::blocks);
  for (size_t i=0;i<x;++i) gaps[i]=.4+.002*(i%v)+.01*(i/v);
  Buffer<> gap,ov,w,panels(2*x*x),sums(2*pairs::blocks),tmp(n);
  gap.upload(gaps);
  ov.upload(values(n));
  search::Products search;
  search.buf.resize(n);
  search.active=true;
  for (int tile:{11,3,1}) {
    const size_t m=size_t(tile)*v*x;
    auto u=panels.p,p=u+m;
    search.encoded=false;
    w.upload(trials);
    for (int k=0;k<2;++k) {
      if (!search.direct(h,o,v,q,tile,gap.p,ov.p,w.p+k*n,u,p,tmp.p,
                         shifts[k],sums.p+k*pairs::blocks))
        throw std::runtime_error("Missing ADC scalar search");
      tmp.download(expect.data()+k*n,n);
    }
    sums.download(norms.data(),norms.size());
    auto target=norms;
    // The packed test includes a very short back-projection strip and a
    // final partial occupied panel. Both columns overwrite W in place.
    for (int cached=0;cached<2;++cached) {
      search.encoded=bool(cached);
      w.upload(trials);
      if (tile==o) search.pair(h,o,v,q,gap.p,ov.p,w.p,u,shifts[0],shifts[1],sums.p);
      else for (int k=0;k<2;++k)
        if (!search.direct(h,o,v,q,tile,gap.p,ov.p,w.p+k*n,u,p,w.p+k*n,
                           shifts[k],sums.p+k*pairs::blocks))
          throw std::runtime_error("Missing ADC panel search");
      w.download(actual.data(),actual.size());
      sums.download(norms.data(),norms.size());
      const double dy=error(actual,expect),dn=error(norms,target);
      if (!(dy<5.e-6 && dn<5.e-6)) throw std::runtime_error("ADC folded pair mismatch");
      std::cout<<"ADC_PAIR_TEST tile="<<tile<<" cached="<<cached<<" error="<<dy
               <<" norm_error="<<dn<<std::endl;
    }
  }
}

void mixed(cublasHandle_t h) {
  constexpr int m=1789,n=1351,k=1713;
  constexpr double one=1.;
  Accelerate route(size_t(160)<<20);
  Vector ref(m*n),trial(m*n);
  for (const bool transA:{false,true}) for (const bool transB:{false,true}) {
    const int lda=(transA?m:k)+7,ldb=(transB?k:n)+11;
    Buffer<> a,b,y,z;
    a.upload(values(size_t(transA?k:m)*lda));
    b.upload(values(size_t(transB?n:k)*ldb));
    const auto initial=values(m*n);
    y.upload(initial); z.upload(initial);
    check(cublasDgemm(h,transB?CUBLAS_OP_T:CUBLAS_OP_N,transA?CUBLAS_OP_T:CUBLAS_OP_N,
                      n,m,k,&one,b.p,ldb,a.p,lda,&one,y.p,n));
    route.mm(h,transA?'T':'N',transB?'T':'N',m,n,k,1.,a.p,lda,b.p,ldb,1.,z.p);
    y.download(ref.data(),ref.size());
    z.download(trial.data(),trial.size());
    double diff=error(ref,trial);
    std::cout<<"ADC_GEMM_TEST trans_a="<<transA<<" trans_b="<<transB<<" error="<<diff<<std::endl;
    if (!(diff<=1.e-11)) throw std::runtime_error("Non-contiguous GEMM mismatch");
  }
  route.report("test");
}
}

int main() {
  gpu::Blas handle;
  check(cublasCreate(&handle.h));
  folds(handle.h);
  amplitudes();
  paired_search(handle.h);
  mixed(handle.h);
}
