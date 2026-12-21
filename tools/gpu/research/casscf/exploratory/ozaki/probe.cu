// SPDX-License-Identifier: GPL-3.0-or-later
#include "common.cuh"

// Accumulate complete squared Frobenius norms. Packed AO pairs contribute
// twice off diagonal, reconstructing the full symmetric n*n*q tensor.
struct Triple { double ref,out,err; };
__global__ void stats(int m,int n,const double* ref,const double* out,
                      const double* weight,const double* scale,Triple* partial) {
  const int t=threadIdx.x;
  __shared__ Triple tmp[256];
  Triple s{};
  for(int i=blockDim.x*blockIdx.x+t;i<m*n;i+=gridDim.x*blockDim.x) {
    double w=weight ? weight[i/m] : 1.;
    double d=scale ? scale[i%m] : 1.;
    double x=__dmul_rn(ref[i],d), y=__dmul_rn(out[i],d), e=x-y;
    s.ref+=w*x*x;
    s.out+=w*y*y;
    s.err+=w*e*e;
  }
  tmp[t]=s;
  __syncthreads();
  for(int width=128;width;width/=2) {
    if(t<width) {
      tmp[t].ref+=tmp[t+width].ref;
      tmp[t].out+=tmp[t+width].out;
      tmp[t].err+=tmp[t+width].err;
    }
    __syncthreads();
  }
  if(!t) partial[blockIdx.x]=tmp[0];
}

__global__ void reshape_half(int m,int offset,const double* x,double* half) {
  int row=blockIdx.x*blockDim.x+threadIdx.x;
  if(row>=m) return;
  int p=offset+row;
  half[(p/aux*closed+blockIdx.y)*aux+p%aux]=x[size_t(m)*blockIdx.y+row];
}

struct Total {
  long double ref=0.,out=0.,err=0.;
  double ms[repeats]{};
};

struct Sweep {
  Buffer<unsigned char> workspace;
  Buffer<Triple> partial{1024};
  vector<Triple> sums=vector<Triple>(1024);
  Buffer<> control,result;
  Blas h;
  cudaEvent_t start{},stop{};
  Sweep() {
    check(cublasCreate(&h.h));
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
  }
  ~Sweep() { cudaEventDestroy(start); cudaEventDestroy(stop); }

  // One split axis per operator. Each dot product keeps its full depth.
  void run(const char* name,int rows,int cols,int k,const double* a,const double* b,
           const double* weights=nullptr,const double* scale=nullptr,double* half=nullptr) {
    const int mr=std::min(65536,rows), nc=std::min(4096,cols);
    control.resize(size_t(mr)*nc);
    result.resize(size_t(mr)*nc);
    constexpr int count=std::size(modes);
    Total total[count]{};
    std::printf("BEGIN %s %d %d %d\n",name,rows,cols,k);
    std::fflush(stdout);
    int panel=0;
    for(int j=0;j<cols;j+=nc) for(int i=0;i<rows;i+=mr,++panel) {
      int m=std::min(mr,rows-i),n=std::min(nc,cols-j);
      const double* x=a+i;
      const double* y=b+size_t(j)*k;
      compensated<<<dim3((m+31)/32,(n+7)/8),dim3(32,8)>>>(m,n,k,x,rows,y,control.p);
      if(half) reshape_half<<<dim3((m+255)/256,closed),256>>>(m,i,control.p,half);
      check(cudaGetLastError());
      const double one=1.,zero=0.;
      auto op=[&](int r,void* work) {
        return gemmul8::gemm<double>(h.h,CUBLAS_OP_N,CUBLAS_OP_N,m,n,k,&one,x,rows,
                                       y,k,&zero,result.p,m,r,true,work);
      };
      for(int mod:modes) if(mod) workspace.resize(size_t(op(mod,nullptr).at(0)));
      for(int rep=-1;rep<repeats;++rep) for(int ord=0;ord<count;++ord) {
        const int t=(panel+rep+1+ord)%count, mod=modes[t];
        if(rep>=0) check(cudaEventRecord(start));
        if(mod) op(mod,workspace.p);
        else check(cublasDgemm(h.h,CUBLAS_OP_N,CUBLAS_OP_N,m,n,k,&one,x,rows,y,k,&zero,result.p,m));
        check(cudaGetLastError());
        if(rep>=0) {
          check(cudaEventRecord(stop));
          check(cudaEventSynchronize(stop));
          float elapsed;
          check(cudaEventElapsedTime(&elapsed,start,stop));
          total[t].ms[rep]+=elapsed;
        }
        if(rep!=repeats-1) continue;
        stats<<<1024,256>>>(m,n,control.p,result.p,weights ? weights+j : nullptr,scale,partial.p);
        check(cudaGetLastError());
        partial.download(sums.data(),sums.size());
        for(auto s:sums) {
          total[t].ref+=s.ref;
          total[t].out+=s.out;
          total[t].err+=s.err;
        }
      }
      if(panel%16==0) {std::printf("PANEL %s %d\n",name,panel); std::fflush(stdout);}
    }
    for(int t=0;t<count;++t) {
      auto& z=total[t];
      const long double ref=std::sqrt(z.ref),out=std::sqrt(z.out),err=std::sqrt(z.err);
      if(!(ref>0.) || !std::isfinite(ref+out+err)) throw runtime_error("Invalid norm");
      std::printf("RESULT %s %d %.17Lg %.17Lg %.17Lg",name,modes[t],ref,out,err);
      for(double ms:z.ms) std::printf(" %.8f",ms);
      std::puts("");
    }
    std::fflush(stdout);
  }
};

void casscf(const std::string& path) {
  Buffer<> l,c,trial,lc(size_t(aux)*closed*ao);
  c.upload(read("coeff.bin",ao*ao));
  l.upload(read(path+"/stability-1220/L.bin",size_t(ao)*ao*aux));
  Sweep s;
  s.run("closed",ao*aux,closed,ao,l.p,c.p,nullptr,nullptr,lc.p);
  for(auto key:{"mode","gradient"}) {
    trial.upload(read(std::string(key)+".bin",ao*occ));
    s.run(key,ao*aux,occ,ao,l.p,trial.p);
  }
  l.clear();
  s.run("vc",aux*closed,ao-occ,ao,lc.p,c.p+ao*occ);
}

void white(const std::string& path) {
  auto v=read(path+"/metric-refine-1220/actual/device-factors.bin",aux*(aux+1));
  Buffer<> a,d,b,w;
  a.upload(v.data(),aux*aux);
  d.upload(v.data()+aux*aux,aux);
  int rank=std::count_if(v.begin()+aux*aux,v.end(),[](double x){return x>0.;});
  if(rank!=2874) throw runtime_error("Invalid spectral factors");
  auto raw=read(path+"/rhf-step0-1220/gpuB",size_t(ao)*ao*aux);
  Host weights;
  for(int j=0;j<ao;++j) {
    auto src=raw.data()+size_t(j)*ao*aux;
    auto dst=raw.data()+weights.size()*aux;
    if(src!=dst) std::copy_n(src,size_t(j+1)*aux,dst);
    for(int i=0;i<=j;++i) weights.push_back(i==j ? 1. : 2.);
  }
  b.upload(raw.data(),weights.size()*aux);
  w.upload(weights);
  Sweep s;
  s.run("spectral",aux,int(weights.size()),aux,a.p,b.p,w.p,d.p);
}

int main(int argc,char** argv) try {
  if(argc!=3) throw runtime_error("usage: probe cluster_root casscf|white");
  std::string stage=argv[2];
  if(stage=="casscf") casscf(argv[1]);
  else if(stage=="white") white(argv[1]);
  else throw runtime_error("Unknown stage");
  std::printf("DONE %s\n",argv[2]);
} catch(const std::exception& e) {
  std::fprintf(stderr,"%s\n",e.what());
  return 1;
}
