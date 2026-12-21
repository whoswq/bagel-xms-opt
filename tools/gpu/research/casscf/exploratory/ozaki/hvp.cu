// SPDX-License-Identifier: GPL-3.0-or-later
// Apply the four density-fitted orbital contractions of the fixed-CI
// Hessian in stability/full.py. Orbital rotations, densities and one-body
// terms are held fixed. Split long Ozaki dot products at 65536 entries.
#include "common.cuh"
#include <resident_ops.cuh>

constexpr int active=occ-closed, depth=aux*occ;
constexpr size_t nout=size_t(ao)*occ;

__global__ void copy_trial(int m,int start,const double* src,double* dst) {
  int row=blockIdx.x*blockDim.x+threadIdx.x;
  if(row>=m) return;
  int p=start+row;
  dst[(p/aux*occ+blockIdx.y)*aux+p%aux]=src[size_t(m)*blockIdx.y+row];
}

__device__ double sym(const double* a,int p,int i,int j) {
  return a[(i*occ+j)*aux+p]+a[(j*occ+i)*aux+p];
}

__global__ void trace(const double* t,const double* d,double* rho) {
  int p=blockIdx.x*blockDim.x+threadIdx.x;
  if(p>=aux) return;
  double rc=0.,ra=0.;
  for(int i=0;i<closed;++i) rc+=sym(t,p,i,i);
  for(int i=0;i<active;++i) for(int j=0;j<active;++j)
    ra+=d[i*active+j]*sym(t,p,closed+i,closed+j);
  rho[p]=rc;
  rho[p+aux]=ra;
}

// Linearized mixed density in a real, pair-symmetrized active RDM basis.
__global__ void mixed(const double* t,const double* d,const double* g,const double* rho,double* dg) {
  const int p=blockIdx.x*blockDim.x+threadIdx.x;
  if(p>=aux) return;
  const int i=blockIdx.y,j=blockIdx.z;
  double x=0.;
  if(i<closed && j<closed) {
    x=-2*sym(t,p,i,j);
    if(i==j) x+=4*rho[p]+2*rho[p+aux];
  } else if(i<closed || j<closed) {
    int c=min(i,j),a=max(i,j)-closed;
    for(int b=0;b<active;++b)
      x-=d[a*active+b]*sym(t,p,closed+b,c);
  } else {
    int ab=(i-closed)*active+j-closed;
    x=2*d[ab]*rho[p];
    for(int k=0;k<active;++k) for(int l=0;l<active;++l)
      x+=g[(ab*active+k)*active+l]*sym(t,p,closed+k,closed+l);
  }
  dg[(i*occ+j)*aux+p]=x;
}

struct Operator {
  Blas h;
  Buffer<unsigned char> scratch;
  Buffer<> l,lo,d,g,rhs,trial;
  Buffer<> tmp{size_t(65536)*occ},lt{size_t(depth)*ao},dl{depth*occ},dg{depth*occ};
  Buffer<> rho{2*aux},first{nout},second{nout};
  Buffer<> segment{nout};
  int cached_half=-99, cached_project=-99;
  bool response;
  // In the resident grouping both reductions accumulate into first.p.
  Buffer<> dbg{aux*active*active};

  Operator(const std::string& root,bool response): response(response) {
    check(cublasCreate(&h.h));
    l.upload(read(root+"/stability-1220/L.bin",size_t(ao)*ao*aux));
    lo.upload(read("occupied.bin",size_t(depth)*ao));
    d.upload(read("d.bin",active*active));
    g.upload(read("g.bin",active*active*active*active));
    if(response) {
      dl.upload(read("pair.bin",depth*occ));
      rhs.resize(depth*occ);
      cas_pair_rhs<<<dim3(occ,occ),256>>>(dl.p,rhs.p,aux,closed,active,d.p);
      check(cudaGetLastError());
    } else rhs.upload(read("rhs.bin",depth*occ));
  }

  template<bool trans>
  void gemm(int mod,int m,int k,const double* a,int ld,const double* b,double* out,bool add=false) {
    const double one=1.;
    const double alpha=trans && response ? -.25 : 1.;
    const double beta=add ? 1. : 0.;
    const auto op=trans ? CUBLAS_OP_T : CUBLAS_OP_N;
    if(mod==-2) {
      // A second control only. Round each k-slice to FP64 and add it to
      // the preceding slices, in the same order as the Ozaki reductions.
      if constexpr(!trans) throw runtime_error("Unexpected split operation");
      else for(int p=0;p<k;p+=65536) {
        compensated<true><<<dim3((m+31)/32,(occ+7)/8),dim3(32,8)>>>(
          m,occ,std::min(k-p,65536),a+p,ld,b+p,segment.p,k);
        check(cudaGetLastError());
        if(!p && !add) check(cudaMemsetAsync(out,0,nout*sizeof(double)));
        check(cublasDaxpy(h.h,nout,&alpha,segment.p,1,out,1));
      }
    } else if(mod==-1) {
      compensated<trans><<<dim3((m+31)/32,(occ+7)/8),dim3(32,8)>>>(
        m,occ,k,a,ld,b,trans && response ? segment.p : out);
      if(trans && response) {
        check(cudaGetLastError());
        if(!add) check(cudaMemsetAsync(out,0,nout*sizeof(double)));
        check(cublasDaxpy(h.h,nout,&alpha,segment.p,1,out,1));
      }
    } else if(mod==0) {
      check(cublasDgemm(h.h,op,CUBLAS_OP_N,m,occ,k,&alpha,a,ld,b,k,&beta,out,m));
    } else {
      for(int p=0;p<k;p+=65536) {
        auto run=[&](void* buf) {
          return gemmul8::gemm<double>(h.h,op,CUBLAS_OP_N,m,occ,std::min(k-p,65536),
              &alpha,a+(trans?p:size_t(p)*ld),ld,b+p,k,p ? &one : &beta,out,m,mod,true,buf);
        };
        scratch.resize(size_t(run(nullptr).at(0)));
        run(scratch.p);
      }
    }
    check(cudaGetLastError());
  }

  void apply(const std::string& name,const std::string& label,int half,int project,int reduce) {
    if(half!=cached_half) for(int start=0;start<aux*ao;start+=65536) {
      int m=std::min(65536,aux*ao-start);
      gemm<false>(half,m,ao,l.p+start,aux*ao,trial.p,tmp.p);
      copy_trial<<<dim3((m+255)/256,occ),256>>>(m,start,tmp.p,lt.p);
      check(cudaGetLastError());
    }
    cached_half=half;
    gemm<true>(reduce,ao,depth,lt.p,depth,rhs.p,first.p);
    if(project!=cached_project) {
      for(int start=0;start<depth;start+=65536) {
        int m=std::min(65536,depth-start);
        gemm<false>(project,m,ao,lo.p+start,depth,trial.p,tmp.p);
        check(cudaMemcpy2DAsync(dl.p+start,depth*sizeof(double),tmp.p,m*sizeof(double),
                                 m*sizeof(double),occ,cudaMemcpyDeviceToDevice));
      }
      if(response) {
        // Mirror ResidentCasDF::swap_trial, using its own four CUDA kernels.
        const double one=1., zero=0.;
        constexpr int aa=active*active;
        cas_active_db<<<dim3(active,active),256>>>(dl.p,dg.p,aux,closed,active);
        check(cublasDgemm(h.h,CUBLAS_OP_N,CUBLAS_OP_N,aux,aa,aa,&one,
                          dg.p,aux,g.p,aa,&zero,dbg.p,aux));
        cas_trace<<<(aux+127)/128,128>>>(dl.p,rho.p,aux,closed,occ,d.p);
        cas_swap<<<dim3(occ,occ),256>>>(dl.p,rho.p,dg.p,aux,closed,occ,d.p,dbg.p,false);
      } else {
        trace<<<(aux+255)/256,256>>>(dl.p,d.p,rho.p);
        mixed<<<dim3((aux+255)/256,occ,occ),256>>>(dl.p,d.p,g.p,rho.p,dg.p);
      }
      check(cudaGetLastError());
      cached_project=project;
    }
    gemm<true>(reduce,ao,depth,lo.p,depth,dg.p,response ? first.p : second.p,response);
    if(!response) {
      const double one=1.;
      check(cublasDaxpy(h.h,nout,&one,second.p,1,first.p,1));
    }
    Host out(nout);
    first.download(out.data(),nout);
    const auto file=name+"."+label+(response ? ".response" : ".image");
    std::ofstream writer(file,std::ios::binary);
    writer.exceptions(std::ios::failbit|std::ios::badbit);
    writer.write(reinterpret_cast<const char*>(out.data()),nout*sizeof(double));
    writer.close();
    std::printf("WROTE %s\n",file.c_str());
    std::fflush(stdout);
  }
};

int main(int argc,char** argv) try {
  if(argc!=3) throw runtime_error("usage: hvp cluster_root hvp|response");
  const std::string stage=argv[2];
  if(stage!="hvp" && stage!="response") throw runtime_error("Unknown HVP stage");
  Operator op(argv[1],stage=="response");
  for(std::string trial:{"mode","gradient"}) {
    op.trial.upload(read(trial+".bin",nout));
    op.cached_half=op.cached_project=-99;
    op.apply(trial,"full",-1,-1,-1);
    op.apply(trial,"split",-1,-1,-2);
    for(int mod:modes) op.apply(trial,std::to_string(mod),mod,mod,mod);
    // Vary one family at a time while the two others stay at 20.
    for(auto family:{"reduce","project","half"}) for(int mod:{12,13,14,15,16}) {
      std::string stage=family;
      op.apply(trial,stage+std::to_string(mod),stage=="half" ? mod : 20,
               stage=="project" ? mod : 20,stage=="reduce" ? mod : 20);
    }
  }
  std::printf("DONE %s\n",argv[2]);
} catch(const std::exception& e) {
  std::fprintf(stderr,"%s\n",e.what());
  return 1;
}
