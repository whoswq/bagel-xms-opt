// SPDX-License-Identifier: GPL-3.0-or-later
// Included inside bagel::gpu. Keep the ordinary FP64 sparse H and SpMM.
// Only the input graph and the records used to rebuild H change.
#pragma once
namespace guga {
struct Packed {
  const unsigned *off,*col;
  const unsigned char* pair;
};
struct Target {
  uint2* row;
  unsigned* pos;
  uint16_t* col;
  unsigned* path;
  unsigned width;
  __device__ void store(unsigned i,unsigned integral,unsigned a,unsigned b) const {
    const unsigned u=(a>>18)&8191,v=(b>>18)&8191;
    path[i]=integral|((u*width+v)<<12);
  }
};
using ci_matrix::scan;
#include "emit.cuh"

__global__ void products(int n,const double* lut,double* product) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i<n*n) product[i]=.5*lut[i/n]*lut[i%n];
}

#ifdef GUGA_ORIGINAL_ASSEMBLY
// Exact scalar loop used by the first molecular comparison.
template<int Lanes>
__global__ void assemble(int nnz,const unsigned* __restrict__ pos,const unsigned* __restrict__ path,
                         const double* __restrict__ product,const double* __restrict__ v,double* mat) {
  static_assert(Lanes==1);
  const int k=blockIdx.x*blockDim.x+threadIdx.x;
  if (k>=nnz) return;
  const unsigned end=pos[k+1];
  double sum=0.;
  for (unsigned i=pos[k];i<end;++i) {
    const unsigned code=path[i];
    sum+=product[code>>12]*v[code&4095];
  }
  mat[k]=sum;
}
constexpr int assembly_width=1;
#else
constexpr int assembly_width=2;
// Adjacent lanes cooperate on one matrix element. Increasing Lanes
// coalesces path loads and reduces the long tail of high-degree entries.
template<int Lanes>
__global__ void assemble(int nnz,const unsigned* __restrict__ pos,const unsigned* __restrict__ path,
                         const double* __restrict__ product,const double* __restrict__ v,double* mat) {
  const int k=(blockIdx.x*blockDim.x+threadIdx.x)/Lanes;
  const int lane=threadIdx.x%Lanes;
  double sum=0.;
  if (k<nnz) {
    const unsigned end=pos[k+1];
    #pragma unroll 2
    for (unsigned i=pos[k]+lane;i<end;i+=Lanes) {
      const unsigned code=path[i];
      sum+=product[code>>12]*v[code&4095];
    }
  }
  #pragma unroll
  for (int d=Lanes/2;d;d/=2) sum+=__shfl_down_sync(~0u,sum,d,Lanes);
  if (k<nnz && !lane) mat[k]=sum;
}
#endif
} // namespace guga

struct PackedSigma : GugaSigma {
  Buffer<unsigned> path;
  Buffer<double> product;
  void setup_graph(int norb,int ne,int m,int roots,size_t edges,size_t budget,const plan::CiPlan& cfg) {
    GugaSigma::setup_graph(norb,ne,m,roots,edges,budget,cfg);
    const unsigned width=graph.lut.count;
    if (rows>65535 || pairs*(pairs+1)>4096 || width>1024) return;
    cudaDeviceProp hw{};
    int device;
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&hw,device));
    const size_t bytes=rows*sizeof(unsigned);
    if (bytes+256>std::max(hw.sharedMemPerBlockOptin,hw.sharedMemPerBlock) ||
        hw.warpSize!=32 || hw.major<7) return;
    vector<unsigned> offsets(rows+1);
    graph.ptr.download(offsets.data(),offsets.size());
    size_t paths=0;
    for (int i=0;i<rows;++i) {
      const size_t w=offsets[i+1]-offsets[i];
      if (w>=46341) return;
      paths+=w*(w+1);
      if (paths>=INT_MAX) return;
    }
    if (!cfg.fits(rows,pairs,roots,paths,0,budget)) return;
    if (bytes>hw.sharedMemPerBlock) {
      check(cudaFuncSetAttribute(guga::emit<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
      check(cudaFuncSetAttribute(guga::emit<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
    }
    const guga::Packed s{graph.ptr.p,graph.index.p,graph.pair.p};
    auto& a=matrix;
    a.row.resize(rows+1);
    guga::emit<false><<<rows,256,bytes>>>(rows,pairs,s,{a.row.p,nullptr,nullptr,nullptr,width});
    ci_matrix::prefix<<<1,256>>>(rows,a.row.p);
    uint2 size{};
    check(cudaMemcpy(&size,a.row.p+rows,sizeof(size),cudaMemcpyDeviceToHost));
    if (!size.x || size.y!=paths) throw runtime_error("GUGA explicit path count mismatch");
    // Conservative production preflight plus the new product dictionary.
    const size_t dict=width*width*sizeof(double);
    if (budget<dict || !cfg.fits(rows,pairs,roots,paths,size.x,budget-dict) ||
        (plan::valid_rate(cfg.device.fp64) && !cfg.prefer_matrix(rows,pairs,roots,size.x))) {
      a.row.clear();
      return;
    }
    a.n=rows; a.nnz=size.x; a.capacity=roots;
    const size_t spare=budget-dict-cfg.matrix_bytes(rows,roots,paths,size.x);
    a.allow_trial=cfg.trial_cache(rows,roots,size.x,spare);
    a.col.resize(size.x); a.values.resize(size.x); a.pos.resize(size.x+1);
    path.resize(paths);
    product.resize(width*width);
    guga::products<<<(width*width+255)/256,256>>>(width,graph.lut.p,product.p);
    check(cudaMemcpy(a.pos.p+a.nnz,&size.y,sizeof(unsigned),cudaMemcpyHostToDevice));
    guga::emit<true><<<rows,256,bytes>>>(rows,pairs,s,{a.row.p,a.pos.p,a.col.p,path.p,width});
    check(cudaGetLastError());
    off_pairs=0;
    std::cout<<"  GUGA_MATRIX nnz="<<size.x<<" contributions="<<paths<<" factor_bytes="
             <<dict+4*paths<<std::endl;
  }
  template<int Lanes=guga::assembly_width>
  void assemble() {
    guga::assemble<Lanes><<<(matrix.nnz*Lanes+255)/256,256>>>(matrix.nnz,matrix.pos.p,path.p,product.p,
                                                v.p,matrix.values.p);
    check(cudaGetLastError());
  }
  void integrals(const double* one,const double* two) {
    if (!matrix.nnz) return CasCiSigma::integrals(one,two);
    matrix.ready=false;
    h.upload(one,pairs);
    v.upload(two,pairs*pairs);
    ci_sigma::pack_h<<<(pairs+127)/128,128>>>(pairs,h.p,v.p+pairs*pairs);
    assemble();
  }
  void diagonal(double* dst) const {
    if (matrix.nnz) return matrix.diagonal(dst);
    GugaSigma::diagonal(dst);
  }
  void apply(cublasHandle_t blas,int count,const double* c,double* out,bool compact=false) {
    if (matrix.nnz) return CasCiSigma::apply(blas,count,c,out);
    GugaSigma::apply(blas,count,c,out,compact);
  }
};
