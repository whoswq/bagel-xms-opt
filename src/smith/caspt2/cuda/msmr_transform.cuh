// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// Include in the residual CUDA translation unit for the existing layout kernels.
#include <src/smith/caspt2/cuda/msmr.h>
namespace bagel { namespace gpu { namespace a1 {
namespace {
__global__ void joint_project_external(int c,int v, const AibjTile* tiles, double* physical, double* raw,
                                       bool expand) {
  const auto t=tiles[blockIdx.x];
  const int cv=c*v;
  const unsigned count=t.ni*t.na*t.nj*t.nb;
  for (unsigned k=blockIdx.y*blockDim.x+threadIdx.x;k<count;k+=blockDim.x*gridDim.y) {
    const int ia0=k/t.ni, jb0=ia0/t.na;
    const int pos=t.base+int(k)%t.ni+c*(ia0%t.na+v*(jb0%t.nj+c*(jb0/t.nj)));
    if (expand) {
      raw[pos]=physical[t.physical+k];
    } else {
      const int ia=pos%cv, jb=pos/cv;
      const int ex=ia%c+c*(jb/c)+cv*(jb%c+c*(ia/c));
      physical[t.physical+k]=(2./12.)*raw[pos]+(1./12.)*raw[ex];
    }
  }
}
__global__ void joint_scale(int n,double* data,const double* diag) {
  const int k=blockIdx.x*threads+threadIdx.x;
  if (k<n) data[k]*=diag[k];
}
}

size_t joint_transform(Dimensions d, const Layout& tiles, const vector<AibjTile>& external,
    const vector<SourcePlan>& plans, const vector<const double*>& input,
    const vector<double*>& output, const vector<const double*>& denom, size_t limit) {
  const bool expand=!denom.empty();
  const size_t ns=plans.size(), cv=size_t(d.nc)*d.nv;
  if (!cv || cv>INT_MAX/cv || ns<2 || external.empty() || external.size()>cv*cv ||
      input.size()!=ns+(expand?7:0) || output.size()!=ns+(expand?0:7) ||
      (expand && denom.size()!=ns+7))
    throw runtime_error("msmr_transform_dimensions");
  const size_t square=cv*cv;
  Sector sectors[7];
  size_t rows=0, matrix=0, largest=0, nt=0, np=0;
  for (int s=0; s<7;++s) {
    const auto m=plans[0].sectors[s];
    const size_t r=m.rows, n=tiles[s].words;
    if (m.rows<=0 || m.cols<=0 || !n || n>INT_MAX-rows || tiles[s].tiles.empty() ||
        tiles[s].tiles.size()>n || ns>n/r ||
        n!=r*ns*m.cols || r*ns*r>INT_MAX) throw runtime_error("msmr_transform_rank");
    for (const auto& p:plans)
      if (p.sectors[s].rows!=m.rows || p.sectors[s].cols!=m.cols || !p.sectors[s].shalf)
        throw runtime_error("msmr_transform_factors");
    sectors[s]={int(rows),int(n),int(r*ns),m.outer,m.middle};
    rows+=n;
    largest=std::max(largest,n);
    matrix=std::max(matrix,r*r*ns);
    nt=std::max(nt,tiles[s].tiles.size());
  }
  const size_t raw=rows/ns+square;
  if (raw>INT_MAX) throw runtime_error("msmr_transform_raw");
  for (const auto& p:plans) {
    if (p.input.empty()) throw runtime_error("msmr_transform_empty");
    np=std::max(np,p.input.size());
  }
  // Input tiles have one active tuple per reference. The joint matrix
  // stays on device while references are streamed in their original order.
  const size_t scratch=std::max(raw,largest);
  const size_t bytes=(rows+2*scratch+matrix)*sizeof(double)+sizeof(int)+
                     nt*sizeof(LayoutTile)+np*sizeof(SourceTile)+external.size()*sizeof(AibjTile);
  check(cudaSetDevice(Caspt2Device::current()));
  Blas blas;
  check(cublasCreate(&blas.h));
  check(cublasSetStream(blas.h,cudaStreamPerThread));
  size_t avail,total;
  check(cudaMemGetInfo(&avail,&total));
  if (bytes>MemoryBudget{avail,total}.available(.8,limit)) throw runtime_error("msmr_transform_budget");
  Buffer<> joint(rows),physical(scratch),packed(scratch),Y(matrix);
  Buffer<LayoutTile> map(nt);
  Buffer<SourceTile> src(np);
  Buffer<AibjTile> ext;
  ext.upload(external);
  Buffer<int> bad(1);
  check(cudaMemsetAsync(bad.p,0,sizeof(int)));
  auto grid=[](size_t n,size_t words){return dim3(n,std::min<size_t>(65535,1+words/n/threads));};
  auto orth=[&] {
    for (int s=0;s<7;++s) {
      auto sec=sectors[s];
      map.upload(tiles[s].tiles);
      auto g=grid(tiles[s].tiles.size(),sec.count);
      if (expand) {
        physical.upload(input[s],sec.count);
        packed.upload(denom[s],sec.count);
        joint_scale<<<blocks(sec.count),threads>>>(sec.count,physical.p,packed.p);
        reorder<true><<<g,threads>>>(sec,map.p,physical.p,joint.p);
      } else {
        reorder<false><<<g,threads>>>(sec,map.p,physical.p,joint.p);
        joint_finite<<<blocks(sec.count),threads>>>(sec.count,physical.p,bad.p);
        physical.download(output[s],sec.count);
      }
      check(cudaGetLastError());
    }
  };
  if (expand) orth();
  for (size_t i=0;i<ns;++i) {
    const auto& p=plans[i];
    const auto g=source_grid(p.input,raw);
    src.upload(p.input);
    if (!expand) {
      physical.upload(input[i],raw);
      source_tiles<true><<<g,threads>>>(src.p,physical.p,packed.p,nullptr);
      check(cudaGetLastError());
    }
    for (int s=0;s<7;++s) {
      const auto sec=sectors[s];
      const auto m=p.sectors[s];
      const int r=m.rows, rank=sec.rank, cols=m.cols;
      double* slab=packed.p+sec.offset/ns;
      double* result=joint.p+sec.offset;
      Y.upload(m.shalf,size_t(r)*rank);
      const double alpha=(s==0 || s==3)?std::sqrt(.5):1., beta=(!expand && i)?1.:0.;
      if (expand) {
        check(cublasDgemm(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,r,cols,rank,&alpha,Y.p,rank,
                          result,rank,&beta,slab,r));
      } else {
        if (s==1 || s==2) {
          const Sector pair{0,r*cols,r,m.outer,m.middle};
          source_exchange<<<blocks(pair.count),threads>>>(pair,slab);
          check(cudaGetLastError());
        }
        check(cublasDgemm(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,rank,cols,r,&alpha,Y.p,rank,
                          slab,r,&beta,result,rank));
      }
    }
    if (expand) {
      physical.upload(input[7+i],square);
      // Stage the external denominator in the final packed region and
      // multiply in physical order before the permutation.
      check(cudaMemcpy(packed.p+rows/ns,denom[7+i],square*sizeof(double),cudaMemcpyHostToDevice));
      joint_scale<<<blocks(int(square)),threads>>>(int(square),physical.p,packed.p+rows/ns);
    }
    joint_project_external<<<grid(external.size(),square),threads>>>(d.nc,d.nv,ext.p,physical.p,
                                  packed.p+rows/ns,expand);
    check(cudaGetLastError());
    if (expand) {
      source_tiles<false><<<g,threads>>>(src.p,packed.p,physical.p,bad.p);
      check(cudaGetLastError());
      physical.download(output[i],raw);
    } else {
      joint_finite<<<blocks(int(square)),threads>>>(int(square),physical.p,bad.p);
      check(cudaGetLastError());
      physical.download(output[7+i],square);
    }
  }
  if (!expand) orth();
  int invalid=0;
  bad.download(&invalid,1);
  if (invalid) throw runtime_error("msmr_transform_nonfinite");
  return bytes;
}

} } }
