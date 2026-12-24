// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/grad/y_density.h>

namespace bagel { namespace cas_response {
namespace {
// Coulomb trace and rank-one update. Both exchange permutations then
// operate on the original auxiliary-major DF with strided batched GEMMs.
__global__ void y_trace(int q,int o,int c,const double* f,double* w) {
  const int p=blockIdx.x*blockDim.x+threadIdx.x;
  if (p>=q) return;
  double sum=0.;
  for (int s=0;s<c;++s) sum+=f[p+q*(s+o*s)];
  w[p]=sum;
}
__global__ void y_coulomb(int q,int o,int c,int size,const double* w,const double* d,
                          const double* v,double* out) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=size) return;
  const int p=i%q, col=i/q;
  out[i]+=2.*w[p]*d[col]+((col%o==col/o && col/o<c) ? v[p] : 0.);
}
} // namespace

// Retain the complete DF operand and output on device. The input blocks
// are strided rectangles of orbital pairs, with q as the unit-stride index.
bool y_density(size_t q, size_t occ, size_t all, const double* full,
               const vector<YTask>& tasks, const vector<double*>& targets,
               int closed, const vector<const double*>& one_body, size_t ld) {
  const size_t nt=targets.size();
  if (!enabled() || !q || !occ || !all || !nt || nt>2 || !full || tasks.empty() ||
      q>INT_MAX/occ || q*occ>INT_MAX/all || closed<0 || size_t(closed)>occ || occ>all ||
      ld<occ || ld>INT_MAX/all || one_body.size()!=nt) return false;
  for (size_t t=0;t<nt;++t) if (!targets[t] || !one_body[t]) return false;
  Context& x=*session;
  const size_t panel=q*occ*all;
  const auto inside=[](size_t off,size_t len,size_t dim) { return len && off<dim && len<=dim-off; };
  size_t max_left=0, max_right=0, max_out=0, max_block=0;
  double operations=0.;
  for (const auto& task : tasks) {
    if (!inside(task.i_off,task.i_sz,occ) || !inside(task.j_off,task.j_sz,all)) return false;
    const size_t n=task.i_sz*task.j_sz;
    max_out=std::max(max_out,q*n);
    size_t width=0;
    for (const auto& term : task.terms) {
      if (!inside(term.k_off,term.k_sz,occ) || !inside(term.l_off,term.l_sz,all) ||
          term.dptrs.size()!=nt || term.trans.size()!=nt) return false;
      const size_t k=term.k_sz*term.l_sz;
      if (k>INT_MAX-width) return false;
      width+=k;
      max_block=std::max(max_block,n*k);
      for (const auto* ptr : term.dptrs) if (ptr) operations+=2.*q*n*k;
    }
    max_left=std::max(max_left,q*width);
    max_right=std::max(max_right,n*width);
  }
  // Do not stream many tiny BLAS calls or displace registered Z inputs.
  if (operations<std::max(x.opt.min_flops,2.e9) || !max_left || !max_right) return false;
  const size_t workspace=std::max(max_left+max_right+max_block+max_out,occ*all+2*q);
  const size_t words=panel*(1+nt)+workspace;
  if (!fits(words)) return false;
  try {
    if (!x.reserve(words)) return false;
    double* src=x.scratch.p;
    double* out=src+panel;
    double* left=out+nt*panel;
    double* right=left+max_left;
    double* block=right+max_right;
    double* dest=block+max_block;
    x.upload(src,full,panel);
    const auto stream=cudaStreamPerThread;
    check(cudaMemsetAsync(out,0,nt*panel*sizeof(double),stream));
    using gpu::ozaki::Route;
    const size_t remaining=(x.cap-x.pinned-x.scratch.count)*8;
    Route route=x.opt.ozaki2 ? Route(1,remaining,x.opt.moduli) : Route(0,0);
    const double one=1.,zero=0.;
    for (const auto& task : tasks) {
      const int n=task.i_sz*task.j_sz;
      // Concatenate all contributing (k,l) pairs into one reduction.
      // The left panel survives across targets, including transposed
      // storage and missing right blocks.
      int width=0;
      for (const auto& term : task.terms) {
        const double* a=src+q*(term.k_off+occ*term.l_off);
        const size_t bytes=q*term.k_sz*sizeof(double);
        check(cudaMemcpy2DAsync(left+q*width,bytes,a,q*occ*sizeof(double),bytes,term.l_sz,
                                cudaMemcpyDeviceToDevice,stream));
        width+=term.k_sz*term.l_sz;
      }
      if (!width) continue;
      for (size_t t=0;t<nt;++t) {
        int offset=0;
        for (const auto& term : task.terms) {
          const int k=term.k_sz*term.l_sz;
          if (!term.dptrs[t]) {
            check(cudaMemset2DAsync(right+offset,width*sizeof(double),0,k*sizeof(double),n,stream));
          } else {
            x.upload(block,term.dptrs[t],size_t(k)*n);
            if (term.trans[t]) {
              check(cublasDgeam(x.blas.h,CUBLAS_OP_T,CUBLAS_OP_T,k,n,&one,block,n,&zero,
                                 block,n,right+offset,width));
            } else {
              check(cudaMemcpy2DAsync(right+offset,width*sizeof(double),block,k*sizeof(double),
                                      k*sizeof(double),n,cudaMemcpyDeviceToDevice,stream));
            }
          }
          offset+=k;
        }
        route.gemm(x.blas.h,CUBLAS_OP_N,q,n,width,left,right,dest,false,t!=0);
        const size_t bytes=q*task.i_sz*sizeof(double);
        check(cudaMemcpy2DAsync(out+t*panel+q*(task.i_off+occ*task.j_off),q*occ*sizeof(double),
                                dest,bytes,bytes,task.j_sz,cudaMemcpyDeviceToDevice,stream));
      }
    }
    if (closed) {
      double* w=left;
      double* v=w+q;
      double* d=v+q;
      y_trace<<<(q+127)/128,128,0,stream>>>(q,occ,closed,src,w);
      check(cudaGetLastError());
      vector<double> exc(occ*all);
      const double two=2.,neg=-1.;
      for (size_t t=0;t<nt;++t) {
        for (size_t j=0;j<all;++j)
          for (size_t i=0;i<occ;++i)
            exc[i+occ*j]=(j>=occ || (j>=size_t(closed) && i<size_t(closed))) ?
                           one_body[t][i+ld*j] : 0.;
        x.upload(d,exc.data(),exc.size());
        double* z=out+t*panel;
        check(cublasDgemm(x.blas.h,CUBLAS_OP_N,CUBLAS_OP_N,q,1,occ*all,&two,src,q,d,occ*all,&zero,v,q));
        y_coulomb<<<(panel+255)/256,256,0,stream>>>(q,occ,closed,panel,w,d,v,z);
        check(cudaGetLastError());
        check(cublasDgemmStridedBatched(x.blas.h,CUBLAS_OP_N,CUBLAS_OP_N,q,all,occ,
              &neg,src,q,q*occ,d,occ,0,&one,z,q*occ,q,closed));
        check(cublasDgemmStridedBatched(x.blas.h,CUBLAS_OP_N,CUBLAS_OP_T,q,occ,all,
              &neg,src,q*occ,q,d,occ,0,&one,z,q,q*occ,closed));
      }
      operations+=nt*(4.*panel*closed+5.*panel);
    }
    x.peak=std::max(x.peak,x.pinned+x.scratch.count+(route.bytes()+7)/8);
    if (!x.download("y_density",operations,out,nt*panel)) return false;
    if (x.opt.verify) {
      ResponseNorm norm;
      for (size_t t=0;t<nt;++t) norm.add(x.result.data()+t*panel,targets[t],panel);
      if (!norm.check_response(x.counts["y_density"])) {
        x.ready=false;
        x.reason="verification";
        return false;
      }
    } else {
      for (size_t t=0;t<nt;++t) std::copy_n(x.result.data()+t*panel,panel,targets[t]);
    }
    std::cout << "CAS_RESPONSE_Y tasks=" << tasks.size() << " targets=" << nt
              << " requested=" << (x.opt.ozaki2 ? x.opt.moduli : 0)
              << " int8_calls=" << route.stats.ozaki_calls << " fp64_calls=" << route.stats.fp64_calls
              << " probes=" << route.stats.ozaki_probes << " rejected=" << route.stats.ozaki_rejected << '\n';
    return true;
  } catch (const std::exception&) {
    x.failed();
    return false;
  }
}

} }  // namespace bagel::cas_response
