// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/grad/z_gram.cuh>

namespace bagel { namespace cas_response {
// Z orbital response. Keep P[E,N,O,B] entirely on the device between
// P_{e u i b} = sum_j F_{e j i} Z_{u j b} and 2 D^T P + buf.
bool orbital_df(int e, int n, int o, int batch, const double* fdj, const double* df,
                const double* ocz, double* buf) {
  if (!enabled() || e<=0 || n<=0 || o<=0 || batch<=0 || e>INT_MAX/n ||
      e>INT_MAX/o || o>INT_MAX/batch) return false;
  const int en=e*n, ob=o*batch;
  const double flops = 2.*en*ob*(double(n)+o);
  Context& x = *session;
  if (flops < x.opt.min_flops) return false;
  size_t nf=x.transient(fdj,e*o,o,e*o), nd=x.transient(df,en,n,en);
  const size_t nz=size_t(n)*ob, np=size_t(en)*ob;
  auto reference = [&](double* out) {
    vector<double> tmp(np);
    for (int b=0; b<batch; ++b)
      for (int i=0; i<o; ++i)
        host('N','T',e,n,o,1.,fdj+size_t(e)*o*i,e,ocz+size_t(n)*o*b,n,0.,
             tmp.data()+size_t(en)*(i+o*b),e);
    host('T','N',n,ob,en,2.,df,en,tmp.data(),en,1.,out,n);
  };
  if (x.opt.ozaki2 && batch<=65535) {
    try {
      if (!x.z) x.z.reset(new ZOperator);
      if (x.z->build(x,x.owner(fdj,size_t(e)*o*o),x.owner(df,size_t(en)*n),e,n,o,fdj,df,nz)
          && x.reserve(2*nz)) {
        double* z=x.scratch.p;
        double* g=z+nz;
        x.upload(g,ocz,nz);
        transpose_z_trials<<<dim3((n+31)/32,(o+31)/32,batch),dim3(32,8),0,cudaStreamPerThread>>>(
            n,o,g,z);
        check(cudaGetLastError());
        x.upload(g,buf,nz);
        const unsigned width = batch%2 ? 1 : 2;
        const dim3 grid(n*o,batch/width);
        if (width==2)
          apply_z_pairs<2><<<grid,128,0,cudaStreamPerThread>>>(n,o,x.z->matrix.p,z,g);
        else
          apply_z_pairs<1><<<grid,128,0,cudaStreamPerThread>>>(n,o,x.z->matrix.p,z,g);
        check(cudaGetLastError());
        // Independently validate both kernel widths for this operator.
        if (!x.finish("z_pairs",2.*n*o*n*ob,g,buf,n,ob,n,1.,reference,
                      !(x.z->checked_widths & width))) return false;
        x.z->checked_widths |= width;
        return true;
      }
    } catch (const std::exception&) {
      x.failed();
      return false;
    }
  }
  const size_t fixed=nf+2*nz, room=x.cap-x.pinned;
  // P and D have the same leading dimension. Keep a whole D whenever
  // possible and narrow the trial batch first. Only then stream AO columns.
  if (fixed>=room || (room-fixed)/en < (nd ? 2u : 1u)) { ++x.misses; return false; }
  const size_t panels=(room-fixed)/en;
  const bool stream=nd && panels<=size_t(n);
  const int width=std::min<size_t>(ob,panels-(stream ? 1 : nd/en));
  const int columns=stream ? std::min<size_t>(n,panels-width) : n;
  try {
    x.promote(fdj,nf);
    if (!stream) x.promote(df,nd);
    const size_t slab=stream ? size_t(en)*columns : nd;
    if (!x.reserve(nf+slab+2*nz+size_t(en)*width)) return false;
    double* s=x.scratch.p;
    int lf=e*o, ld=en;
    const double* f=x.input(fdj,e*o,o,lf,s);
    const double* d=stream ? s+nf : x.input(df,en,n,ld,s+nf);
    double* z=s+nf+slab;
    double* g=z+nz;
    double* p=g+nz;
    x.upload(z,ocz,nz);
    x.upload(g,buf,nz);
    const double one=1., two=2., zero=0.;
    for (int start=0; start<ob;) {
      const int count=std::min(width,ob-start);
      // Each batch shares the same F but different Z. Split only the
      // occupied columns at a batch boundary, leaving Q unpartitioned.
      for (int local=0; local<count;) {
        const int i=(start+local)%o, b=(start+local)/o;
        const int take=std::min(o-i,count-local);
        check(cublasDgemmStridedBatched(x.blas.h,CUBLAS_OP_N,CUBLAS_OP_T,e,n,o,&one,
                f+size_t(i)*e*o,e,e*o,z+size_t(n)*o*b,n,0,&zero,p+size_t(en)*local,e,en,take));
        local+=take;
      }
      for (int col=0;col<n;) {
        const int size=std::min(columns,n-col);
        if (stream) x.upload(s+nf,df+size_t(en)*col,size_t(en)*size);
        check(cublasDgemm(x.blas.h,CUBLAS_OP_T,CUBLAS_OP_N,size,count,en,&two,d,en,p,en,&one,
                           g+size_t(n)*start+col,n));
        ++x.df_panels;
        col+=size;
      }
      start+=count;
    }
    return x.finish("orbital_df",flops,g,buf,n,ob,n,1.,reference);
  } catch (const std::exception&) {
    x.failed();
    return false;
  }
}

namespace {
// The density kernel has consumed Fz. Its old slot can now hold split-K
// partials for the long, narrow product 2 H^T T and one probe result.
// No new allocation competes with a streamed CI generator or its scratch.
void fullz_back(Context& x,int rows,int n,int o,const double* h,const double* t,
                double* f,double* z,bool probe_room) {
  const double zero=0.,two=2.;
  const auto library=[&] {
    check(cublasDgemm(x.blas.h,CUBLAS_OP_T,CUBLAS_OP_N,n,o,rows,&two,h,rows,t,rows,&zero,z,n));
  };
  // The common partial kernel uses signed offsets in each input panel.
  if (rows<4096 || n<8 || o<8 || rows>INT_MAX/std::max(n,o) ||
      rows/n<3 || 2.*rows*n*o<5.e8) return library();

  const ZGram shape{rows,n,o,1};
  auto& plan=x.fullz;
  const bool trial=plan.rows!=rows || plan.basis!=n || plan.occ!=o;
  if (trial) {
    // Probe only when the usual slice download can also hold both images.
    if (!probe_room) return library();
    plan={rows,n,o,shape.choose(x,size_t(rows)*o)};
  }
  if (!plan.splits) return library();
  const auto split=[&](double* dst) {
    shape.multiply(plan.splits,h,t,f,dst);
    check(cublasDscal(x.blas.h,n*o,&two,dst,1));
  };
  if (!trial) return split(z);
  if (!shape.probe(x,ZGram::Audit::OccupiedColumns,plan.splits,f,z,library,split)) plan.splits=0;
}

// F = halfj * (CZ)_occ. The active columns of F + F^T are sufficient for
// both the density contraction and the induced CI Hamiltonian. Keep the
// closed trace separate and avoid writing a full symmetrized copy.
__global__ void fullz_active(int e, int c, int a, const double* f, double* aa, double* ca,
                             double* tr) {
  const size_t idx = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  const int o = c+a;
  if (idx >= size_t(e)*o*a) return;
  const int q = idx%e, i = (idx/e)%o, j = idx/(size_t(e)*o);
  const double value = f[q+size_t(e)*(i+size_t(o)*(c+j))]
                     + f[q+size_t(e)*(c+j+size_t(o)*i)];
  if (i < c) ca[q+size_t(e)*(i+size_t(c)*j)] = value;
  else aa[q+size_t(e)*(i-c+size_t(a)*j)] = value;
  if (idx < e) {
    double sum = 0.;
    for (int k=0; k<c; ++k) sum += 2.*f[q+size_t(e)*(o+1)*k];
    tr[q] = sum;
  }
}

// Reconstruct the four sectors of the same spin-summed action as
// DFBlock::apply_2RDM. For natural orbitals only the diagonal of D1
// enters the exchange and active Coulomb terms, but not the active trace.
__global__ void fullz_density(int e, int c, int a, bool natural, const double* f,
                              const double* tr, const double* active_trace, const double* daa,
                              const double* dca, const double* d1, double* t) {
  const size_t idx = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  const int o = c+a;
  if (idx >= size_t(e)*o*o) return;
  const int q = idx%e, i = (idx/e)%o, j = idx/(size_t(e)*o);
  if (i<c && j<c) {
    double v = -2.*(f[idx]+f[q+size_t(e)*(j+size_t(o)*i)]);
    if (i==j) v += 4.*tr[q]+2.*active_trace[q];
    t[idx] = v;
  } else if (i>=c && j>=c) {
    const int k = (i-c)+a*(j-c);
    double v = daa[q+size_t(e)*k];
    if (!natural || i==j) v += 2.*d1[k]*tr[q];
    t[idx] = v;
  } else {
    const int k = i<c ? i : j, m = (i<c ? j : i)-c;
    const double v = dca[q+size_t(e)*(k+size_t(c)*m)];
    t[idx] = natural ? -d1[m+a*m]*v : v;
  }
}
}  // namespace

bool orbital_fullz(int e, int n, int c, int a, bool natural,
                   const double* halfj, const double* ocz, const double* rdm1, const double* rdm2,
                   double* image, double* aa, double* tr, double* ca, const FullZCheck& reference) {
  if (!enabled() || e<=0 || n<=0 || c<0 || a<=0 || c>INT_MAX-a || a>INT_MAX/a ||
      e>INT_MAX/(c+a) || (aa && c && (!tr || !ca))) return false;
  const int o=c+a, rows=e*o, a2=a*a;
  if (!eligible(rows,o,n)) return false;
  Context& x=*session;
  size_t nh=x.transient(halfj,rows,n,rows), n1=x.transient(rdm1,a,a,a);
  size_t n2=x.transient(rdm2,a2,a2,a2);
  const size_t nz=size_t(n)*o, nf=size_t(rows)*o;
  const size_t naa=size_t(e)*a2, nca=size_t(e)*c*a;
  if (std::max({nh,n1,n2,nz,nf})>x.cap) { ++x.misses; return false; }
  try {
    const size_t fixed=nz+2*nf+2*naa+(natural?1:2)*nca+2*size_t(e);
    if (nh+n1+n2+fixed<=x.cap-x.pinned) {
      x.promote(halfj,nh);
      x.promote(rdm1,n1);
      x.promote(rdm2,n2);
    }
    if (!x.reserve(nh+n1+n2+fixed)) return false;
    double* s=x.scratch.p;
    int lh=rows, l1=a, l2=a2;
    const double* h=x.input(halfj,rows,n,lh,s);
    const double* d1=x.input(rdm1,a,a,l1,s+nh);
    const double* d2=x.input(rdm2,a2,a2,l2,s+nh+n1);
    double* z=s+nh+n1+n2;
    // Arrange the orbital image and all requested CI slices contiguously.
    double* faa=z+nz;
    double* fca=faa+naa;
    double* trace=fca+nca;
    double* active=trace+e;
    double* f=active+e;
    double* t=f+nf;
    double* daa=t+nf;
    double* dca=natural ? fca : daa+naa;
    const double zero=0., one=1., minus=-1.;
    x.upload(z,ocz,nz);
    check(cublasDgemm(x.blas.h,CUBLAS_OP_N,CUBLAS_OP_N,rows,o,n,&one,h,lh,z,n,&zero,f,rows));
    fullz_active<<<(naa+nca+255)/256,256,0,cudaStreamPerThread>>>(e,c,a,f,faa,fca,trace);
    check(cudaGetLastError());
    check(cublasDgemm(x.blas.h,CUBLAS_OP_N,CUBLAS_OP_N,e,a2,a2,&one,faa,e,d2,l2,&zero,daa,e));
    if (c) {
      check(cublasDgemv(x.blas.h,CUBLAS_OP_N,e,a2,&one,faa,e,d1,1,&zero,active,1));
      if (!natural)
        check(cublasDgemm(x.blas.h,CUBLAS_OP_N,CUBLAS_OP_T,e*c,a,a,&minus,fca,e*c,d1,l1,&zero,dca,e*c));
    }
    fullz_density<<<(nf+255)/256,256,0,cudaStreamPerThread>>>(e,c,a,natural,f,trace,active,daa,dca,d1,t);
    check(cudaGetLastError());
    // The trial is no longer needed. Reuse its space for the orbital image.
    fullz_back(x,rows,n,o,h,t,f,z,aa && nz<=naa+nca);

    const double flops = 4.*rows*o*n + 2.*e*a2*a2 + (c ? 2.*e*a2*(natural?1.:1.+c) : 0.);
    if (aa && !x.opt.verify) {
      // One download and synchronization for every slice of this trial.
      if (!x.download("z_fullz_density",flops,z,nz+naa+nca+(c ? e : 0))) return false;
      const double* out=x.result.data();
      std::copy_n(out,nz,image);
      std::copy_n(out+nz,naa,aa);
      if (c) {
        std::copy_n(out+nz+naa,nca,ca);
        std::copy_n(out+nz+naa+nca,e,tr);
      }
      return true;
    }
    vector<double> ref_aa,ref_ca,ref_tr;
    if (!x.finish("z_fullz_density",flops,z,image,n,o,n,0.,[&](double* dst) {
          if (aa) {
            ref_aa.resize(naa);
            ref_ca.resize(nca);
            if (c) ref_tr.resize(e);
          }
          reference(dst,ref_aa.data(),ref_tr.data(),ref_ca.data());
        })) return false;
    if (!aa) return true;
    // Check each distinct output, so a large orbital norm cannot hide a
    // defective trace or an off-diagonal density block.
    auto copy_ref = [](const vector<double>& src, double* dst) {
      std::copy(src.begin(),src.end(),dst);
    };
    return x.finish("z_fullz_aa",naa,faa,aa,e,a2,e,0.,[&](double* dst){ copy_ref(ref_aa,dst); }) &&
        (!c || (x.finish("z_fullz_tr",2.*c*e,trace,tr,e,1,e,0.,[&](double* dst){ copy_ref(ref_tr,dst); }) &&
                x.finish("z_fullz_ca",nca,fca,ca,e*c,a,e*c,0.,[&](double* dst){ copy_ref(ref_ca,dst); })));
  } catch (const std::exception&) {
    x.failed();
    return false;
  }
}

} }  // namespace bagel::cas_response
