// SPDX-License-Identifier: GPL-3.0-or-later
// Inside ci_dav::State. Products is free after the independent audit.
// It carries only CSF search directions, never energies or old images.
int saved=0;
bool gauged=false;
size_t stored=0,carried=0,accepted=0,reused=0,discarded=0;

// Q0 is the initial block of the last incremental solve. X is the
// converged Ritz block in the same basis. Retain columns of (I-XX')Q0
// that are well resolved above the stopping noise. All old images die.
void remember(cublasHandle_t blas,int n,int roots,int steps,size_t ndet,double tol) {
  if (roots>qr_limit/2 || steps<4) return;
  const double one=1.,zero=0.,minus=-1.;
  check(cublasDgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,roots,roots,n,&one,
                    vectors.p,n,basis.p,n,&zero,temp.p,roots));
  check(cublasDgemm(blas,CUBLAS_OP_N,CUBLAS_OP_N,n,roots,roots,&minus,
                    vectors.p,n,temp.p,roots,&one,basis.p,n));
  check(cublasDgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,roots,roots,n,&one,
                    basis.p,n,basis.p,n,&zero,temp.p,roots));
  constexpr int width=qr_limit/2;
  double cov[width*width],norm[width]={};
  int col[width];
  temp.download(cov,roots*roots);
  const double noise=std::max(1.e-6,32.*tol*std::sqrt(double(ndet)));
  for (int j=0;j<roots;++j) {
    const double d=cov[j+j*roots];
    // Skip major changes in the subspace, including the first model.
    if (!(d>noise*noise && d<.0625)) continue;
    norm[j]=1./std::sqrt(d);
    // Keep the normalized Gram strictly diagonally dominant.
    bool ok=true;
    for (int k=0;k<saved;++k)
      ok=ok && std::abs(cov[j+col[k]*roots])*norm[j]*norm[col[k]]<1./roots;
    if (ok) col[saved++]=j;
  }
  if (!saved) return;
  active.upload(col,saved);
  inv_norm.upload(norm,roots);
  append<<<dim3((n+255)/256,saved),256>>>(products.p,basis.p,inv_norm.p,active.p,n);
  check(cudaGetLastError());
  stored+=saved;
}

// Check orthogonality against the new, independently transported root
// block. An unexpected change of gauge must not seed a stale direction.
// The usual two passes of CGS2/Cholesky QR still process the entire block.
int restore(cublasHandle_t blas,int n,int roots,int cap,bool split) {
  const int count=saved;
  saved=0;
  const bool transferred=gauged;
  gauged=false;
  if (!count) return 0;
  const int m=roots+count;
  if (!transferred || m>qr_limit || m+roots>cap || (split && m*m>cap*roots)) {
    discarded+=count;
    return 0;
  }
  const double one=1.,zero=0.;
  double overlap[qr_limit*qr_limit];
  check(cublasDgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,roots,count,n,&one,
                    basis.p,n,basis.p+size_t(n)*roots,n,&zero,temp.p,roots));
  temp.download(overlap,roots*count);
  for (int i=0;i<roots*count;++i) {
    if (!(std::abs(overlap[i])<=1.e-7)) {
      discarded+=count;
      return 0;
    }
  }
  ++accepted;
  reused+=count;
  return count;
}
