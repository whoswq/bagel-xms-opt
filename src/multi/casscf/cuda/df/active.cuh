// SPDX-License-Identifier: GPL-3.0-or-later
// Included inside ResidentCasDF. The closed half in lo stays untouched.
private:
  bool staged_operand=false;
  double* active_tail() const { return lo.p+size_t(q)*c*n; }
  bool whiten_active_to(const double* raw, const double* metric, double* dst) {
    const size_t size=size_t(q)*a*n, qq=size_t(q)*q;
    const bool cached=raw && raw_half.mirror==raw && closed_ready && !prepared && !active_ready;
    const size_t offset=(lease.metric || lease.whitened) ? 0 : qq;
    if (offset>panel.count || (!cached && !lease.whitened && size>panel.count-offset)) return false;
#ifdef BAGEL_GEMMUL8
    invalidate_reduction();
#endif
    if (offset) panel.upload(metric,qq);
    const double* matrix=lease.metric ? lease.metric : panel.p;
    double* input=lease.whitened ? dst : panel.p+offset;
    if (cached) {
      input=raw_device();
      ++raw_half.staged;
    } else {
      materialize_raw(raw);
      check(cudaMemcpy(input,raw,size*sizeof(double),cudaMemcpyHostToDevice));
      traffic.h2d+=size*sizeof(double);
    }
    if (lease.whitened) {
      // Without deferral the spectral half already occupies the tail.
      if (input!=dst) check(cudaMemcpyAsync(dst,input,size*sizeof(double),cudaMemcpyDeviceToDevice));
      return true;
    }
    // An eager raw transform can also occupy the tail. Only that case
    // needs scratch. A deferred MOFile keeps its own unmodified raw copy.
    double* out=input==dst ? lx.p : dst;
    const double one=1.,zero=0.;
#ifdef BAGEL_GEMMUL8
    if (ozaki && q<=65536)
      ops.whiten(blas.h,false,q,a*n,matrix,input,out);
    else
#endif
      check(cublasDgemm(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,q,a*n,q,
                          &one,matrix,q,input,q,&zero,out,q));
    if (out!=dst) check(cudaMemcpyAsync(dst,out,size*sizeof(double),cudaMemcpyDeviceToDevice));
    return true;
  }
public:
  bool whiten_active(const double* raw, const double* metric, double* la) override {
    if (!whiten_active_to(raw,metric,lx.p)) return false;
    staged_operand=false;
    if (la) lx.download(la,size_t(q)*a*n);
    return true;
  }

  bool stage_active(const double* raw, const double* metric, const double* active,
                    double* aa) override {
    if (!closed_ready || prepared || size_t(q)*a*a>panel.count ||
        !whiten_active_to(raw,metric,active_tail())) return false;
    raw_half.mirror=nullptr;
    const int qa=q*a;
    trial.upload(active,size_t(n)*a);
    const double one=1.,zero=0.;
    check(cublasDgemm(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,qa,a,n,&one,active_tail(),qa,
                      trial.p,n,&zero,panel.p,qa));
    panel.download(aa,size_t(qa)*a);
    staged_operand=active_ready=true;
    return true;
  }

  void copy_active(double* out) override {
    if (!active_ready) throw runtime_error("Missing CASSCF active half transform");
    const size_t row=size_t(q)*a*sizeof(double);
    check(cudaMemcpy2D(out,row,lo.p+size_t(q)*c*(prepared ? 1 : n),
                       prepared ? size_t(q)*o*sizeof(double) : row,
                       row,n,cudaMemcpyDeviceToHost));
    traffic.d2h+=row*n;
  }

  size_t active_builds=0;
  bool active_fock(const double* gamma,double* aa_g,double* exchange,double* qao,
                   const double* gamma2,const double* coeff,int nmo) override {
    const int qa=q*a;
    const size_t cols=size_t(n)+a, nn=size_t(n)*n;
    auto* factors=&panel;
    auto* out=&tmp;
    if (size_t(qa)*cols>factors->count || size_t(n)*cols>out->count)
      std::swap(factors,out);
    if (size_t(qa)*cols>factors->count || size_t(n)*cols>out->count) return false;
#ifdef BAGEL_GEMMUL8
    invalidate_reduction();
#endif
    const double scale=-.5,zero=0.,one=1.;
    const int aa=a*a;
    if (gamma2 && (!active_ready || !coeff || nmo<=0 || nmo>n || size_t(q)>result.count ||
        size_t(n)*nmo>lx.count || m>factors->count)) return false;
    trial.upload(gamma,aa);
    double* ag=factors->p+size_t(qa)*n;
    const size_t bytes=size_t(q)*aa*sizeof(double);
    if (gamma2) {
      // panel still holds L_AA. Its rows do not overlap ag, even when
      // factors aliases panel. Generate both sources before overwriting it.
      densities.upload(gamma2,size_t(aa)*aa);
      check(cublasDgemm(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,q,aa,aa,&one,panel.p,q,
                        densities.p,aa,&zero,ag,q));
      check(cublasDgemv(blas.h,CUBLAS_OP_N,q,aa,&one,panel.p,q,trial.p,1,&zero,result.p,1));
      check(cudaMemcpy(aa_g,ag,bytes,cudaMemcpyDeviceToHost));
      traffic.d2h+=bytes;
    } else {
      check(cudaMemcpy(ag,aa_g,bytes,cudaMemcpyHostToDevice));
      traffic.h2d+=bytes;
    }
    // One q-by-a block per AO. Form two right hand sides contiguously
    // so the large LA operand is read and encoded once for K and Q.
    const double* h=staged_operand && active_ready && !prepared ? active_tail() : lx.p;
    check(cublasDgemmStridedBatched(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,q,a,a,
        &scale,h,q,qa,trial.p,a,0,&zero,factors->p,q,qa,n));
    dense(true,n,n+a,qa,1.,h,factors->p,0.,out->p);
    if (gamma2) {
      dense(!width,int(m),1,q,one,tri.p,result.p,zero,factors->p);
      cas_finish_active<<<dim3((n+31)/32,(n+7)/8),dim3(32,8)>>>(factors->p,out->p,n);
      check(cudaGetLastError());
      lx.upload(coeff,size_t(n)*nmo);
      check(cublasDgemm(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,nmo,a,n,&one,lx.p,n,out->p+nn,n,
                        &zero,trial.p,nmo));
      out->download(exchange,nn);
      trial.download(qao,size_t(nmo)*a);
      ++active_builds;
      return true;
    }
    out->download(exchange,nn);
    check(cudaMemcpy(qao,out->p+nn,size_t(n)*a*sizeof(double),cudaMemcpyDeviceToHost));
    traffic.d2h+=size_t(n)*a*sizeof(double);
    return true;
  }

  bool active_grams(const double* la, const double* closed, const double* virt,
                    int nv, double* ac, double* mcaa, double* g_av) override {
    pending_ac=false;
    if (nv<=0 || nv>n-o) return false;
    const int qa=q*a, aa=a*a, cols=c+nv;
    const size_t aux_size=std::max(size_t(n)*cols,size_t(aa)*c);
    auto* proj=&panel;
    auto* aux=&tmp;
    if (size_t(qa)*cols>proj->count || aux_size>aux->count) std::swap(proj,aux);
    if (size_t(qa)*cols>proj->count || aux_size>aux->count || size_t(aa)*cols>lx.count)
      return false;
#ifdef BAGEL_GEMMUL8
    invalidate_reduction();
#endif
    const double one=1.,zero=0.;
    if (!la && (!active_ready || prepared)) throw runtime_error("Missing compact active half");
    if (la) lx.upload(la,size_t(qa)*n);
    const double* h=la ? lx.p : active_tail();
    aux->upload(closed,size_t(n)*c);
    check(cudaMemcpy(aux->p+size_t(n)*c,virt,size_t(n)*nv*sizeof(double),cudaMemcpyHostToDevice));
    traffic.h2d+=size_t(n)*nv*sizeof(double);
    // Only AV contributes exclusively to the diagonal. Keep AC and
    // both Gram reductions at their original precision. A host LA
    // occupies lx, so that layout cannot lend the trial slab here.
    const bool mixed=!la && single_virtual(qa,nv);
    dense(false,qa,mixed ? c : cols,n,one,h,aux->p,zero,proj->p);
    if (mixed) {
      auto av=virtual_projection(qa,nv,h,aux->p+size_t(n)*c);
      trial32::cast(av,proj->p+size_t(qa)*c,qa*nv);
      ++single_va;
    }
    // Recycle the trial slab for a batch of a-by-a Grams. The large AV
    // tensor stays on the device. Only AC is reused in later Hessian calls.
    check(cublasDgemmStridedBatched(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,a,a,q,
        &one,proj->p,q,qa,proj->p,q,qa,&zero,lx.p,a,aa,cols));
    check(cublasDgeam(blas.h,CUBLAS_OP_T,CUBLAS_OP_T,c,aa,&one,lx.p,aa,&zero,lx.p,aa,aux->p,c));
    aux->download(mcaa,size_t(aa)*c);
    check(cudaMemcpy(g_av,lx.p+size_t(aa)*c,size_t(aa)*nv*sizeof(double),cudaMemcpyDeviceToHost));
    traffic.d2h+=size_t(aa)*nv*sizeof(double);
    if (ac) proj->download(ac,size_t(qa)*c);
    else if (pending_ca) {
      // Keep AC independent of CA. The two projections need not be
      // numerical transposes, even when the AO integrals are symmetric.
      check(cudaMemcpyAsync(rhs.p+size_t(q)*c*o,proj->p,size_t(qa)*c*sizeof(double),
                            cudaMemcpyDeviceToDevice));
      pending_ac=true;
    }
    return true;
  }
