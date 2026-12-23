// SPDX-License-Identifier: GPL-3.0-or-later
// Included inside ResidentCasDF. The MO data have the same lifetime as
// pairs(). Keep the orbital rotation in RotFile order (CA, VA, VC).
private:
  Buffer<unsigned char> orbital_storage;
  bool orbital_ready=false;
  bool finish_planned=false, fused_finish=false;
  size_t finish_hits=0;
  size_t orbital_calls=0, orbital_uploads=0, orbital_updates=0;
  size_t allocation_limit=0, fock_projections=0;
  bool orbital_workspace(int v) {
    if (!prepared || !with_q || v<=0 || v>n-o) return false;
    const int d=o+v, aa=a*a;
    const size_t dd=size_t(d)*d, nd=size_t(n)*d, ca=size_t(c)*a, va=size_t(v)*a;
    const size_t nr=ca+va+size_t(v)*c;
    const size_t bytes=(nd+2*dd+size_t(d)*a+2*nr+size_t(d)*a+aa)*sizeof(double);
    if (bytes>orbital_storage.count) {
      if (orbital_storage.p || traffic.live>allocation_limit ||
          bytes>allocation_limit-traffic.live || !try_cache(orbital_storage,bytes)) return false;
    }
    return true;
  }
  void apply_hessian(int v,const double* coeff,const double* cfock,const double* afock,
                     const double* qxr,const double* rotation,double* sigma,bool device) {
    const int d=o+v;
    const size_t dd=size_t(d)*d, nd=size_t(n)*d, ca=size_t(c)*a, va=size_t(v)*a;
    const size_t nr=ca+va+size_t(v)*c;
    auto mo=reinterpret_cast<double*>(orbital_storage.p);
    auto fc=mo+nd, f=fc+dd, vec=f+dd, rot=vec+d*a, dst=rot+nr;
    auto work=dst+nr, sym=work+d*a;
    const auto N=CUBLAS_OP_N,T=CUBLAS_OP_T;
    const double one=1.;
    auto copy=[](double* to,const double* from,size_t len) {
      check(cudaMemcpy(to,from,len*sizeof(double),cudaMemcpyHostToDevice));
      traffic.h2d+=len*sizeof(double);
    };
    // Blocks are column-major views. Explicit leading dimensions also
    // handle a rectangular MO coefficient matrix after AO rank reduction.
    struct Block { double* ptr; int ld; };
    auto gemm=[&](Block z,int m,int cols,int k,double alpha,Block x,Block y,
                  cublasOperation_t tx=CUBLAS_OP_N,cublasOperation_t ty=CUBLAS_OP_N,double beta=1.) {
      check(cublasDgemm(blas.h,tx,ty,m,cols,k,&alpha,x.ptr,x.ld,y.ptr,y.ld,&beta,z.ptr,z.ld));
    };
    Block g{densities.p,a}, fcaa{fc+c*(size_t(d)+1),d}, h{sym,a};
    if (!orbital_ready) {
      copy(mo,coeff,nd);
      copy(fc,cfock,dd);
      copy(f,afock,dd);
      copy(vec,qxr,size_t(d)*a);
      check(cublasDgeam(blas.h,N,N,d,d,&one,fc,d,&one,f,d,f,d));
      gemm(h,a,a,a,1.,g,fcaa,N,N,0.);
      gemm(h,a,a,a,1.,fcaa,g);
      orbital_ready=true;
      ++orbital_uploads;
    }
    const auto begin=Clock::now();
    if (device) {
      rot=const_cast<double*>(rotation);
      dst=sigma;
    } else copy(rot,rotation,nr);
    Block C{mo,n}, A{mo+size_t(c)*n,n}, V{mo+size_t(o)*n,n};
    Block X{rot,c}, Y{rot+ca,v}, Z{rot+ca+va,v};
    Block sc{dst,c}, sa{dst+ca,v}, sv{dst+ca+va,v};
    if (width && n<=4096 && o<=256) {
      cas_trial_columns<<<dim3((n+127)/128,o),128>>>(mo,rot,trial.p,n,c,a,v,
                                                    raw_half.verified ? raw_half.block : 384);
      check(cudaGetLastError());
    } else {
      Block tc{trial.p,n}, ta{trial.p+size_t(n)*c,n};
      gemm(tc,n,c,v,1.,V,Z,N,N,0.);
      gemm(tc,n,c,a,1.,A,X,N,T);
      gemm(ta,n,a,v,1.,V,Y,N,N,0.);
      gemm(ta,n,a,c,-1.,C,X);
    }
    response_device();
    auto standard=[&] {
      // Incorporate the final factor 1/2 in every coefficient.
      Block yc{result.p,n}, ya{result.p+size_t(n)*c,n};
      gemm(sv,v,c,n,8.,V,yc,T,N,0.);
      gemm(sa,v,a,n,8.,V,ya,T,N,0.);
      gemm(sc,c,a,n,8.,yc,A,T,N,0.);
      gemm(sc,c,a,n,-8.,C,ya,T);

      Block qc{vec,d}, qa{vec+c,d}, qv{vec+o,d};
      gemm(sa,v,a,a,-1.,Y,qa,N,T);
      gemm(sa,v,a,a,-1.,Y,qa);
      gemm(sv,v,c,a,-1.,Y,qc,N,T);
      gemm(sa,v,a,c,-1.,Z,qc);
      gemm(sc,c,a,v,-1.,Z,qv,T);
      gemm(sv,v,c,a,-1.,qv,X,N,T);
      gemm(sc,c,a,a,-1.,X,qa,N,T);
      gemm(sc,c,a,a,-1.,X,qa);

      Block fcc{f,d}, faa{f+c*(size_t(d)+1),d}, fvv{f+o*(size_t(d)+1),d};
      Block fva{f+o+size_t(c)*d,d}, fca{f+size_t(c)*d,d}, fvc{f+o,d};
      Block fccc{fc,d}, fcva{fc+o+size_t(c)*d,d}, fcca{fc+size_t(c)*d,d};
      Block fcvc{fc+o,d}, fcvv{fc+o*(size_t(d)+1),d};
      Block tmp{work,d};
      gemm(tmp,v,a,v,1.,fcvv,Y,N,N,0.);
      gemm(sa,v,a,a,2.,tmp,g);
      gemm(sa,v,a,a,-1.,Y,h);
      gemm(sc,c,a,a,4.,X,faa);
      gemm(sc,c,a,v,4.,Z,fva,T);
      gemm(sv,v,c,c,-4.,Z,fcc);
      gemm(sa,v,a,c,-2.,Z,fca);
      gemm(sv,v,c,a,-2.,Y,fca,N,T);
      gemm(sc,c,a,a,-1.,X,h);
      gemm(sv,v,c,v,4.,fvv,Z);
      gemm(sc,c,a,c,-4.,fcc,X);
      gemm(sa,v,a,c,2.,fvc,X);
      gemm(sc,c,a,v,2.,fvc,Y,T);
      gemm(sv,v,c,a,4.,fva,X,N,T);
      gemm(tmp,c,a,c,1.,fccc,X,N,N,0.);
      gemm(sc,c,a,a,2.,tmp,g);
      gemm(tmp,c,a,v,1.,fcvc,Y,T,N,0.);
      gemm(sc,c,a,a,-2.,tmp,g);
      gemm(tmp,v,a,c,1.,fcvc,X,N,N,0.);
      gemm(sa,v,a,a,-2.,tmp,g);
      gemm(tmp,v,a,a,1.,fcva,g,N,N,0.);
      gemm(sv,v,c,a,-1.,tmp,X,N,T);
      gemm(tmp,v,a,a,1.,Y,g,N,N,0.);
      gemm(sv,v,c,a,-1.,tmp,fcca,N,T);
      gemm(tmp,c,a,v,1.,Z,fcva,T,N,0.);
      gemm(sc,c,a,a,-1.,tmp,g);
      gemm(tmp,v,a,c,1.,Z,fcca,N,N,0.);
      gemm(sa,v,a,a,-1.,tmp,g);
    };
    // Neither trial nor the response scratch in lx survives this action.
    auto fused=[&](double* out) {
      orbital::Action op{n,c,a,v,{mo,n},{fc,d},{f,d},{vec,d},{g.ptr,a},{sym,a},
                         {X.ptr,c},{Y.ptr,v},{Z.ptr,v}};
      double *yg=lx.p,*fg=yg+va;
      orbital::intermediates<<<dim3((c+v+3)/4,a),128>>>(op,work,yg,fg);
      orbital::complete<<<(nr+3)/4,128>>>(op,{result.p,n},{work,c+v},{yg,v},{fg,v},out);
      check(cudaGetLastError());
    };
    if (!finish_planned && n<=4096 && o<=256 && 2*va<=lx.count && nr<=trial.count) {
      Timer begin,split,end;
      begin.record();
      standard();
      split.record();
      fused(trial.p);
      end.record();
      vector<double> reference(nr),candidate(nr);
      check(cudaMemcpy(reference.data(),dst,nr*sizeof(double),cudaMemcpyDeviceToHost));
      trial.download(candidate.data(),nr);
      traffic.d2h+=nr*sizeof(double);
      double diff=0.,scale=0.;
      for (size_t j=0;j<nr;++j) {
        double e=candidate[j]-reference[j];
        diff+=e*e;
        scale+=reference[j]*reference[j];
      }
      const auto regular=split.since(begin),combined=end.since(split);
      fused_finish=std::isfinite(scale) && diff<=1.e-22*std::max(1.,scale) &&
                   combined>0 && combined<.99*regular;
      planning_log << "  CUDA_CAS_HESSIAN_FINISH gemm_ms=" << regular
                   << " fused_ms=" << combined << " error=" << std::sqrt(diff)
                   << " selected=" << (fused_finish ? "fused" : "gemm") << '\n';
      finish_planned=true;
    } else if (fused_finish) {
      fused(dst);
      ++finish_hits;
    } else standard();
    if (device) {
      // All HVP kernels use the same stream. Only timed planning events
      // need to be resolved before the next product.
      ++orbital_calls;
      return;
    }
    check(cudaMemcpy(sigma,dst,nr*sizeof(double),cudaMemcpyDeviceToHost));
    traffic.d2h+=nr*sizeof(double);
    finish_response(begin);
    ++orbital_calls;
  }
public:
  bool reserve_hessian(int v) override { return orbital_workspace(v); }
  void device_product(int v,const double* coeff,const double* fc,const double* fa,
                      const double* qxr,const double* rotation,double* image) override {
    const auto product_start=Clock::now();
    apply_hessian(v,coeff,fc,fa,qxr,rotation,image,true);
    // The adaptive cost model samples elapsed HVP time at this boundary.
    check(cudaStreamSynchronize(nullptr));
    finish_response(product_start);
  }
  // Apply exp(K) on the right without an SVD or an n-by-n exponential.
  // Skew singular values occur in pairs, so ||K||_2 <= ||step||_2.
  // Below 1.25 the degree-20 Taylor remainder is below 8e-18.
  bool orbital_update(int v,const double* coeff,const double* step,double norm,double* out) override {
    if (v<=2*o || v>n-o || !(norm>=0. && norm<=1.25)) return false;
    const int d=o+v,r=2*o;
    const size_t nd=size_t(n)*d, vo=size_t(v)*o, oo=size_t(o)*o, rr=4*oo, nr=size_t(n)*r;
    const size_t ca=size_t(c)*a;
    if (o>16384 || nd+vo+ca+oo+4*rr+2*nr>lx.count) return false;
    auto mo=lx.p,b=mo+nd,x=b+vo,gram=x+ca,h=gram+oo,hg=h+rr;
    auto f=hg+rr,g=f+rr,z=g+rr,change=z+nr;
    auto upload=[](double* to,const double* from,size_t len) {
      check(cudaMemcpy(to,from,len*sizeof(double),cudaMemcpyHostToDevice));
      traffic.h2d+=len*sizeof(double);
    };
    upload(mo,coeff,nd);
    upload(x,step,ca);
    upload(b,step+ca+size_t(v)*a,size_t(v)*c);
    upload(b+size_t(v)*c,step+ca,size_t(v)*a);
    const double one=1.,zero=0.;
    const auto N=CUBLAS_OP_N,T=CUBLAS_OP_T;
    check(cublasDgemm(blas.h,T,N,o,o,v,&one,b,v,b,v,&zero,gram,o));
    cas_generator<<<dim3((o+31)/32,(o+7)/8),dim3(32,8)>>>(x,gram,h,hg,c,o);
    check(cudaGetLastError());
    check(cudaMemcpyAsync(f,h,rr*sizeof(double),cudaMemcpyDeviceToDevice));
    // Horner evaluation of exp(K)-I = Z [H + HG H/2 + ...] Z^T.
    for (int k=20;k>=2;--k) {
      const double alpha=1./k;
      check(cudaMemcpyAsync(g,h,rr*sizeof(double),cudaMemcpyDeviceToDevice));
      check(cublasDgemm(blas.h,N,N,r,r,r,&alpha,hg,r,f,r,&one,g,r));
      std::swap(f,g);
    }
    const size_t no=size_t(n)*o;
    check(cudaMemcpyAsync(z,mo,no*sizeof(double),cudaMemcpyDeviceToDevice));
    check(cublasDgemm(blas.h,N,N,n,o,v,&one,mo+no,n,b,v,&zero,z+no,n));
    check(cublasDgemm(blas.h,N,N,n,r,r,&one,z,n,f,r,&zero,change,n));
    check(cublasDaxpy(blas.h,int(no),&one,change,1,mo,1));
    check(cublasDgemm(blas.h,N,T,n,v,o,&one,change+no,n,b,v,&one,mo+no,n));
    lx.download(out,nd);
    ++orbital_updates;
    return true;
  }
  // Between active_fock and diagonal the response workspace is disposable.
  // Return both MO matrices for the exact denominator and other optimizers.
  bool project_focks(int v,const double* coeff,const double* core,const double* active,
                     const double* gamma,const double* qxr,double* fc,double* fa,double* grad,double& rms) override {
    if (v<=0 || v>n-o || prepared || !closed_ready) return false;
    const int d=o+v;
    const size_t nd=size_t(n)*d,nn=size_t(n)*n,dd=size_t(d)*d;
    if (nd+nn>panel.count || nd+2*dd>lx.count) return false;
    auto mo=panel.p,ao=mo+nd,buf=lx.p,cf=buf+nd,af=cf+dd;
    const double one=1.,zero=0.;
    panel.upload(coeff,nd);
    auto project=[&](const double* src,double* dst) {
      check(cudaMemcpy(ao,src,nn*sizeof(double),cudaMemcpyHostToDevice));
      traffic.h2d+=nn*sizeof(double);
      check(cublasDgemm(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,d,n,n,&one,mo,n,ao,n,&zero,buf,d));
      check(cublasDgemm(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,d,d,n,&one,buf,d,mo,n,&zero,dst,d));
    };
    project(core,cf);
    project(active,af);
    densities.upload(gamma,size_t(a)*a);
    trial.upload(qxr,size_t(d)*a);
    const size_t nr=size_t(c)*a+size_t(v)*o;
    cas_gradient<<<(nr+255)/256,256>>>(cf,af,densities.p,trial.p,result.p,c,a,v);
    check(cudaGetLastError());
    check(cudaMemcpy(fc,cf,dd*sizeof(double),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(fa,af,dd*sizeof(double),cudaMemcpyDeviceToHost));
    traffic.d2h+=2*dd*sizeof(double);
    check(cublasDnrm2(blas.h,int(nr),result.p,1,&rms));
    rms/=std::sqrt(double(nr));
    result.download(grad,nr);
    ++fock_projections;
    return true;
  }
  bool hessian(int v,const double* coeff,const double* cfock,const double* afock,
               const double* qxr,const double* rotation,double* sigma) override {
    if (!orbital_workspace(v)) return false;
    apply_hessian(v,coeff,cfock,afock,qxr,rotation,sigma,false);
    return true;
  }
