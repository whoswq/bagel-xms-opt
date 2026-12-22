// SPDX-License-Identifier: GPL-3.0-or-later
// Included in ResidentCasDF.
#ifdef BAGEL_CAS_SOLVER
private:
  micro::State ah;
public:
  bool begin_micro(int v,int count,const double* gradient,const double* denominator) override {
    if (!orbital_workspace(v)) return false;
    const size_t nr=size_t(c)*a+size_t(v)*o;
    if (nr>2147483647 || traffic.live>allocation_limit ||
        !ah.prepare(int(nr),count,allocation_limit-traffic.live,gradient,denominator)) return false;
    return ah.next(blas.h,.001,1.,mods==14);
  }
  void micro_product(int v,const double* coeff,const double* fc,const double* fa,const double* qxr) override {
    const size_t off=size_t(ah.n)*ah.size;
    device_product(v,coeff,fc,fa,qxr,ah.basis+off,ah.sigma+off);
  }
  double micro_residual(double& lambda,double& epsilon,double& stepsize) override {
    return ah.solve(blas.h,lambda,epsilon,stepsize);
  }
  bool next_micro(double shift,double scale) override {
    return ah.next(blas.h,shift,scale,mods==14);
  }
  void end_micro(double* step) override {
    check(cudaMemcpy(step,ah.step,ah.n*sizeof(double),cudaMemcpyDeviceToHost));
    traffic.d2h+=ah.n*sizeof(double);
    planning_log << "  CUDA_CAS_MICRO steps=" << ah.size << " rotations=" << ah.n
                 << " workspace_bytes=" << ah.pool.count << '\n';
  }
#else
  bool begin_micro(int,int,const double*,const double*) override { return false; }
  void micro_product(int,const double*,const double*,const double*,const double*) override { throw runtime_error("No cuSOLVER"); }
  double micro_residual(double&,double&,double&) override { throw runtime_error("No cuSOLVER"); }
  bool next_micro(double,double) override { throw runtime_error("No cuSOLVER"); }
  void end_micro(double*) override { throw runtime_error("No cuSOLVER"); }
#endif
