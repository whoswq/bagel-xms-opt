// SPDX-License-Identifier: GPL-3.0-or-later
// Included inside ResidentCasDF. Apply the projected Hessian to an orbital trial.
  void response_device() {
    const double one = 1., zero = 0., k = -.25;
    int qo = q*o;
#ifdef BAGEL_GEMMUL8
    // Keep space for a pair of AH banks and the deferred raw transform.
    // The first response can precede both allocations.
    const size_t available=ops.limit>traffic.live ? ops.limit-traffic.live : 0;
    const size_t reserve=2*128*size_t(n)*o*sizeof(double)+
        (lease.raw && !raw_half.deferred.p ? size_t(n)*a*q*sizeof(double) : 0);
    plan_reduction(available>reserve ? available-reserve : 0);
#endif
    const bool observe=steps%8==1;
    if (observe && !telemetry) telemetry.reset(new Timer[6]);
    auto measure=[&](int stage) { if (observe) telemetry[stage].record(); };
    measure(0);
    // Term 2: (L T)^T [2 CC, CA gamma; gamma AC, -AA_G].
#ifdef BAGEL_GEMMUL8
    if (pair_response()) measure(1);
    else
#endif
    {
      transform(o);
      measure(1);
      dense(true,n,o,qo,k,lx.p,rhs.p,zero,result.p);
    }
    measure(2);
    // Term 1: L_O^T swap(L_O T). X is now available for the two views.
    double* p=projection();
    double* s=permutation();
    direct_cc=false;
    dense(false,qo,o,n,one,lo.p,trial.p,zero,p);
    measure(3);
    swap_trial();
    measure(4);
    dense(true,n,o,qo,k,lo.p,s,one,result.p);
    measure(5);
    mods=orbital_moduli;
  }
  void swap_trial() {
    const double one=1.,zero=0.;
    double* p=projection();
    double* s=permutation();
    // The term-2 half transform is dead. Recycle it for dbG and traces.
    const int aa=a*a;
    const double* g=with_q ? densities.p : nullptr;
    auto rho=lx.p+size_t(q)*aa;
    if (with_q) {
      cas_active_db<<<dim3(a,a),256>>>(p,s,q,c,a);
      check(cublasDgemm(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,q,aa,aa,&one,
                        s,q,densities.p+aa,aa,&zero,lx.p,q));
    }
    cas_trace<<<(q+127)/128,128>>>(p,rho,q,c,o,g);
    cas_swap<<<dim3(o,o),256>>>(p,rho,s,q,c,o,g,lx.p,direct_cc);
    check(cudaGetLastError());
  }
  void finish_response(Clock::time_point begin) {
    const bool observe=steps%8==1;
    if (observe) {
      for (int i=0;i<5;++i) stage_ms[i]+=telemetry[i+1].since(telemetry[i]);
#ifdef BAGEL_GEMMUL8
      // Sample an ordinary warm trial in this phase only. Cached actions
      // must not dilute the estimated cost of the original contraction.
      if (!pair_plan.checked && pair_plan.trials>1 && !pair_plan.direct_ms)
        pair_plan.direct_ms=telemetry[2].since(telemetry[0]);
#endif
      ++samples;
    }
    (steps ? warm_ms : first_ms)+=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
    ++steps;
  }
