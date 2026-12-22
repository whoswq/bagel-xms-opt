// SPDX-License-Identifier: GPL-3.0-or-later
// Included in ResidentCasDF. While the packed Fock is being built it
// uses only the first n*n entries of panel. Protect the incoming tail
// from the previous macro's reduction cache before launching the copy.
private:
  RawHalf raw_half;
  CasDFLease lease;
  size_t core_calls=0;
  double* raw_device() {
    return raw_half.defer ? reinterpret_cast<double*>(raw_half.deferred.p) : lo.p+size_t(q)*c*n;
  }
  // Submit the small orbital upload first. A bulk H2D submitted before
  // it can stall the entire Fock build behind the same copy engine.
  void stage_raw_tail() {
    auto& r=raw_half;
    if (r.pending && r.spill && !r.copying) {
      check(cudaMemcpyAsync(panel.p+size_t(n)*n,r.host,r.spill,cudaMemcpyHostToDevice,r.copy));
      traffic.h2d+=r.spill;
      r.copying=true;
    }
  }
public:
  bool deferred_raw() override {
    auto& r=raw_half;
    // First obtain the independent active-space integral reference.
    // A failed validation still uses the normal, eager MOFile path.
    if (!lease.raw || !r.pending || !r.eri_ready || size_t(q)*a>=size_t(n)*n) return false;
    if (!r.deferred.p) {
      const size_t bytes=size_t(q)*a*n*sizeof(double);
      if (traffic.live>=allocation_limit || bytes>allocation_limit-traffic.live ||
          !try_cache(r.deferred,bytes)) return false;
    }
    r.defer=true;
    return true;
  }
  void materialize_raw(const double* raw) override {
    auto& r=raw_half;
    if (!r.pending_host || r.pending_host!=raw) return;
    check(cudaMemcpy(r.pending_host,r.deferred.p,r.deferred.count,cudaMemcpyDeviceToHost));
    traffic.d2h+=r.deferred.count;
    ++r.materializations;
    // A CPU fallback may modify this buffer after the copy.
    r.pending_host=nullptr;
    r.defer=false;
    r.mirror=nullptr;
  }
  bool begin_raw(const double* raw,int columns,size_t host_bytes) override {
    if (lease.raw) {
      // No fallback to host raw integrals is possible with a device lease.
      auto& r=raw_half;
      if (columns!=a || r.pending) throw runtime_error("Invalid resident raw transform request");
      r.mirror=nullptr;
      r.pending_host=nullptr;
      r.defer=false;
      r.current_closed=false;
      r.pending=true;
      return true;
    }
#ifdef BAGEL_GEMMUL8_PACKED
    auto& r=raw_half;
    if (!width || columns!=a || a>16 || n<128 || n>4096 || r.pending) return false;
    r.mirror=nullptr;
    r.current_closed=false;
    if (!r.planned) {
      r.source=raw;
      r.planned=true;
      // Protect the projection and reduction caches for the inner solve.
      const size_t row=q*sizeof(double);
      const size_t keep=13*size_t(q)*o*(2*n+o);
      // Allow for tile padding, a larger source workspace and two banks
      // of up to 128 AH vectors. Actual allocations have independent guards.
      const size_t margin=2*13*size_t(n)*std::min(q*o,65536)+2*128*size_t(n)*o*sizeof(double);
      const size_t reserve=(keep>panel.count*8 ? keep-panel.count*8 : 0)+margin;
      if (traffic.live+reserve>=ops.limit) return false;
      r.split=std::min(m,(ops.limit-traffic.live-reserve)/row);
      r.spill=(m-r.split)*row;
      if (r.spill>host_bytes || r.spill>(panel.count-size_t(n)*n)*8 || r.split<m/3) return false;
      if (r.spill) {
        if (cudaStreamCreateWithFlags(&r.copy,cudaStreamNonBlocking)!=cudaSuccess ||
            cudaMallocHost(&r.host,r.spill)!=cudaSuccess) {
          cudaGetLastError();
          r.release();
          return false;
        }
      }
      if (!try_cache(r.head,r.split*row)) {
        r.release();
        return false;
      }
      for (int i=0;i<n;++i) {
        const size_t start=triangle(i), len=i+1;
        const size_t count=start<r.split ? std::min(len,r.split-start) : 0;
        auto src=raw+size_t(i)*n*q;
        if (count) check(cudaMemcpy(r.head.p+start*row,src,count*row,cudaMemcpyHostToDevice));
        if (count<len) std::memcpy(r.host+(start+count-r.split)*q,src+count*q,(len-count)*row);
      }
      traffic.h2d+=r.head.count;
    } else if (!r.verified || raw!=r.source) return false;
    r.pending=true;
    return r.verified;
#else
    return false;
#endif
  }

  void finish_raw(const double* x,double* out) override {
    auto& r=raw_half;
    if (!r.pending) return;
    stage_raw_tail();
    r.pending=r.copying=false;
    if (r.copy) check(cudaStreamSynchronize(r.copy));
    const size_t size=size_t(q)*a*n;
    trial.upload(x,size_t(n)*a);
    auto op=a<=4 ? cas_raw_half<4> : a<=8 ? cas_raw_half<8> : cas_raw_half<16>;
    if (lease.raw) {
      // Use the same contraction order as the first host BLAS candidate.
      // Split wide active spaces by output column, never by AO index.
      // store=false must not inherit a previous macro's closed transform.
      const bool keep=r.current_closed && closed_ready && !prepared && !active_ready;
      auto dst=keep ? raw_device() : lx.p;
      for (int first=0;first<a;first+=16) {
        op<<<dim3((q+127)/128,n),128>>>(lease.raw,nullptr,m,trial.p,dst,n,q,a,r.block,first);
        check(cudaGetLastError());
      }
      if (keep) r.mirror=out;
      if (keep && r.defer) {
        r.pending_host=out;
        ++r.deferred_writes;
      } else {
        r.defer=false;
        check(cudaMemcpy(out,dst,size*sizeof(double),cudaMemcpyDeviceToHost));
        traffic.d2h+=size*sizeof(double);
      }
      ++r.hits;
      return;
    }
    const bool verify=!r.verified;
    // Match host BLAS blocking once. On a miss, leave the host product
    // untouched and return both optional allocations to their pools.
    for (int block:{RawHalf::initial_block,256,512,n}) {
      if (!verify && block!=r.block) continue;
      op<<<dim3((q+127)/128,n),128>>>(reinterpret_cast<double*>(r.head.p),panel.p+size_t(n)*n,
                                      r.split,trial.p,lx.p,n,q,a,block,0);
      check(cudaGetLastError());
      if (!verify) {
        lx.download(out,size);
        ++r.hits;
        break;
      }
      // Check in chunks so verification does not need another full DF block.
      vector<double> tmp(std::min(size,size_t(1)<<20));
      size_t done=0;
      while (done<size) {
        const size_t count=std::min(size-done,tmp.size());
        check(cudaMemcpy(tmp.data(),lx.p+done,count*sizeof(double),cudaMemcpyDeviceToHost));
        traffic.d2h+=count*sizeof(double);
        if (std::memcmp(tmp.data(),out+done,count*sizeof(double))) break;
        done+=count;
      }
      if (done==size) {
        r.block=block;
        r.verified=true;
        break;
      }
    }
    if (verify) {
      planning_log << "  CUDA_CAS_RAW resident_bytes=" << r.head.count << " spill_bytes=" << r.spill
                   << " block=" << r.block << " checked=" << size << " match=" << r.verified << '\n';
      if (!r.verified) {
        r.head.clear();
        r.release();
      }
    }
    if (r.verified && r.current_closed && closed_ready && !prepared && !active_ready) {
      // The last a columns of lo are idle between build_fock and stage_active.
      check(cudaMemcpyAsync(lo.p+size_t(q)*c*n,lx.p,size*sizeof(double),cudaMemcpyDeviceToDevice));
      r.mirror=out;
    }
  }

  bool core_energy(int closed,const double* coeff,const double* h,const double* f,double& energy) override {
    const size_t nn=size_t(n)*n;
    if (closed!=c || !closed_ready || prepared || lx.count<3*nn || nn>2147483647) return false;
    // Tr[C C^T (h+F)] needs one density and a dot, not a full matrix product.
    trial.upload(coeff,size_t(n)*c);
    lx.upload(h,nn);
    check(cudaMemcpy(lx.p+nn,f,nn*sizeof(double),cudaMemcpyHostToDevice));
    traffic.h2d+=nn*sizeof(double);
    const double one=1.,zero=0.;
    check(cublasDgeam(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,n,n,&one,lx.p,n,&one,lx.p+nn,n,lx.p,n));
    check(cublasDgemm(blas.h,CUBLAS_OP_N,CUBLAS_OP_T,n,n,c,&one,trial.p,n,trial.p,n,&zero,lx.p+2*nn,n));
    check(cublasDdot(blas.h,int(nn),lx.p,1,lx.p+2*nn,1,&energy));
    traffic.d2h+=sizeof(double);
    ++core_calls;
    return true;
  }

  // Validate the entire compact CI tensor on the first geometry-local
  // product. A failed candidate never overwrites an input or a reference.
  bool active_eri(const double* raw,const double* x,const double* metric,bool transpose,double* out,
                  const double* reference) override {
    auto& r=raw_half;
    const size_t aa=size_t(a)*a,size=size_t(q)*aa,qq=size_t(q)*q;
    if (a>16 || !raw || r.mirror!=raw || !closed_ready || prepared || active_ready ||
        qq>panel.count/(transpose ? 2 : 1) || 2*size+aa*aa>lx.count ||
        (reference ? r.eri_tested : !r.eri_ready)) return false;
    auto op=a<=4 ? cas_raw_half<4,true> : a<=8 ? cas_raw_half<8,true> : cas_raw_half<16,true>;
    trial.upload(x,size_t(n)*a);
    auto second=[&](int block) {
      op<<<dim3((q+127)/128,a),128>>>(raw_device(),nullptr,0,trial.p,lx.p,n,q,a,block,0);
      check(cudaGetLastError());
    };
    if (reference) {
      r.eri_tested=true;
      vector<double> pairs(size);
      // A narrow second transform need not use the same BLAS blocking
      // as the half transform. Never change the first product's order.
      bool tried_full=false;
      for (int block:{r.block,256,512,n}) {
        if (block>=n && tried_full) continue;
        if (block>=n) tried_full=true;
        second(block);
        lx.download(pairs.data(),size);
        if (!std::memcmp(reference,pairs.data(),size*sizeof(double))) {
          r.second_block=block;
          break;
        }
      }
      planning_log << "  CUDA_CAS_SECOND block=" << r.second_block << " checked=" << size
                   << " match=" << bool(r.second_block) << '\n';
      if (!r.second_block) return false;
    } else second(r.second_block);
    const double one=1.,zero=0.;
    if (!lease.metric && !lease.whitened) panel.upload(metric,qq);
    const double* matrix=lease.metric ? lease.metric : panel.p;
    auto white=lx.p+size,eri=white+size;
    if (transpose && !lease.whitened) {
      check(cublasDgeam(blas.h,CUBLAS_OP_T,CUBLAS_OP_T,q,q,&one,matrix,q,&zero,matrix,q,panel.p+qq,q));
      matrix=panel.p+qq;
    }
    auto build=[&](int block,bool balance,int groups,double* target) {
      if (!lease.whitened) {
        cas_raw_metric<<<dim3((q+127)/128,aa),128>>>(matrix,lx.p,white,q,block,balance,groups);
        check(cudaGetLastError());
      }
      const double* factors=lease.whitened ? lx.p : white;
      check(cublasDgemm(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,aa,aa,q,&one,factors,q,factors,q,&zero,eri,aa));
      check(cudaMemcpy(target,eri,aa*aa*sizeof(double),cudaMemcpyDeviceToHost));
      traffic.d2h+=aa*aa*sizeof(double);
    };
    if (!reference) {
      build(r.metric_block,r.metric_balance,r.metric_groups,out);
      ++r.second_hits;
      return true;
    }
    vector<double> tmp(aa*aa);
    double err=0.,rel=0.,scale=0.;
    // A transposed product may use different host BLAS blocking than B*A.
    // Some BLAS paths use fixed panels including a short final block.
    struct Product { int block; bool balance; int groups=1; };
    const Product choices[]={{transpose ? 192 : r.block,true},{384,false},{384,true},{256,true},{512,true},{q,true},
                             {384,true,2},{384,true,4},{384,true,8},{384,true,16}};
    for (auto route:choices) {
      if (route.groups>q) continue;
      build(route.block,route.balance,route.groups,tmp.data());
      double diff=0.,cpu=0.,gpu=0.;
      for (size_t i=0;i<aa*aa;++i) {
        const double d=tmp[i]-out[i];
        diff+=d*d;
        cpu+=out[i]*out[i];
        gpu+=tmp[i]*tmp[i];
      }
      err=std::sqrt(diff);
      scale=std::sqrt(std::max(cpu,gpu));
      // Keep the kernel-selection safety check independent of the
      // fixed-input comparison reported to the benchmark.
      rel=1.e-12*scale;
      if (std::isfinite(err) && std::isfinite(rel) && err<=std::max(1.e-12,rel)) {
        r.eri_ready=true;
        r.metric_block=route.block;
        r.metric_balance=route.balance;
        r.metric_groups=route.groups;
        break;
      }
    }
    planning_log.precision(17);
    planning_log << "  CUDA_CAS_ERI checked=" << aa*aa << " block=" << r.metric_block
                 << " balanced=" << r.metric_balance << " groups=" << r.metric_groups << " norm_error=" << err
                 << " abs_fallback=" << (r.eri_ready && err>rel) << " failed=" << !r.eri_ready
                 << " target=" << 1.e-11*std::max(1.,scale) << '\n';
    return false;
  }

  bool rotate_raw(double* raw,const double* rotation) override {
    auto& r=raw_half;
    if (!raw || r.mirror!=raw || !closed_ready || prepared || active_ready) return false;
    const size_t size=size_t(q)*a*n;
    auto tail=raw_device();
    trial.upload(rotation,size_t(a)*a);
    cas_raw_rotate<<<dim3((q+127)/128,a,n),128>>>(tail,trial.p,lx.p,q,a);
    check(cudaGetLastError());
    if (r.defer) ++r.deferred_writes;
    else lx.download(raw,size);
    check(cudaMemcpyAsync(tail,lx.p,size*sizeof(double),cudaMemcpyDeviceToDevice));
    ++r.rotations;
    return true;
  }
