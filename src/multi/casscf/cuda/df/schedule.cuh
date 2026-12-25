// SPDX-License-Identifier: GPL-3.0-or-later
// Included in ResidentCasDF for packed GEMMul8 panels.
  // Plan for the widest trial. A is immutable for the entire geometry.
  void plan_packed(size_t ci_reserve) {
    if (n>4096 || traffic.live>=ops.limit) return;
    const size_t free=ops.limit-traffic.live;
    if (ci_reserve>=free) return;
    const size_t available=free-ci_reserve;
    size_t extra=size_t(n)*n*sizeof(int)+size_t(n)*q*sizeof(int16_t);
    const double one=1.,zero=0.;
    for (int b=std::min(q,std::max(1,131072/n)); b>0; b/=2) {
      size_t work=0;
      bool ok=true;
      for (int count : {b,q%b}) for (int mods : {setup_moduli,iteration_moduli,gpu::ozaki::Policy::correction}) {
        if (!count) continue;
        int rows=n*count;
        auto sizes=gemmul8::gemm<double>(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,rows,o,n,&one,
            panel.p,n,trial.p,n,&zero,lx.p,rows,mods,true,nullptr,nullptr,nullptr,true,false);
        if (!oz2::encoding_stride(n,rows,mods,size_t(sizes.at(1)))) ok=false;
        work=std::max(work,size_t(sizes.at(0))+256);
      }
      const size_t buffers=extra+size_t(n)*b*o*sizeof(double);
      if (!ok || buffers>available || work>available-buffers) continue;
      width=b;
      vector<int> map(size_t(n)*n);
      for (int i=0;i<n;++i)
        for (int j=0;j<n;++j)
          map[i*n+j]=int(triangle(std::max(i,j)))+std::min(i,j);
      amap.upload(map);
      shifts.resize(size_t(n)*q);
      ops.tmp.resize(size_t(n)*width*o);
      ops.work.resize(work);
      break;
    }
  }
  std::map<std::pair<int,int>,bool> half_native;
#ifdef BAGEL_CAS_ORBITAL_IMMA
  std::map<std::pair<int,int>,oz2::orbital::Kernel> orbital_kernels;
  size_t orbital_hits14=0, orbital_hits18=0;
#endif
  bool index_planned=false, triangle18=false;
#ifdef BAGEL_SOURCE_18
  // The first orbital probe has already established the row scales.
  // Compare two equivalent gathers in dead scratch, including all the
  // residues of each real row and the K padding. Keep cold scaling intact.
  void plan_index(int rows,int pitch,size_t bytes) {
    if (index_planned || 2*bytes+sizeof(int)>ops.work.count) return;
    index_planned=true;
    auto a=ops.work.p, b=a+bytes;
    auto flag=reinterpret_cast<int*>(b+bytes);
    auto run=[&](bool direct) {
      oz2::encode(tri.p,int(m),amap.p,n,rows,pitch,18,direct ? b : a,shifts.p,true,direct);
    };
    Timer start,mid,end;
    run(true);
    start.record(); run(false); mid.record(); run(true); end.record();
    const int pitch4=pitch/4;
    const size_t plane4=oz2::gm::common::padding(rows)*pitch4;
    check(cudaMemsetAsync(flag,0,sizeof(int)));
    oz2::dn18::compare<<<(rows*pitch4+255)/256,256>>>(reinterpret_cast<unsigned*>(a),
        reinterpret_cast<unsigned*>(b),rows,pitch4,int(plane4),flag);
    check(cudaGetLastError());
    int mismatch=0;
    check(cudaMemcpy(&mismatch,flag,sizeof(int),cudaMemcpyDeviceToHost));
    const float mapped=mid.since(start), direct=end.since(mid);
    triangle18=!mismatch && direct>0 && direct<mapped*.99;
    planning_log << "  CUDA_CAS_INDEX rows=" << rows << " pitch=" << pitch
                 << " mapped_ms=" << mapped << " triangle_ms=" << direct
                 << " mismatch=" << mismatch << " selected=" << (triangle18 ? "triangle" : "map") << '\n';
  }
#endif
  void native_aux(int start,int b,int k) {
    const double one=1.,zero=0.;
    int rows=b*n;
    auto slab=reinterpret_cast<double*>(ops.work.p);
    cas_aux_rows<<<rows,256>>>(tri.p+size_t(start)*m,amap.p,slab,n,int(m));
    check(cudaGetLastError());
    check(cublasDgemm(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,rows,k,n,&one,slab,n,
                      trial.p,n,&zero,ops.tmp.p,rows));
  }
  // Compare complete gather+GEMM and encode+GEMMul8 on a few waves
  // of the real matrix. No CPU round-trip or synthetic input data.
  bool prefer_native(int k) {
    auto key=std::make_pair(k,mods);
    auto pos=half_native.find(key);
    if (pos!=half_native.end()) return pos->second;
    bool& use=half_native[key];
    if (size_t(width)*n*n*sizeof(double)>ops.work.count) return false;
    const double one=1.,zero=0.;
    int b=std::min(width,std::max(1,(hw.sm*512+n-1)/n));
    if (hw.fp64>0) b=std::max(1,int(std::min(double(b),hw.fp64*1.e6/(double(n)*n*k))));
    int rows=b*n;
    auto probe=[&](void* work,void* code,bool reuse) {
      return gemmul8::gemm<double>(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,rows,k,n,&one,
          panel.p,n,trial.p,n,&zero,ops.tmp.p,rows,mods,true,work,code,nullptr,true,false,reuse,false);
    };
    auto sizes=probe(nullptr,nullptr,false);
    size_t bytes=(size_t(sizes.at(1))+255)&~size_t(255);
    int pitch=oz2::encoding_stride(n,rows,mods,size_t(sizes.at(1)));
    if (!pitch || size_t(sizes.at(0))+256>ops.work.count) return false;
    auto saved=shifts.p;
    // Prime the immutable row exponents and library handles first.
    oz2::encode(tri.p,int(m),amap.p,n,rows,pitch,mods,ops.work.p,saved,warm);
    probe(ops.work.p+bytes,ops.work.p,true);
#ifdef BAGEL_SOURCE_18
    if (mods==18) plan_index(rows,pitch,bytes);
#endif
    native_aux(0,b,k);
    Timer begin,mid,end;
    begin.record();
    native_aux(0,b,k);
    mid.record();
    oz2::encode(tri.p,int(m),amap.p,n,rows,pitch,mods,ops.work.p,saved,true,triangle18);
    probe(ops.work.p+bytes,ops.work.p,true);
    end.record();
    check(cudaEventSynchronize(end.t));
    use=mid.since(begin)<end.since(mid);
#ifdef BAGEL_CAS_ORBITAL_IMMA
    if ((mods==18 || mods==14) && k<=96 && hw.int8>0) {
      namespace orb=oz2::orbital;
      auto run=mods==18 ? orb::select<18>(n,width,k,ops.work.count)
                        : orb::select<14>(n,width,k,ops.work.count);
      if (run) {
        auto direct=[&] {run(n,b,b,k,tri.p,saved,int(m),ops.work.p,trial.p,lx.p,false);};
        Timer first,last;
        direct();
        first.record();
        direct();
        last.record();
        auto flag=reinterpret_cast<int*>(ops.work.p);
        check(cudaMemsetAsync(flag,0,sizeof(int)));
        orb::compare<<<(rows*k+255)/256,256>>>(ops.tmp.p,lx.p,n,b,k,flag);
        check(cudaGetLastError());
        int mismatch=0;
        check(cudaMemcpy(&mismatch,flag,sizeof(int),cudaMemcpyDeviceToHost));
        const float ms=last.since(first);
        const bool select=!mismatch && ms>0 && ms<.99*std::min(end.since(mid),mid.since(begin));
        if (select) {
          orbital_kernels[key]=run;
          use=false;
        }
        planning_log << "  CUDA_CAS_ORBITAL cols=" << k << " aux=" << b << " library_ms=" << end.since(mid)
                     << " direct_ms=" << ms << " mismatch=" << mismatch
                     << " selected=" << (select ? "direct" : use ? "fp64" : "library") << " mods=" << mods << phase << '\n';
      }
    }
#endif
    planning_log << "  CUDA_CAS_HALF k=" << k << " mods=" << mods << " probe_aux=" << b
              << " native_ms=" << mid.since(begin) << " ozaki_ms=" << end.since(mid)
              << " selected=" << (use ? "fp64" : "ozaki") << phase << std::endl;
    return use;
  }
  void packed(int k) {
#ifdef BAGEL_CAS_ORBITAL_IMMA
    const auto orbital=orbital_kernels.find({k,mods});
    if (warm && orbital!=orbital_kernels.end()) {
      const auto saved=shifts.p;
      for (int j=0;j<q;j+=width) {
        orbital->second(n,q,std::min(width,q-j),k,tri.p+size_t(j)*m,saved+size_t(j)*n,
                   int(m),ops.work.p,trial.p,lx.p+j,j!=0);
        check(cudaGetLastError());
      }
      if (mods==14) ++orbital_hits14;
      else ++orbital_hits18;
      ++halves;
      return;
    }
#endif
    const double one=1.,zero=0.;
    for (int start=0;start<q;start+=width) {
      int b=std::min(q-start,width), rows=b*n;
      auto call=[&](void* work,void* code,bool reuse){
        return gemmul8::gemm<double>(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,rows,k,n,&one,
            panel.p,n,trial.p,n,&zero,ops.tmp.p,rows,mods,true,work,code,nullptr,true,false,reuse,false);
      };
      auto sizes=call(nullptr,nullptr,false);
      size_t bytes=(size_t(sizes.at(1))+255)&~size_t(255);
      int pitch=oz2::encoding_stride(n,rows,mods,size_t(sizes.at(1)));
      if (!pitch || size_t(sizes.at(0))+256>ops.work.count)
        throw runtime_error("Incompatible CASSCF packed encoding workspace");
      auto saved=shifts.p+size_t(start)*n;
      oz2::encode(tri.p+size_t(start)*m,int(m),amap.p,n,rows,pitch,mods,ops.work.p,
                  saved,warm,triangle18);
      check(cudaGetLastError());
      call(ops.work.p+bytes,ops.work.p,true);
      oz2::transpose_blocks<<<dim3((n+31)/32,(b+31)/32,k),dim3(32,8)>>>(ops.tmp.p,lx.p+start,n,q,b);
      check(cudaGetLastError());
    }
    warm=true;
    ++halves;
  }
