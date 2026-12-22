// SPDX-License-Identifier: GPL-3.0-or-later
// Last consumer of ResidentCasDF. Reuse both response slabs, then let a
// single slab outlive the DF store. No dependency on AO panel orientation.
__global__ void split_pt2_pairs(const double* full,double* packed,int q,int c,int a,int v) {
  const int k=c+a;
  // VI(Q,r,i), AX(Q,a,x). Never materialize the unused CC and CA blocks
  // in the output slab. Remap whole auxiliary columns with coalesced loads.
  const int col=blockIdx.x;
  const int src=col<c*v ? col/v+k*(k+col%v) : c+(col-c*v)%a+k*((col-c*v)/a);
  for (int b=threadIdx.x;b<q;b+=blockDim.x)
    packed[b+size_t(q)*col]=full[b+size_t(q)*src];
}

Nevpt2Factors finish_nevpt2_df(CasDF& df,int closed,int active,int virt,
                              const double* coeff,double* ax,double* x0,double* y0) {
  auto& d=dynamic_cast<ResidentCasDF&>(df);
  const int n=d.n,q=d.q,k=closed+active,all=k+virt,p=active*active;
  if (closed<0 || closed>d.c || active!=d.a || virt<1 || all>n || !coeff || !ax ||
      size_t(n)*all>d.panel.count || size_t(q)*k>INT_MAX)
    throw runtime_error("Invalid NEVPT2 handoff dimensions");
  const size_t vi=size_t(q)*closed*virt, nax=size_t(q)*active*all;
  const double one=1.,zero=0.;
  d.mods=d.orbital_moduli;
  d.staged_operand=false;
  d.trial.upload(coeff,size_t(n)*k);
  d.transform(k);
  d.panel.upload(coeff,size_t(n)*all);
  // The same [C A] half supplies VI, AI, AA and AV after the *state*
  // semicanonical rotation, including the frozen-space truncation.
  d.dense(false,q*k,all,n,one,d.lx.p,d.panel.p,zero,d.lo.p);
  split_pt2_pairs<<<closed*virt+active*all,256>>>(d.lo.p,d.lx.p,q,closed,active,virt);
  check(cudaGetLastError());
  auto slab=std::make_shared<Buffer<>>();
  std::swap(slab->p,d.lx.p);
  std::swap(slab->count,d.lx.count);
  Nevpt2Factors f;
  f.owner=slab;
  f.bytes=slab->count*sizeof(double);
  f.ax=slab->p+vi;
  if (vi) {
    f.vi=slab->p;
    f.download_vi=[slab,vi](double* host) { slab->download(host,vi); };
    // Fuse the two projections needed by (+0)' across all i,r. A single
    // output of p*c*v doubles fits in the old response slab if p<=q.
    if (x0 && y0) {
      const size_t count=size_t(p)*closed*virt;
      if (count>d.lo.count) throw runtime_error("NEVPT2 projection exceeds response slab");
      const auto aa=f.ax+size_t(q)*closed*active;
      d.dense(true,p,closed*virt,q,one,aa,f.vi,zero,d.lo.p);
      d.lo.download(x0,count);
      d.dense(true,active*closed,active*virt,q,one,f.ax,aa+size_t(q)*p,zero,d.lo.p);
      d.lo.download(y0,count);
    }
  }
  check(cudaMemcpy(ax,f.ax,nax*sizeof(double),cudaMemcpyDeviceToHost));
  device_traffic().d2h+=nax*sizeof(double);
  return f;
}
