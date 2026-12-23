// SPDX-License-Identifier: GPL-3.0-or-later
// Host-facing, job-scoped FP64 contractions for analytic CAS response.
#define BAGEL_CUDA 1
#include <src/util/math/cas_response.h>
#include <src/grad/cas_shells.h>
#include <src/grad/y_density.h>
#include <src/grad/z_operator.cuh>
#include <src/util/cuda/runtime.cuh>
#include <src/util/cuda/resources.h>
#include <climits>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>

extern "C" void dgemm_(const char*, const char*, const int*, const int*, const int*,
                       const double*, const double*, const int*, const double*, const int*,
                       const double*, double*, const int*);

namespace bagel { namespace cas_response {
namespace {
using gpu::Buffer;
using gpu::check;
using std::size_t;
using std::vector;

struct Count {
  size_t calls = 0, checked = 0, failed = 0, absolute = 0;
  double flops = 0., max_error = 0.;
};

struct ReadOnly {
  const double* host = nullptr;
  size_t size = 0;
  Buffer<> device;
  bool fresh = false;
};

void host(char ta, char tb, int m, int n, int k, double alpha, const double* a,
          int lda, const double* b, int ldb, double beta, double* c, int ldc) {
  dgemm_(&ta, &tb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
}

struct Context {
  Options opt;
  int previous = -1;
  bool ready = false;
  const char* reason = "unavailable";
  gpu::Blas blas;
  Buffer<> scratch;
  std::unique_ptr<ZOperator> z;
  std::map<const Immutable*, ReadOnly> fixed;
  std::map<std::string, Count> counts;
  size_t cap = 0, pinned = 0, peak = 0;
  size_t reused = 0, h2d = 0, d2h = 0, misses = 0, errors = 0;
  size_t df_panels = 0, output_syncs = 0;
  vector<double> result, reference;

  const Immutable* owner(const double* p, size_t count) const {
    for (const auto& entry : fixed)
      if (entry.second.host==p && entry.second.size==count) return entry.first;
    return nullptr;
  }

  explicit Context(const Options& o) : opt(o) {
    try {
      check(cudaGetDevice(&previous));
      check(cudaSetDevice(o.device));
      check(cublasCreate(&blas.h));
      check(cublasSetStream(blas.h, cudaStreamPerThread));
      size_t free, total;
      check(cudaMemGetInfo(&free, &total));
      cap = gpu::MemoryBudget{free,total}.available(o.fraction) / sizeof(double);
      ready = true;
      reason = "ok";
    } catch (const std::runtime_error&) {
      cudaGetLastError();
      if (blas.h) { cublasDestroy(blas.h); blas.h=nullptr; }
      if (previous >= 0) cudaSetDevice(previous);
    }
  }

  bool reserve(size_t need) {
    check(cudaSetDevice(opt.device));
    if (need > cap - pinned) {
      ++misses;
      return false;
    }
    scratch.resize(need);
    peak = std::max(peak, pinned + scratch.count);
    return true;
  }

  void upload(double* dst, const double* src, size_t n) {
    check(cudaMemcpyAsync(dst, src, n*sizeof(double), cudaMemcpyHostToDevice, cudaStreamPerThread));
    h2d += n;
  }

  // Promote a full contiguous registered operand before sizing scratch.
  // Waiting until input() would require a second, unused transient copy.
  // Invocations are synchronous, so stale scratch may be retired here.
  void promote(const double* src, size_t& words) {
    if (!words || words > cap-pinned) return;
    for (auto& entry : fixed) {
      auto& x=entry.second;
      if (x.host!=src || x.size!=words) continue;
      if (!x.device.p) {
        check(cudaSetDevice(opt.device));
        if (scratch.count>cap-pinned-words) scratch.clear();
        x.device.resize(words);
        pinned+=words;
        peak=std::max(peak,pinned+scratch.count);
        upload(x.device.p,src,words);
        // First input() consumes this upload, so it is not a reuse yet.
        x.fresh=true;
      }
      words=0;
      return;
    }
  }

  // An immutable input may be a submatrix of a registered allocation.
  // The fallback packs strided BLAS operands, never reading tail padding.
  const double* input(const double* src, int rows, int cols, int& ld, double* tmp) {
    const size_t span = size_t(cols-1)*ld + rows;
    for (auto& item : fixed) {
      auto& x = item.second;
      const auto address = reinterpret_cast<uintptr_t>(src);
      const auto start = reinterpret_cast<uintptr_t>(x.host);
      if (address < start || span > x.size) continue;
      const auto offset = (address-start)/sizeof(double);
      if (offset > x.size-span) continue;
      if (!x.device.p) {
        if (x.size > cap-pinned-scratch.count) continue;
        x.device.resize(x.size);
        pinned += x.size;
        peak = std::max(peak, pinned+scratch.count);
        upload(x.device.p, x.host, x.size);
      } else if (!x.fresh) {
        reused += size_t(rows)*cols;
      }
      x.fresh=false;
      return x.device.p + offset;
    }
    if (rows == ld || cols == 1) {
      upload(tmp, src, size_t(rows)*cols);
    } else {
      check(cudaMemcpy2DAsync(tmp, size_t(rows)*8, src, size_t(ld)*8, size_t(rows)*8,
                              cols, cudaMemcpyHostToDevice, cudaStreamPerThread));
      h2d += size_t(rows)*cols;
    }
    ld = rows;
    return tmp;
  }

  // Do not reserve a second copy for already resident inputs.
  size_t transient(const double* src, int rows, int cols, int ld) const {
    const size_t span = size_t(cols-1)*ld + rows;
    for (const auto& item : fixed) {
      const auto& x = item.second;
      if (!x.device.p || span > x.size) continue;
      const auto a = reinterpret_cast<uintptr_t>(src), b = reinterpret_cast<uintptr_t>(x.host);
      if (a >= b && (a-b)/sizeof(double) <= x.size-span) return 0;
    }
    return size_t(rows)*cols;
  }

  void initial(const double* c, int m, int n, int ldc, double beta, double* dst) {
    if (beta == 0.) return;
    if (ldc == m) upload(dst, c, size_t(m)*n);
    else {
      check(cudaMemcpy2DAsync(dst, size_t(m)*8, c, size_t(ldc)*8, size_t(m)*8, n,
                              cudaMemcpyHostToDevice, cudaStreamPerThread));
      h2d += size_t(m)*n;
    }
  }

  bool download(const char* stage, double flops, const double* d, size_t count) {
    result.resize(count);
    check(cudaMemcpyAsync(result.data(), d, count*8, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    check(cudaStreamSynchronize(cudaStreamPerThread));
    ++output_syncs;
    d2h += count;
    Count& stats = counts[stage];
    stats.flops += flops;
    ++stats.calls;
    if (!std::all_of(result.begin(), result.end(), [](double v) { return std::isfinite(v); })) {
      ++stats.failed;
      ready = false;
      reason = "nonfinite";
      return false;
    }
    return true;
  }

  // Never overwrite a host accumulator until the entire operation completed.
  // This also makes an interrupted beta!=0 operation safe to retry on CPU.
  template<class Compute>
  bool finish(const char* stage, double flops, double* d, double* c, int m, int n,
              int ldc, double beta, Compute compute, bool check_first=false) {
    const size_t count = size_t(m)*n;
    if (!download(stage,flops,d,count)) return false;
    if (opt.verify || check_first) {
      Count& stats = counts[stage];
      reference.resize(count);
      if (beta != 0.) {
        for (int j=0; j<n; ++j)
          std::copy_n(c+size_t(j)*ldc, m, reference.data()+size_t(j)*m);
      }
      compute(reference.data());
      long double aa=0., bb=0., dd=0.;
      for (size_t i=0; i<count; ++i) {
        const long double a=result[i], b=reference[i];
        aa += a*a;
        bb += b*b;
        dd += (a-b)*(a-b);
      }
      ++stats.checked;
      const double diff = std::sqrt(dd);
      const double rel = 1.e-12*std::sqrt(std::max(aa,bb));
      stats.max_error = std::max(stats.max_error, diff);
      if (!std::isfinite(diff) || !std::isfinite(rel) || diff > std::max(1.e-12,rel)) {
        ++stats.failed;
        ready = false;
        reason = "verification";
        return false;
      }
      if (diff > rel) ++stats.absolute;
    }
    for (int j=0; j<n; ++j)
      std::copy_n(result.data()+size_t(j)*m, m, c+size_t(j)*ldc);
    return true;
  }

  void failed() {
    ++errors;
    ready = false;
    reason = "device_or_allocation";
    cudaStreamSynchronize(cudaStreamPerThread);
    cudaGetLastError();
  }
};

thread_local Context* session = nullptr;
thread_local unsigned host_checks = 0;

bool normal(char op) { return op == 'N' || op == 'n'; }
bool valid(char op) {
  return normal(op) || op == 'T' || op == 't' || op == 'C' || op == 'c';
}
}  // namespace

Session::Session(const Options& opt) {
  if (session) throw std::logic_error("nested CAS response sessions");
  session = new Context(opt);
}
Session::~Session() {
  Context& x = *session;
  const int previous = x.previous;
  std::ostringstream out;
  for (const auto& entry : x.counts) {
    const auto& c = entry.second;
    out << "CAS_RESPONSE_STAGE name=" << entry.first << " calls=" << c.calls
        << " flops=" << c.flops << " checked=" << c.checked
        << " failed=" << c.failed << " abs_fallback=" << c.absolute
        << " max_norm_error=" << c.max_error << '\n';
  }
  out << "CAS_RESPONSE backend=" << (x.counts.empty() ? "cpu" : "cuda")
      << " reason=" << x.reason << " budget_skips=" << x.misses << " errors=" << x.errors
      << " peak_bytes=" << 8*x.peak << " h2d_bytes=" << 8*x.h2d << " d2h_bytes=" << 8*x.d2h
      << " reused_bytes=" << 8*x.reused << " df_panels=" << x.df_panels
      << " output_syncs=" << x.output_syncs << '\n';
  std::cout << out.str() << std::flush;
  if (x.blas.h) cudaSetDevice(x.opt.device);
  delete session;
  session = nullptr;
  if (previous >= 0) cudaSetDevice(previous);
}

HostCheck::HostCheck(bool active) noexcept : active_(active) {
  if (active_) ++host_checks;
}
HostCheck::~HostCheck() { if (active_) --host_checks; }
bool in_session() noexcept { return session != nullptr; }
bool verify_enabled() noexcept { return session && session->opt.verify; }
bool enabled() noexcept { return session && session->ready && !host_checks; }
bool fits(std::size_t words) noexcept {
  return enabled() && words <= session->cap - session->pinned;
}
bool eligible(int m, int n, int k) noexcept {
  return enabled() && m > 0 && n > 0 && k > 0 && 2.*m*n*k >= session->opt.min_flops;
}

Immutable::Immutable(const double* x, size_t count) {
  if (!enabled() || !x || !count) return;
  auto& entry = session->fixed[this];
  entry.host = x;
  entry.size = count;
}
Immutable::~Immutable() {
  if (!session) return;
  const auto i = session->fixed.find(this);
  if (i == session->fixed.end()) return;
  if (session->z && (session->z->left==this || session->z->right==this)) {
    cudaSetDevice(session->opt.device);
    session->pinned -= session->z->matrix.count;
    session->z.reset();
  }
  if (i->second.device.p) cudaSetDevice(session->opt.device);
  session->pinned -= i->second.device.count;
  session->fixed.erase(i);
}

bool try_gemm(char ta, char tb, int m, int n, int k, double alpha, const double* a,
              int lda, const double* b, int ldb, double beta, double* c, int ldc,
              const char* stage) {
  if (!eligible(m,n,k) || !valid(ta) || !valid(tb) || alpha == 0.) return false;
  const int ra=normal(ta)?m:k, ca=normal(ta)?k:m;
  const int rb=normal(tb)?k:n, cb=normal(tb)?n:k;
  if (lda < ra || ldb < rb || ldc < m) return false;
  Context& x = *session;
  try {
    size_t na=x.transient(a,ra,ca,lda), nb=x.transient(b,rb,cb,ldb);
    const size_t nc=size_t(m)*n;
    if (na+nb+nc<=x.cap-x.pinned) {
      if (lda==ra) x.promote(a,na);
      if (ldb==rb) x.promote(b,nb);
    }
    if (!x.reserve(na+nb+nc)) return false;
    double* s=x.scratch.p;
    int la=lda, lb=ldb;
    const double* da=x.input(a,ra,ca,la,s);
    const double* db=x.input(b,rb,cb,lb,s+na);
    double* dc=s+na+nb;
    x.initial(c,m,n,ldc,beta,dc);
    check(cublasDgemm(x.blas.h, normal(ta)?CUBLAS_OP_N:CUBLAS_OP_T,
                      normal(tb)?CUBLAS_OP_N:CUBLAS_OP_T, m,n,k,&alpha,da,la,db,lb,&beta,dc,m));
    return x.finish(stage,2.*m*n*k,dc,c,m,n,ldc,beta,[&](double* out) {
      host(ta,tb,m,n,k,alpha,a,lda,b,ldb,beta,out,m);
    });
  } catch (const std::exception&) {
    x.failed();
    return false;
  }
}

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
        x.upload(z,ocz,nz);
        x.upload(g,buf,nz);
        apply_z_pairs<<<dim3(n*o,batch),128,0,cudaStreamPerThread>>>(n,o,x.z->matrix.p,z,g);
        check(cudaGetLastError());
        // Validate the first complete action against the original DF order.
        return x.finish("z_pairs",2.*n*o*n*ob,g,buf,n,ob,n,1.,reference,x.z->calls++==0);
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
    const double zero=0., one=1., two=2., minus=-1.;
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
    check(cublasDgemm(x.blas.h,CUBLAS_OP_T,CUBLAS_OP_N,n,o,rows,&two,h,lh,t,rows,&zero,z,n));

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
      auto& stage=x.counts["y_density"];
      long double aa=0.,bb=0.,dd=0.;
      for (size_t t=0;t<nt;++t)
        for (size_t i=0;i<panel;++i) {
          const long double a=x.result[t*panel+i],b=targets[t][i];
          aa+=a*a; bb+=b*b; dd+=(a-b)*(a-b);
        }
      ++stage.checked;
      const double diff=std::sqrt(dd);
      stage.max_error=std::max(stage.max_error,diff);
      if (!std::isfinite(diff) || diff>1.e-11*std::sqrt(std::max({1.L,aa,bb}))) {
        ++stage.failed;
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

size_t shell_budget(double operations) {
  if (!enabled() || operations < session->opt.min_flops) return 0;
  return std::min((size_t(256)<<20)/sizeof(double), session->cap-session->pinned);
}

size_t gradient_budget(double operations) {
  const size_t words=shell_budget(operations);
  if (!words) return 0;
  try {
    check(cudaSetDevice(session->opt.device));
    session->scratch.clear();
    return words*sizeof(double);
  } catch (const std::exception&) {
    session->failed();
    return 0;
  }
}

void gradient_report(const gpu::GradientStats& stats, double operations,
                     const vector<double>& result, const double* reference) {
  Context& x=*session;
  Count& stage=x.counts["df3_rys"];
  ++stage.calls;
  stage.flops+=operations;
  x.peak=std::max(x.peak,x.pinned+stats.peak/8);
  x.h2d+=stats.h2d/8;
  x.d2h+=stats.d2h/8;
  x.output_syncs+=stats.panels;
  if (reference) {
    long double aa=0.,bb=0.,dd=0.;
    for (size_t i=0; i<result.size(); ++i) {
      const long double a=result[i], b=reference[i];
      aa+=a*a;
      bb+=b*b;
      dd+=(a-b)*(a-b);
    }
    ++stage.checked;
    const double diff=std::sqrt(dd);
    stage.max_error=std::max(stage.max_error,diff);
    if (!std::isfinite(diff) || diff>1.e-11*std::sqrt(std::max({1.L,aa,bb}))) {
      ++stage.failed;
      x.ready=false;
      x.reason="verification";
    }
  }
  std::cout << "CAS_RESPONSE_DF3 panels=" << stats.panels << " pinned_bytes=" << stats.pinned
            << " device_bytes=" << stats.peak << " h2d_bytes=" << stats.h2d
            << " d2h_bytes=" << stats.d2h << '\n';
}

namespace {
// One warp per shell center, Cartesian component and target. No atomics.
__global__ void dot_shells(int components, int rows, const Tile* table, const double* packed,
                           int entries, double* output) {
  const int idx = (blockIdx.x*blockDim.x+threadIdx.x)/32;
  if (idx >= entries) return;
  const int row = idx % rows;
  const Tile& t = table[row/components];
  const int width = t.na*t.ni*t.nj;
  const int lane = threadIdx.x % 32;
  const double* g = packed + t.offset + width*(row%components);
  const double* q = packed + t.offset + width*(components+idx/rows);
  double sum=0.;
  for (int r=lane; r<width; r+=32) sum += g[r]*q[r];
  for (int step=16; step; step/=2)
    sum += __shfl_down_sync(0xffffffffu,sum,step);
  if (!lane) output[idx]=sum;
}
}  // namespace

bool shell_products(int aux, int basis, int centers, const Tile* tiles, size_t count,
                    const double* packed, size_t words, const vector<const double*>& density,
                    double* products) {
  const int components=3*centers, rows=count*components;
  const int entries=rows*density.size(); // bounded by ShellBatch's staging limit
  const size_t values=words/(components+density.size())*components;
  // Use the original target densities for the optional independent
  // operator check and for recovery if this batch cannot run on device.
  auto cpu = [&](double* dst) {
    for (const auto* q : density)
      for (size_t s=0; s<count; ++s) {
        const auto& t=tiles[s];
        const double* grad = packed+t.offset;
        for (int c=0; c<components; ++c) {
          double v=0.;
          for (int j=t.j; j<t.j+t.nj; ++j)
            for (int i=t.i; i<t.i+t.ni; ++i)
              for (int a=t.a; a<t.a+t.na; ++a)
                v += *grad++ * (q[a+size_t(aux)*(i+size_t(basis)*j)]+q[a+size_t(aux)*(j+size_t(basis)*i)]);
          *dst++ = v;
        }
      }
  };
  if (enabled()) {
    Context& x=*session;
    try {
      const size_t meta=(count*sizeof(Tile)+7)/8;
      if (x.reserve(meta+words+entries)) {
        auto* table=reinterpret_cast<Tile*>(x.scratch.p);
        double* grad=x.scratch.p+meta;
        double* out=grad+words;
        check(cudaMemcpyAsync(table,tiles,count*sizeof(Tile),
                              cudaMemcpyHostToDevice,cudaStreamPerThread));
        x.h2d += meta;
        x.upload(grad,packed,words);
        dot_shells<<<(entries+3)/4,128,0,cudaStreamPerThread>>>(components,rows,table,grad,entries,out);
        check(cudaGetLastError());
        if (x.finish(centers==3 ? "df3" : "metric",2.*values*density.size(),
                     out,products,rows,density.size(),rows,0.,cpu)) return true;
      }
    } catch (const std::exception&) {
      x.failed();
    }
  }
  cpu(products);
  return false;
}

} }  // namespace bagel::cas_response

#include <src/grad/z_ci.cuh>
#include <src/grad/ci_projection.cuh>
