// SPDX-License-Identifier: GPL-3.0-or-later
// Host-facing, job-scoped FP64 contractions for analytic CAS response.
#define BAGEL_CUDA 1
#include <src/util/math/cas_response.h>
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

// Accumulate in host order, including across separate target buffers.
// The caller decides whether a failed check rejects a plan or the session.
struct ResponseNorm {
  long double aa=0.,bb=0.,dd=0.;

  void add(const double* result,const double* reference,size_t count) {
    for (size_t i=0;i<count;++i) {
      const long double a=result[i],b=reference[i];
      aa+=a*a;
      bb+=b*b;
      dd+=(a-b)*(a-b);
    }
  }

  bool check_response(Count& stage) const {
    ++stage.checked;
    const double error=std::sqrt(dd);
    stage.max_error=std::max(stage.max_error,error);
    if (!std::isfinite(error) || error>1.e-11*std::sqrt(std::max({1.L,aa,bb}))) {
      ++stage.failed;
      return false;
    }
    return true;
  }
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
  struct FullZPlan {
    int rows=0, basis=0, occ=0, splits=0;
  } fullz;
  std::map<const Immutable*, ReadOnly> fixed;
  std::map<std::string, Count> counts;
  size_t cap = 0, limit = 0, pinned = 0, peak = 0;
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
      limit = cap = gpu::MemoryBudget{free,total}.available(o.fraction) / sizeof(double);
      ready = true;
      reason = "ok";
    } catch (const std::runtime_error&) {
      cudaGetLastError();
      if (blas.h) { cublasDestroy(blas.h); blas.h=nullptr; }
      if (previous >= 0) cudaSetDevice(previous);
    }
  }

  // An outer immutable may have been promoted while a nested owner borrowed
  // memory. Keep its allocation live, but return all released excess to the
  // device until the enclosing scope's original allowance is reached.
  void release(size_t words) {
    pinned-=words;
    cap=std::max(limit,pinned);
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
      // Individual contractions retain their stricter relative test
      // and separate absolute-tolerance counter.
      ResponseNorm norm;
      norm.add(result.data(),reference.data(),count);
      ++stats.checked;
      const double diff = std::sqrt(norm.dd);
      const double rel = 1.e-12*std::sqrt(std::max(norm.aa,norm.bb));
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

PhaseBudget phase_budget(Phase phase,size_t limit) noexcept {
  if (!enabled()) return {};
  Context& x=*session;
  try {
    check(cudaSetDevice(x.opt.device));
    const size_t released=x.scratch.count*sizeof(double);
    x.scratch.clear();
    size_t avail,total;
    check(cudaMemGetInfo(&avail,&total));
    const size_t live=x.pinned*sizeof(double);
    const gpu::MemoryBudget pool{avail,total};
    const bool z=phase==Phase::Z;
    const size_t room=pool.remaining(z ? x.opt.fraction : .8,live,limit);
    // A single solver reserves at most 80% for its basis, then at most
    // 80% of the remainder for residuals, including optional encodings.
    // Bound their sum at the boundary too, even if free memory grows.
    const size_t single=z ? room : pool.remaining(1.-.2*.2,live,limit);
    if (z) {
      // A borrowed immutable may outlive the workspace that promoted it.
      // Don't convert a temporary excess into a permanent allowance.
      const gpu::MemoryBudget base{avail+std::min(live,total-avail),total};
      x.limit=base.available(x.opt.fraction,limit)/sizeof(double);
      x.cap=std::max(x.pinned,x.limit);
    }
    const char* name=z ? "Z" : phase==Phase::T ? "T" :
                     phase==Phase::LambdaBatch ? "lambda_batch" : "lambda";
    std::printf("CAS_RESPONSE_PHASE phase=%s free=%zu pinned=%zu released=%zu available=%zu single=%zu\n",
                name,avail,live,released,room,single);
    return {room,single};
  } catch (const std::exception&) {
    x.failed();
    return {};
  }
}

void ZWorkspace::prepare(size_t e, size_t n, size_t o) {
  if (saved_ || !enabled() || !session->opt.automatic_z || !session->opt.ozaki2 ||
      !e || !n || !o || double(o)*o>4.*e) return;
  Context& x=*session;
  // At this point the amplitude and adjoint workspaces have been released.
  // Reassess free memory only if the AO pairs and orbital work do not fit.
  const double pairs=double(n)*(n+1.)/2;
  const double need=pairs*o*o + double(e)*o*(n+4.*o) + 4.*n*o;
  if (need<=x.cap-x.pinned || pairs*o*o*e<5.e8 || need>=double(SIZE_MAX)) return;
  borrow(static_cast<size_t>(need));
}

void ZWorkspace::prepare_streamed(size_t resident,size_t scratch) {
  if (saved_ || !enabled() || !session->opt.automatic_streamed_ci) return;
  Context& x=*session;
  // Keep the one-third limit for long-lived CI data. Other pinned
  // operands in the outer orbital scope are already charged to x.cap.
  borrow(std::max(resident+scratch,3*resident>x.pinned ? 3*resident-x.pinned : 0));
}

void ZWorkspace::borrow(size_t need) {
  Context& x=*session;
  if (need<=x.cap-x.pinned) return;
  size_t avail,total;
  if (cudaSetDevice(x.opt.device)!=cudaSuccess || cudaMemGetInfo(&avail,&total)!=cudaSuccess) {
    cudaGetLastError();
    return;
  }
  const size_t live=x.pinned+x.scratch.count;
  const size_t room=gpu::MemoryBudget{avail,total}.remaining(.75,live*sizeof(double))/sizeof(double);
  if (live+room<=x.cap || live+room-x.pinned<need) return;
  // Store the logical allowance, even when pinned buffers temporarily
  // exceed it. One-based encoding also preserves a zero initial allowance.
  saved_=x.limit+1;
  std::cout << "CAS_RESPONSE_Z_WORKSPACE old_bytes=" << x.cap*sizeof(double)
            << " bytes=" << (live+room)*sizeof(double) << std::endl;
  x.limit=x.cap=live+room;
}

ZWorkspace::~ZWorkspace() {
  if (!saved_ || !session) return;
  Context& x=*session;
  x.limit=saved_-1;
  if (x.pinned+x.scratch.count>x.limit) {
    cudaSetDevice(x.opt.device);
    x.scratch.clear();
  }
  x.cap=std::max(x.limit,x.pinned);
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
    session->release(session->z->matrix.count);
    session->z.reset();
  }
  if (i->second.device.p) cudaSetDevice(session->opt.device);
  session->release(i->second.device.count);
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

} }  // namespace bagel::cas_response

// Private implementations share this translation unit's session, scratch
// allocator and per-thread CUDA stream. No workspace crosses sessions.
#include <src/grad/z_ci.cuh>
#include <src/grad/z_orbital.cuh>
#include <src/grad/y_density.cuh>
#include <src/grad/cas_shells.cuh>
#include <src/grad/ci_projection.cuh>
