// SPDX-License-Identifier: GPL-3.0-or-later
// Included inside bagel::gpu::rhf, only for the GEMMul8 backend.
namespace oz2 {
// Fused post-scaling and layout conversion. The input is U^T B in
// column-major order. The output stores consecutive AO pairs per mode.
__global__ void store_spectral(const double* projected, const double* weights, double* out, int q, int cols,
                               double* triangle_out, const int* selected) {
  __shared__ double tile[32][33];
  const int x = threadIdx.x, row = blockIdx.x*32, col = blockIdx.y*32;
  for (int y = threadIdx.y; y < 32; y += blockDim.y)
    if (row+x < q && col+y < cols) {
      const double v = projected[row+x + size_t(col+y)*q] * weights[row+x];
      tile[y][x] = v;
      // This panel has already been gathered. Its AO pairs occur exactly
      // once, so the CAS copy can overwrite their original columns.
      if (triangle_out) triangle_out[row+x + size_t(selected[col+y])*q] = v;
    }
  __syncthreads();
  for (int y = threadIdx.y; y < 32; y += blockDim.y)
    if (row+y < q && col+x < cols)
      out[col+x + size_t(row+y)*cols] = tile[x][y];
}

#ifdef BAGEL_RHF_IMMA
namespace fused = bagel::gpu::oz2::rhf_half;
#endif

// For a streamed triangle, classify shell pairs before choosing the
// memory layout. F0(t) <= 1, so the zero-distance bound can reject a
// whole pair even without the individual auxiliary center positions.
__global__ void screen_pairs(const Shell* shells, const Primitive* prim, const double* minima, int count, int* keep) {
  int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y;
  if (i > j) return;
  Shell a = shells[j], b = shells[i];
  if (b.l > a.l) {
    Shell t = a;
    a = b;
    b = t;
  }
  double r2 = 0.;
  for (int d = 0; d < 3; ++d) r2 += sq(a.xyz[d] - b.xyz[d]);
  bool live = false;
  for (int ia = a.first; ia < a.first + a.count && !live; ++ia)
    for (int ib = b.first; ib < b.first + b.count && !live; ++ib) {
      double x = prim[ia].exponent, y = prim[ib].exponent, p = x + y;
      double e = exp(-r2 * (x * y / p));
      for (int k = 0; k < count; ++k) {
        double c = minima[k];
        if (bound(c, p, c * x * y, e) >= PRIM_SCREEN_THRESH / 2.) {
          live = true;
          break;
        }
      }
    }
  for (int v = 0; v <= 2 * shells[j].l; ++v)
    for (int u = 0; u <= 2 * shells[i].l && (i != j || u <= v); ++u)
      keep[triangle(shells[j].offset + v) + shells[i].offset + u] = live;
}

// All lanes test one pair. Discard only identically zero columns before W*B.
__global__ void nonzero(const double* b, int q, int* keep) {
  bool any = false;
  for (int p = threadIdx.x; p < q; p += blockDim.x) any |= b[size_t(blockIdx.x) * q + p] != 0.;
  int live = __syncthreads_or(any);
  if (!threadIdx.x) keep[blockIdx.x] = live;
}
__global__ void gather(const double* b, int q, const int* cols, double* out, int base = 0) {
  for (int p = threadIdx.x; p < q; p += blockDim.x)
    out[size_t(blockIdx.x) * q + p] = b[size_t(cols[blockIdx.x] - base) * q + p];
}
// Supply a shared zero entry for all missing pairs, including in the
// transposed triangle. The hot loop has no per-element sparsity branches.
__global__ void inflate(const double* packed, int stride, const int* map, int n, double* out) {
  __shared__ double tile[32][33];
  const int i = blockIdx.x * 32, j = blockIdx.y * 32;
  if (i > j) return;
  int x = threadIdx.x, y = threadIdx.y;
  packed += size_t(blockIdx.z) * stride;
  out += size_t(blockIdx.z) * n * n;
  // For off-diagonal tiles, one coalesced gather supplies both halves.
  for (int t = y; t < 32; t += 8) {
    int ij = (j + t) * n + i + x;
    if (i + x < n && j + t < n) {
      double v = packed[map[ij]];
      tile[t][x] = v;
      out[ij] = v;
    }
  }
  if (i == j) return;
  __syncthreads();
  for (int t = y; t < 32; t += 8)
    if (i + t < n && j + x < n) out[(i + t) * n + j + x] = tile[x][t];
}
__global__ void fold(const double* d, const int* ij, int n, int count, double* out) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col < count) {
    int a = ij[col], i = a % n, j = a / n;
    out[col] = d[a] + (i == j ? 0. : d[i * n + j]);
  }
}
__global__ void assemble(int n, const int* map, const double* core, const double* j, const double* k, double* out) {
  int ij = blockIdx.x * blockDim.x + threadIdx.x;
  if (ij < n * n) {
    int i = ij % n, l = ij / n;
    int lower = min(i, l) * n + max(i, l);
    out[ij] = (core[lower] + j[map[ij]]) - k[lower];
  }
}
struct Stream {
  cudaStream_t s{};
  void init() { check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
  ~Stream() {
    if (s) cudaStreamDestroy(s);
  }
};
struct Event {
  cudaEvent_t e{};
  void record(cudaStream_t s = nullptr) {
    if (!e) check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    check(cudaEventRecord(e, s));
  }
  void wait(cudaStream_t s = nullptr) {
    if (e) check(cudaStreamWaitEvent(s, e, 0));
  }
  ~Event() {
    if (e) cudaEventDestroy(e);
  }
};
struct Pinned {
  double* ptr = nullptr;
  void alloc(size_t bytes) { check(cudaMallocHost(&ptr, bytes)); }
  ~Pinned() {
    if (ptr) cudaFreeHost(ptr);
  }
};
struct Bandwidth {
  double device = 0, host = 0, link = 0;
  // Effective payload rates, including host staging. Avoid relying on a PCIe
  // generation, a device name or theoretical clocks.
  void measure(size_t bytes) {
    if (!bytes) return;
    Pinned h;
    h.alloc(bytes);
    Buffer<unsigned char> a(bytes), b(bytes);
    vector<unsigned char> source(bytes, 1);
    auto rate = [&](auto op) {
      op();
      auto begin = Clock::now();
      for (int i = 0; i < 3; ++i) op();
      return 3. * bytes / std::chrono::duration<double>(Clock::now() - begin).count();
    };
    host = rate([&] {
      std::memcpy(h.ptr, source.data(), bytes);
      std::atomic_signal_fence(std::memory_order_seq_cst);
    });
    link = rate([&] { check(cudaMemcpy(a.p, h.ptr, bytes, cudaMemcpyHostToDevice)); });
    device = rate([&] {
      check(cudaMemcpy(b.p, a.p, bytes, cudaMemcpyDeviceToDevice));
      check(cudaStreamSynchronize(nullptr));
    });
    traffic.h2d += 4 * bytes;
  }
};
struct Stage {
  Buffer<> data;
  Pinned pinned;
  Event ready, consumed, projected;
};

struct Pipeline {
  bool retain = false;
  bool native_whitening = false, native_exchange = false, full_gram = false;
  int integral_cols = 0;
  int n = 0, q = 0, stride = 0, active = 0, resident = 0, width = 0, cached = 0, rank = 0;
  size_t code_bytes = 0;
  int pitch = 0, fused_cols = 0;
  Buffer<int16_t> exponents;
  bool scaled = false, planned_fused = false;
  Buffer<int> map, ij;
  Buffer<> packed, dense, half, folded, sc, weights;
  Buffer<unsigned char> codes;
  vector<double> host;
  bool registered = false;
  ~Pipeline() {
    if (registered) cudaHostUnregister(host.data());
  }
  Stream transfers, coulomb;
  Blas jblas;
  Event start, finish;
  Stage stage[2];
  Bandwidth bw;
  bool profile = false, has_error = false, staged = false;
  vector<int> keep, cols;
  std::string plan_report;

  static int shell_end(const Basis& ao, int shell, size_t stop) {
    int end = shell;
    while (end < int(ao.shells.size())) {
      const auto& s = ao.shells[end];
      if (triangle(s.offset + 2 * s.l + 1) > stop) break;
      ++end;
    }
    if (end == shell) throw runtime_error("DF shell exceeds whitening tile");
    return end;
  }
  // Reserve space for SCF and whitening before deciding which P planes
  // can remain on device. Bound page locking separately from pageable storage.
  void plan(const Settings& cfg, size_t limit, size_t raw, size_t scratch) {
    const size_t nn = size_t(n) * n, plane = size_t(stride) * 8;
    const size_t fixed = traffic.live - raw + nn * 8 * 10 + (nn + stride) * sizeof(int);
    if (fixed + scratch >= limit) throw runtime_error("Insufficient pipeline workspace");
    bool measured = false;
    // Compare feasible widths. Model a double-buffered steady state with
    // separate CPU, DMA and device resources. A narrower ring frees planes
    // but increases read/modify/write traffic for the packed J accumulator.
    int target = std::max(1, 131072 / n);
    if (target >= 32) target -= target % 32;
    double best = std::numeric_limits<double>::infinity();
    for (int w = std::min(q, target); w; w /= 2) {
      // Estimate the working set for K. Re-query the actual GEMMul8 scratch
      // at each rank change and shrink slabs again if needed.
      size_t scf = size_t(w) * nn * 26 + (size_t(128) << 20);
      if (limit <= fixed + std::max(raw + scratch, scf)) continue;
      size_t left = limit - fixed - std::max(raw + scratch, scf);
      if (cfg.storage != Storage::Stream && left / plane >= size_t(q)) {
        width = w;
        resident = q;
        break;
      }
      // A complete transpose tile amortizes GEMM launch costs. Try narrower
      // streaming slabs only when the larger candidates did not fit.
      if (width && w < 32) continue;
      if (cfg.storage == Storage::Packed || limit - fixed - scf < 2 * w * plane) continue;
      // A resident plan needs neither a pinned staging buffer nor PCIe probes.
      if (!measured) {
        bw.measure(std::min({size_t(8) << 20, (limit - traffic.live) / 4, cfg.host_budget / 4}));
        measured = true;
      }
      if (!bw.host) continue;
      size_t capacity = std::min(left / plane, (limit - fixed - scf) / plane - 2 * w);
      int r = cfg.storage == Storage::Stream ? 0 : int(std::min(capacity, size_t(q)) / w) * w;
      if (size_t(q - r + 2 * w) * plane > cfg.host_budget) continue;
      double bytes = double(q - r) * plane;
      double gpu = (double(q) * (2 * plane + nn * 16) + double((q + w - 1) / w) * 2 * plane) / bw.device;
      // With registered memory the DMA engine reads host RAM directly.
      const bool direct = bytes <= cfg.host_budget / 16;
      double transfer = std::max(1. / bw.host, 1. / bw.link);
      double cost = std::max(gpu, bytes * transfer) + w * plane * (direct ? transfer : 1. / bw.host + 1. / bw.link);
      if (cost < best) {
        best = cost;
        width = w;
        resident = r;
      }
    }
    if (!width) throw runtime_error("DF pipeline exceeds GPU/host budget; use FP64 direct");
    // Fill only slack left after selecting the resident planes. Aim for
    // enough independent columns to feed a warp per pair concurrently.
    size_t free, total;
    int grid, block, warp;
    check(cudaMemGetInfo(&free, &total));
    check(cudaDeviceGetAttribute(&warp, cudaDevAttrWarpSize, cfg.device));
    check(cudaOccupancyMaxPotentialBlockSize(&grid, &block, gather));
    const size_t spare = limit - fixed - raw - scratch - size_t(resident) * plane;
    const size_t target_cols = size_t(grid) * block / warp;
    integral_cols = integral_panel(triangle(n), integral_cols, target_cols, std::min(free, spare), q);
    packed.resize(size_t(resident) * stride);
    if (resident) check(cudaMemset(packed.p, 0, packed.count * 8));
    host.resize(size_t(q - resident) * stride);
    if (!host.empty() && host.size() * 8 <= cfg.host_budget / 16) {
      auto result = cudaHostRegister(host.data(), host.size() * 8, cudaHostRegisterDefault);
      if (result == cudaSuccess)
        registered = true;
      else if (result == cudaErrorMemoryAllocation || result == cudaErrorNotSupported)
        cudaGetLastError();
      else
        check(result);
    }
    std::ostringstream msg;
    msg << "  CUDA_PIPELINE pairs=" << active << " triangle=" << triangle(n) << " resident=" << resident
        << " registered=" << int(registered) << " spill_bytes=" << host.size() * 8
        << " host_budget=" << cfg.host_budget << " tile=" << width << " integral_cols=" << integral_cols
        << " device_GBs=" << bw.device / 1e9
        << " host_GBs=" << bw.host / 1e9 << " h2d_GBs=" << bw.link / 1e9;
    plan_report = msg.str();
  }

  void initialize(const Settings& cfg, const Basis& ao, const Basis& aux, const DeviceBasis& dev,
                  size_t limit, const double* raw) {
    n = ao.n;
    q = aux.n;
    profile = cfg.profile;
    size_t nn = size_t(n) * n, pairs = triangle(n);
    const bool prefetched = raw != nullptr;
    keep.assign(pairs, 1);
    vector<int> index(nn), unique;
    {
      Buffer<int> mask(pairs);
      if (prefetched)
        nonzero<<<pairs, 128>>>(raw, q, mask.p);
      else {
        vector<double> minima;
        for (auto& s : aux.shells) minima.push_back(s.minimum);
        std::sort(minima.begin(), minima.end());
        minima.erase(std::unique(minima.begin(), minima.end()), minima.end());
        Buffer<> limits;
        limits.upload(minima);
        int shells = ao.shells.size();
        screen_pairs<<<dim3((shells + 127) / 128, shells), 128>>>(dev.shells.p, dev.prim.p, limits.p, minima.size(),
                                                                  mask.p);
        check(cudaGetLastError());
      }
      mask.download(keep.data(), pairs);
    }
    for (int j = 0; j < n; ++j)
      for (int i = 0; i <= j; ++i) {
        int col = triangle(j) + i;
        index[i * n + j] = index[j * n + i] = keep[col] ? int(cols.size()) : -1;
        if (keep[col]) {
          cols.push_back(col);
          unique.push_back(j * n + i);
        }
      }
    active = cols.size();
    if (!active) throw runtime_error("Empty DF tensor");
    stride = active + 1;
    std::replace(index.begin(), index.end(), -1, active);
    integral_cols = largest_shell_row(ao);
    size_t scratch = size_t(integral_cols) * q * 8 * 2 + size_t(q) * q * 24 + (size_t(96) << 20);
    plan(cfg, limit, prefetched && !retain ? pairs * q * 8 : 0, scratch + cols.size() * sizeof(int));
    map.upload(index);
    ij.upload(unique);
  }

  void store_panel(int first, int size, const double* in) {
    if (resident)
      check(cudaMemcpy2D(packed.p + first, stride * 8, in, size * 8, size * 8, resident, cudaMemcpyDeviceToDevice));
    if (resident < q) {
      check(cudaMemcpy2D(host.data() + first, stride * 8, in + size_t(resident) * size, size * 8, size * 8,
                         q - resident, cudaMemcpyDeviceToHost));
      traffic.d2h += size_t(q - resident) * size * 8;
    }
  }

  // Fill one panel ending at a shell boundary. Only active AO pairs
  // enter the dense matrix product. A completely screened panel advances
  // the shell pointer and leaves the compressed column offset unchanged.
  int read_panel(const Basis& ao, const Basis& aux, const DeviceBasis& dev, int& shell, int first, int tile,
                 const int* selected, double* raw, double* in) {
    int base = triangle(ao.shells[shell].offset);
    int end = shell_end(ao, shell, base + tile);
    int stop = end == int(ao.shells.size()) ? int(triangle(n)) : int(triangle(ao.shells[end].offset));
    int size = std::lower_bound(cols.begin() + first, cols.end(), stop) - (cols.begin() + first);
    if (size) {
      integrals(ao, aux, dev, shell, end, 0, q, raw, false, keep.data());
      gather<<<size, 128>>>(raw, q, selected + first, in, base);
      check(cudaGetLastError());
    }
    shell = end;
    return size;
  }

  // Generate the screened raw triangle in the storage reserved for the
  // whitened planes. Each whitening panel is independent of other AO pairs.
  void prefetch_in_place(const Settings& cfg, const Basis& ao, const Basis& aux, const DeviceBasis& dev, size_t limit) {
    initialize(cfg, ao, aux, dev, limit, nullptr);
    // Do not round-trip the raw matrix through pageable or all-host
    // storage. In that case prepare() generates each panel on demand.
    if (!resident || (resident < q && !registered)) return;
    staged = true;
    const int tile = integral_cols;
    Blas local;
    check(cublasCreate(&local.h));
    Buffer<> in(size_t(tile) * q), raw(in.count);
    Buffer<int> selected;
    selected.upload(cols);
    int shell = 0;
    for (int first = 0; first < active;) {
      int size = read_panel(ao, aux, dev, shell, first, tile, selected.p, raw.p, in.p);
      if (size) {
        const double one = 1., zero = 0.;
        check(cublasDgeam(local.h, CUBLAS_OP_T, CUBLAS_OP_T, size, q, &one, in.p, q, &zero, in.p, q, raw.p, size));
        store_panel(first, size, raw.p);
        first += size;
      }
    }
  }

  void prepare(const Settings& cfg, const Basis& ao, const Basis& aux, const DeviceBasis& dev, cublasHandle_t h,
               Ops& ops, Buffer<>& metric, Buffer<>& raw) {
    if (!active) initialize(cfg, ao, aux, dev, ops.limit, raw.p);
    std::cout << plan_report << std::endl;
    if (profile) std::cout << "  CUDA_PREFETCH inplace=" << staged << std::endl;
    const int tile = integral_cols;
    Buffer<> in(size_t(tile) * q), white(in.count);
    Buffer<int> selected;
    if (!staged) selected.upload(cols);
    bool saved_metric = false;
    // Reuse the whitening output as raw scratch. At most two panels
    // coexist even when the active and triangular indices differ.
    int shell = 0;
    for (int first = 0; first < active;) {
      int size = std::min(tile, active - first);
      if (staged) {
        // Copy every P for the same AO pairs before overwriting their
        // slots. Distinct panels are disjoint even at the final short tail.
        check(cudaMemcpy2D(white.p, size * 8, packed.p + first, stride * 8, size * 8, resident,
                           cudaMemcpyDeviceToDevice));
        if (resident < q) {
          check(cudaMemcpy2D(white.p + size_t(resident) * size, size * 8, host.data() + first, stride * 8,
                             size * 8, q - resident, cudaMemcpyHostToDevice));
          traffic.h2d += size_t(q - resident) * size * 8;
        }
        const double one = 1., zero = 0.;
        check(cublasDgeam(h, CUBLAS_OP_T, CUBLAS_OP_T, q, size, &one, white.p, size, &zero, white.p, size, in.p, q));
      } else if (raw.p) {
        gather<<<size, 128>>>(raw.p, q, selected.p + first, in.p);
        check(cudaGetLastError());
      } else {
        size = read_panel(ao, aux, dev, shell, first, tile, selected.p, white.p, in.p);
        if (!size) continue;
      }
      const double one = 1., zero = 0.;
      if (native_whitening) {
        check(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, q, size, q, &one, metric.p, q,
                          in.p, q, &zero, white.p, q));
      } else {
        ops.whiten(h, false, q, size, metric.p, in.p, white.p, &saved_metric,
                   cfg.adaptive_reference || weights.p);
      }
      if (weights.p) {
        store_spectral<<<dim3((q+31)/32, (size+31)/32), dim3(32,8)>>>(
            white.p, weights.p, in.p, q, size, retain ? raw.p : nullptr,
            retain ? selected.p + first : nullptr);
        check(cudaGetLastError());
      } else {
        check(cublasDgeam(h, CUBLAS_OP_T, CUBLAS_OP_T, size, q, &one, white.p, q, &zero, white.p, q, in.p, size));
      }
      store_panel(first, size, in.p);
      first += size;
    }
    vector<int>().swap(keep);
    vector<int>().swap(cols);
    if (weights.p && retain) {
      // Screened pairs were identically zero and remain zero. Recycle
      // the projection storage only after the last panel has consumed it.
      metric.clear();
      if (profile)
        std::cout << "  CUDA_CAS_SPECTRAL representation=whitened metric=identity moduli=" << ops.w
                  << " pairs=" << active << std::endl;
    }
    weights.clear();
    if (!retain) {
      raw.clear();
      metric.clear();
    }
    ops.work.clear();
    coulomb.init();
    check(cublasCreate(&jblas.h));
    check(cublasSetStream(jblas.h, coulomb.s));
    if (resident < q) {
      transfers.init();
      for (auto& slot : stage) {
        slot.data.resize(size_t(width) * stride);
        if (!registered) slot.pinned.alloc(slot.data.count * 8);
      }
    }
  }

  // Device pointers only. F may alias D after fold. If no external error
  // buffer is supplied, the host adapter reads the residual from dense.
  int build(cublasHandle_t h, Ops& ops, const double* c, int occ, double scale, const double* d, double* j, double* k,
            double* rho, const double* hcore, double* f, const double* s, double* error) {
    const size_t nn = size_t(n) * n;
    const double one = 1., zero = 0.;
    auto transform = [&](int rows, void* work, void* cache, bool reuse) {
      int m = rows * n;
      return gemmul8::gemm<double>(h, CUBLAS_OP_T, CUBLAS_OP_N, m, occ, n, &one, dense.p, n, c, n, &zero, ops.tmp.p,
                                   m, ops.h, ops.fast, work, cache, nullptr, true, false, reuse, false);
    };
    // A fractional guess may happen to have the occupied rank. Replan
    // once the L scales exist even when the matrix dimensions do not change.
    const bool try_fused = scaled && ops.fast && ops.h == 12 && n >= 256 && occ >= 17 && occ <= 96;
    const bool warm = rank == occ && (has_error == (s != nullptr)) && planned_fused == try_fused;
    has_error = s != nullptr;
    if (!warm) {
      codes.clear();
      dense.clear();
      folded.clear();
#ifdef BAGEL_GEMMUL8_PACKED
      if (ops.fast && ops.h >= 12 && ops.h <= 14 && n <= 4096) exponents.resize(size_t(n) * q);
#endif
      if (s) sc.resize(size_t(n) * occ);
      ops.work.clear();
      ops.tmp.clear();
      half.clear();
      size_t elements, scratch = 0, rhs = 0;
      planned_fused = try_fused;
      fused_cols = 0;
      full_gram = false;
#ifdef BAGEL_RHF_IMMA
      // The first build supplies all L exponents. Subsequent builds can
      // consume the original triangle directly, even for streamed slabs.
      if (try_fused) {
        if (occ <= 32 && fused::supported<32, 4>()) fused_cols = 32;
        else if (occ > 32 && occ <= 64 && fused::supported<64, 2>()) fused_cols = 64;
        else if (occ > 64 && fused::supported<96, 4>()) fused_cols = 96;
        if (fused_cols) rhs = fused::rhs_bytes(n, fused_cols);
      }
#endif
      for (;;) {
        elements = size_t(width) * n * occ;
        if (native_exchange) {
          const size_t buffers = 2 * elements + width * nn + stride;
          if (traffic.live + sizeof(double) * buffers <= ops.limit) break;
          if (width == 1) throw runtime_error("Insufficient FP64 slab workspace");
          do {
            --width;
          } while (resident < q && resident % width);
          continue;
        }
        auto sizes = transform(width, nullptr, nullptr, false);
        // Cache only complete, fixed-shape A panels. Never reuse the B
        // encoding, which changes with each occupied subspace.
        code_bytes = (size_t(sizes.at(1)) + 255) & ~size_t(255);
#ifdef BAGEL_GEMMUL8_PACKED
        pitch = ops.fast ? encoding_stride(n, n * width, ops.h, size_t(sizes.at(1))) : 0;
#endif
        int rows = std::min(65536, width * occ);
        size_t gram = size_t(gemmul8::syrk<double>(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, n, rows, &scale, half.p,
                                                   width * occ, &zero, k, n, ops.k, ops.fast, nullptr)
                                 .at(0));
        scratch = std::max(rhs ? rhs : size_t(sizes.at(0)) + (pitch ? 256 : 0), gram);
        if (!code_bytes || !scratch) throw runtime_error("Invalid pipeline workspace query");
        const size_t buffers = (rhs ? 1 : 2) * elements + (pitch || rhs ? 1 : width) * nn + stride;
        if (traffic.live + scratch + rhs + sizeof(double) * buffers <= ops.limit) {
          // A small, single-panel Gram matrix can reuse the GEMM module
          // already loaded by the half-transform. Avoid loading a separate
          // triangular reconstruction module for a few output tiles. Keep
          // the requested moduli, K order and original workspace bound.
          if (width == q && n <= 128 && width * occ <= 65536 && ops.fast && ops.k != 12) {
            const auto full = gemmul8::gemm<double>(h, CUBLAS_OP_T, CUBLAS_OP_N, n, n, rows,
                &scale, half.p, rows, half.p, rows, &zero, k, n, ops.k, ops.fast, nullptr).at(0);
            full_gram = full > 0 && full <= scratch;
          }
          break;
        }
        if (width == 1) throw runtime_error("Insufficient Ozaki II slab workspace");
        // Ensure no panel crosses the GPU/host boundary.
        do {
          --width;
        } while (resident < q && resident % width);
      }
      dense.resize((pitch || rhs ? 1 : width) * nn);
      if (!rhs) ops.tmp.resize(elements);
      half.resize(elements);
      folded.resize(stride);
      ops.work.resize(scratch);
      cached = !native_exchange && !rhs && scale == 1.
                 ? int(std::min<size_t>(q / width, (ops.limit - traffic.live) / code_bytes)) : 0;
      codes.resize(rhs ? rhs : size_t(cached) * code_bytes);
      rank = occ;
      if (profile)
        std::cout << "  CUDA_CODEC rank=" << rank << " cached_aux=" << cached * width << " code_bytes=" << codes.count
                  << " encoded_ld=" << pitch << " fused_cols=" << fused_cols
                  << " full_gram=" << full_gram << std::endl;
    }
    fold<<<(active + 255) / 256, 256>>>(d, ij.p, n, active, folded.p);
    start.record();
    start.wait(coulomb.s);
    if (s) check(cublasDgemm(jblas.h, CUBLAS_OP_N, CUBLAS_OP_N, n, occ, n, &one, s, n, c, n, &zero, sc.p, n));
#ifdef BAGEL_RHF_IMMA
    if (fused_cols) {
      fused::prepare(n, occ, fused_cols, c, ops.work.p, codes.p);
      check(cudaGetLastError());
    }
#endif
    // Distribute host slabs throughout the iteration. A tail of consecutive
    // host slabs would expose DMA and CPU copies once the ring is full.
    const int total = (q + width - 1) / width, local = resident == q ? total : resident / width;
    const int spilled = total - local;
    auto fetch = [&](int p, int rows, Stage* slot) {
      size_t bytes = size_t(rows) * stride * 8;
      const double* src = host.data() + size_t(p - resident) * stride;
      if (!registered) {
        if (slot->ready.e) check(cudaEventSynchronize(slot->ready.e));
        std::memcpy(slot->pinned.ptr, src, bytes);
        src = slot->pinned.ptr;
      }
      slot->consumed.wait(transfers.s);
      slot->projected.wait(transfers.s);
      check(cudaMemcpyAsync(slot->data.p, src, bytes, cudaMemcpyHostToDevice, transfers.s));
      traffic.h2d += bytes;
      slot->ready.record(transfers.s);
    };
    // Issue the first registered DMA ahead of local work and center
    // host panels in their intervals to cover the startup latency.
    const bool lookahead = registered && spilled && local > 0;
    if (lookahead) fetch(resident, std::min(width, q - resident), &stage[0]);
    for (int step = 0; step < total; ++step) {
      auto count = [&](int i) { return int((size_t(i) * spilled + (lookahead ? total / 2 : total - 1)) / total); };
      const int sent = count(step);
      const int p = (count(step + 1) > sent ? local + sent : step - sent) * width;
      const int rows = std::min(width, q - p);
      const double* a;
      Stage* slot = nullptr;
      if (p < resident)
        a = packed.p + size_t(p) * stride;
      else {
        slot = &stage[((p - resident) / width) % 2];
        if (!lookahead || p != resident) fetch(p, rows, slot);
        slot->ready.wait(coulomb.s);
        slot->ready.wait();
        a = slot->data.p;
      }
      // J and K read the same slab but have no mutual dependency.
      check(cublasDgemv(jblas.h, CUBLAS_OP_T, active, rows, &one, a, stride, folded.p, 1, &zero, rho + p, 1));
      check(cublasDgemv(jblas.h, CUBLAS_OP_N, active, rows, &one, a, stride, rho + p, 1, step ? &one : &zero, j, 1));
      if (slot) slot->projected.record(coulomb.s);
#ifdef BAGEL_RHF_IMMA
      if (fused_cols) {
        const int16_t* shifts = exponents.p + size_t(p) * n;
        if (fused_cols == 32)
          fused::direct<32, 4>(n, rows, occ, a, stride, map.p, shifts, codes.p, half.p);
        else if (fused_cols == 64)
          fused::direct<64, 2>(n, rows, occ, a, stride, map.p, shifts, codes.p, half.p);
        else
          fused::direct<96, 4>(n, rows, occ, a, stride, map.p, shifts, codes.p, half.p);
        check(cudaGetLastError());
        if (slot) slot->consumed.record();
      } else
#endif
      {
        void* cache = p / width < cached ? codes.p + size_t(p / width) * code_bytes : nullptr;
        bool reuse = cache && warm;
        auto scratch = ops.work.p;
#ifdef BAGEL_GEMMUL8_PACKED
        if (!reuse && pitch) {
          if (!cache) {
            cache = scratch;
            // Use the A part of the caller workspace for a non-resident slab.
            scratch += code_bytes;
          }
          encode(a, stride, map.p, n, n * rows, pitch, ops.h, cache, exponents.p + size_t(p) * n, scaled);
          check(cudaGetLastError());
          reuse = true;
        }
#endif
        if (!reuse) inflate<<<dim3((n + 31) / 32, (n + 31) / 32, rows), dim3(32, 8)>>>(a, stride, map.p, n, dense.p);
        if (slot) slot->consumed.record();
        if (native_exchange) {
          check(cublasDgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, n*rows, occ, n, &one, dense.p, n,
                            c, n, &zero, ops.tmp.p, n*rows));
        } else {
          transform(rows, scratch, cache, reuse);
        }
        transpose_blocks<<<dim3((n + 31) / 32, (rows + 31) / 32, occ), dim3(32, 8)>>>(ops.tmp.p, half.p, n, rows, rows);
        check(cudaGetLastError());
      }
      if (native_exchange)
        check(cublasDsyrk(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, n, rows*occ, &scale, half.p, rows*occ,
                          step ? &one : &zero, k, n));
      else if (full_gram)
        gemmul8::gemm<double>(h, CUBLAS_OP_T, CUBLAS_OP_N, n, n, rows*occ, &scale, half.p, rows*occ,
                              half.p, rows*occ, &zero, k, n, ops.k, ops.fast, ops.work.p);
      else if (!(ops.fast && ops.k == 12 &&
            bagel::gpu::rhf_gram::run(h, n, rows * occ, half.p, k, scale, step != 0, ops.work.p, ops.work.count)))
        ops.gram(h, n, rows * occ, half.p, k, scale, step != 0);
    }
    scaled = fused_cols || pitch;
    finish.record(coulomb.s);
    finish.wait();
    assemble<<<(nn + 255) / 256, 256>>>(n, map.p, hcore, j, k, f);
    if (s) {
      // R = FDS - SDF = 2 [(FC)(SC)^T - ((FC)(SC)^T)^T].
      // J, K and the H scratch are dead after assembly. Reuse their storage.
      const double two = 2., minus = -2.;
      check(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, occ, n, &one, f, n, c, n, &zero, j, n));
      check(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, n, n, occ, &one, j, n, sc.p, n, &zero, k, n));
      check(cublasDgeam(h, CUBLAS_OP_N, CUBLAS_OP_T, n, n, &two, k, n, &minus, k, n, error ? error : dense.p, n));
    }
    check(cudaGetLastError());
    return width;
  }
};
}  // namespace oz2
