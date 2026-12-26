// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/cc/triples_plan.h>
#include <src/cc/cuda/panels.cuh>
#include <src/util/cuda/runtime.cuh>
#include <src/util/cuda/resources.h>

#include <cmath>
#include <iostream>
#include <optional>

namespace bagel { namespace cc { namespace triples_detail {
namespace {

using namespace bagel::gpu;
constexpr int threads = 128;
constexpr int max_blocks = 64;
constexpr int max_batch = 1024;
static_assert(max_batch * (max_blocks * sizeof(double) + 30 * sizeof(double*) + sizeof(Job))
              <= (1ul << 20), "update triples_host_bytes staging bound");

// Compile the irregular tetrahedron into a compact, reusable work list.
// Consecutive threads usually traverse consecutive c for shared a and b.
__global__ void virtual_triples(int3* abc) {
  const int a = blockIdx.x + 1;
  for (int b = threadIdx.x; b <= a; b += blockDim.x) {
    const int offset = a * (a - 1) * (a + 4) / 6 + b * (b + 1) / 2;
    for (int c = 0; c <= b && c < a; ++c) abc[offset + c] = make_int3(a, b, c);
  }
}

__device__ double warp_sum(double x) {
  for (int d = 16; d > 0; d >>= 1) x += __shfl_down_sync(0xffffffffu, x, d);
  return x;
}

// No disconnected cube, permuted copy or denominator array. The six
// pair permutations remain in registers until the spin sum is reduced.
template<bool Fock>
__global__ void __launch_bounds__(threads, Fock ? 4 : 5)
energy_blocks(Arrays x, const Job* jobs, const int3* abc, int rows,
              const double* raw, double* partial, int group) {
  const auto& job = jobs[blockIdx.y];
  const int i = job.i, j = job.j, k = job.k;
  const int o = x.o, v = x.v;
  const double eo = x.eps[i] + x.eps[j] + x.eps[k];
  const double* w[6];
  const std::size_t unit = group == 1 ? std::size_t(v)*v*v : v;
  #pragma unroll
  for (int p = 0; p < 6; ++p) w[p] = raw + job.slot[p] * unit;
  double sum = 0.;
  for (int q = blockIdx.x * threads + threadIdx.x; q < rows; q += threads * gridDim.x) {
    const int3 r = abc[q];
    const int a = r.x, b = r.y, c = r.z;
    const double value = spin_sum<Fock>(o, v, i, j, k, a, b, c, w, x.t1, x.t2, x.ovov, x.fov, group);
    const double d = eo - x.eps[o+a] - x.eps[o+b] - x.eps[o+c];
    sum += ((a == b || b == c) ? .5 : 1.) * value / d;
  }
  __shared__ double warp[threads / 32];
  sum = warp_sum(sum);
  if (!(threadIdx.x % 32)) warp[threadIdx.x / 32] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    sum = warp_sum(threadIdx.x < threads / 32 ? warp[threadIdx.x] : 0.);
    if (!threadIdx.x)
      partial[blockIdx.y * gridDim.x + blockIdx.x] = ((i == j || j == k) ? 1. : 2.) * sum;
  }
}

// Transform the two repeatedly visited T2 views in one pass. The largest
// operand, ovvv, remains in its original layout. Only k may have padding.
__global__ void pack_amplitudes(Arrays x, int group, int padded, double* first, double* second) {
  const int o=x.o, v=x.v, vv=v*v;
  for (long long q=blockIdx.x*blockDim.x+threadIdx.x; q<1ll*o*padded*vv; q+=blockDim.x*gridDim.x) {
    const int c=q%v, b=q/v%v, k=q/vv%padded, m=q/vv/padded;
    first[q]=k<o ? x.t2[(k*o+m)*vv+b*v+c] : 0.;
    const long long row=(1ll*(k/group)*o+m)*v+b;
    second[(row*group+k%group)*v+c]=k<o ? x.t2[(m*o+k)*vv+b*v+c] : 0.;
  }
}

__global__ void pack_holes(Arrays x, double* dst) {
  const int o=x.o, ov=o*x.v;
  for (std::size_t q=blockIdx.x*blockDim.x+threadIdx.x; q<o*o*ov; q+=blockDim.x*gridDim.x) {
    const int m=q%o, ia=q/o%ov, j=q/o/ov;
    dst[q]=x.ovoo[(ia*o+j)*o+m];
  }
}

// The two contractions share W, accumulating the hole term in place.
void direct_product(cublasHandle_t handle,int o,int v,double** p,int stride,int n) {
  const double one=1., zero=0., minus=-1.;
  const int vv=v*v;
  check(cublasDgemmBatched(handle,CUBLAS_OP_T,CUBLAS_OP_N,v,vv,v,&one,
        p,v,p+stride,v,&zero,p+4*stride,v,n));
  check(cublasDgemmBatched(handle,CUBLAS_OP_N,CUBLAS_OP_N,vv,v,o,&minus,
        p+2*stride,o*vv,p+3*stride,o*o,&one,p+4*stride,vv,n));
}

// Probe identical complete products on current device data. Keep the
// result out of the energy and charge k padding to the grouped layout.
template<class Product>
double measure(Product product) {
  product();
  check(cudaDeviceSynchronize());
  const auto begin=Clock::now();
  product();
  check(cudaDeviceSynchronize());
  return std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
}

bool faster_group(const Arrays& x,cublasHandle_t handle,int group,int padded,
                  const double* a,const double* b,const double* g,double* raw,
                  std::optional<ozaki::Route>& route) {
  const int n=group*group*group,o=x.o,v=x.v,vv=v*v;
  const std::size_t cube=std::size_t(v)*vv;
  vector<double*> ptrs(5*n);
  for (int r=0;r<n;++r) {
    const int i=r/group%group,j=r/(group*group),k=r%group;
    ptrs[r]=const_cast<double*>(x.t2)+(k*o+j)*vv;
    ptrs[n+r]=const_cast<double*>(x.ovvv)+i*cube;
    ptrs[2*n+r]=const_cast<double*>(x.t2)+k*vv;
    ptrs[3*n+r]=const_cast<double*>(x.ovoo)+i*v*o*o+j*o;
    ptrs[4*n+r]=raw+r*cube;
  }
  Buffer<double*> device;
  device.upload(ptrs);
  const double direct=measure([&]{ direct_product(handle,o,v,device.p,n,n); });
  auto product=[&](ozaki::Route* candidate) {
    panel_product(handle,o,v,group*v,v,group*v,group,a,1ll*padded*vv,x.ovvv,
                  b,g,1ll*o*v*o,raw,candidate);
  };
  const double grouped=measure([&]{ product(nullptr); });
  double mixed=0.;
  if (route) {
    mixed=measure([&]{ product(&*route); });
    const auto& s=route->stats;
    std::cout<<"CCSD_T_PROBE moduli="<<ozaki::Policy::critical<<" mixed_ms="<<mixed
             <<" probes="<<s.ozaki_probes<<" rejected="<<s.ozaki_rejected
             <<" max_error="<<s.ozaki_error<<" scratch="<<route->bytes()<<'\n';
    if (!s.ozaki_calls || s.ozaki_rejected || !(mixed<.97*grouped)) route.reset();
    else route->stats={};
  }
  const bool take=(route ? mixed : grouped)*padded<.97*direct*o;
  std::cout<<"CCSD_T_TRIAL group="<<group<<" direct_ms="<<direct<<" grouped_ms="<<grouped
           <<" padded="<<padded<<" selected="<<take<<" mixed="<<(take && route)<<'\n';
  return take;
}

// W can be recycled after each group on the same stream. Only its FP64
// partials survive until the queue drains, then one warp reduces each job.
__global__ void finish_queue(const double* partial, int blocks, int count, double* result) {
  const int job=(blockIdx.x*blockDim.x+threadIdx.x)/32;
  if (job>=count) return;
  double sum=0.;
  for (int r=threadIdx.x%32;r<blocks;r+=32) sum+=partial[job*blocks+r];
  sum=warp_sum(sum);
  if (!(threadIdx.x%32)) result[job]=sum;
}

// Fully resident inputs need only the job list. Build the five pointer
// arrays on the device using the same generated permutation order as
// prepare(). Repeated labels name identical inputs and the same slot.
template<int P=0>
__device__ __forceinline__ void set_pointers(Arrays x, const Job& job, double* raw, double** ptrs, int pitch) {
  const int labels[]={job.i,job.j,job.k};
  constexpr int a=permutations[P][0], b=permutations[P][1], c=permutations[P][2];
  const int i=labels[a], j=labels[b], k=labels[c], slot=job.slot[P];
  const size_t v=x.v, o=x.o, vv=v*v;
  ptrs[slot]=const_cast<double*>(x.t2)+(k*o+j)*vv;
  ptrs[pitch+slot]=const_cast<double*>(x.ovvv)+i*v*vv;
  ptrs[2*pitch+slot]=const_cast<double*>(x.t2)+k*vv;
  ptrs[3*pitch+slot]=const_cast<double*>(x.ovoo)+i*v*o*o+j*o;
  ptrs[4*pitch+slot]=raw+slot*v*vv;
  if constexpr (P<5) set_pointers<P+1>(x,job,raw,ptrs,pitch);
}

__global__ void pointer_batch(Arrays x, const Job* jobs, int active, double* raw, double** ptrs, int pitch) {
  int q=blockIdx.x*blockDim.x+threadIdx.x;
  if (q<active) set_pointers(x,jobs[q],raw,ptrs,pitch);
}

template<bool Fock>
int two_waves() {
  int device=0,sms=0,resident=0;
  check(cudaGetDevice(&device));
  check(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device));
  check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,energy_blocks<Fock>,threads,0));
  return 2*sms*resident;
}

struct GroupTile {
  int begin, active, starts[3], target[6];
};
constexpr int queue_limit=2048;
static_assert(queue_limit*(sizeof(Job)+sizeof(GroupTile)+sizeof(double))<=(1ul<<20),
              "update triples_host_bytes staging bound");

// Retain the six ordered tiles for one sorted triple of groups. Equal
// groups share a tile. Each job's six offsets are in virtual rows.
template<bool Fock>
std::optional<double> grouped(const Arrays& x, cublasHandle_t handle, int group, int rows, int blocks,
               std::size_t borrowed,std::size_t available,bool mixed) {
  const int o=x.o, v=x.v, vv=v*v;
  const int padded=((o+group-1)/group)*group, jobs_per_tile=group*group*group;
  // For a full group aim for two waves of resident blocks, respecting
  // both the number of virtual rows and the register-limited occupancy.
  const int waves=two_waves<Fock>();
  if (waves>0) blocks=std::min(blocks,(waves+jobs_per_tile-1)/jobs_per_tile);
  const std::size_t cost=sizeof(Job)+(blocks+1)*sizeof(double);
  const int capacity=int(std::min<std::size_t>({available/cost,queue_limit,std::size_t(count(o))}));
  if (capacity<jobs_per_tile) return std::nullopt;
  const auto before=device_traffic();
  const std::size_t slab=std::size_t(o)*padded*vv;
  const std::size_t tile_words=std::size_t(jobs_per_tile)*vv*v;
  Buffer<> a(slab), b(slab), g(std::size_t(o)*o*o*v), raw(tile_words);
  Buffer<int3> abc(rows);
  Buffer<Job> jobs(capacity);
  Buffer<> partial(capacity*blocks), reduced(capacity);
  vector<Job> pending(capacity);
  vector<GroupTile> tiles(capacity);
  vector<double> result(capacity);
  pack_amplitudes<<<512,256>>>(x,group,padded,a.p,b.p);
  check(cudaGetLastError());
  pack_holes<<<256,256>>>(x,g.p);
  check(cudaGetLastError());
  // Screen and validate each distinct stripe. We decide on throughput
  // for the complete pair of contractions, including all conversions.
  std::optional<ozaki::Route> route;
#ifndef BAGEL_GEMMUL8
  (void)mixed;
#else
  const auto scratch=mixed ? available-capacity*cost : 0;
  if (group*v>=128 && double(group*vv)*(group*vv)>=ozaki::Route::default_min_work && scratch)
    route.emplace(2,std::min(scratch,std::size_t(2)<<30),ozaki::Policy::critical);
#endif
  if (!faster_group(x,handle,group,padded,a.p,b.p,g.p,raw.p,route)) return std::nullopt;
  raw.resize(6*tile_words);
  virtual_triples<<<v-1,threads>>>(abc.p);
  check(cudaGetLastError());
  double energy=0.;
  int total=0, products=0, queued=0, groups=0, transfers=0;
  auto flush=[&]() {
    if (!queued) return;
    jobs.upload(pending.data(),queued);
    for (int r=0;r<groups;++r) {
      const auto& tile=tiles[r];
      for (int p=0;p<6;++p) {
        if (tile.target[p]<0) continue;
        const auto& order=permutations[p];
        const int i=tile.starts[order[0]],j=tile.starts[order[1]],k=tile.starts[order[2]];
        const int ni=std::min(group,o-i),nj=std::min(group,o-j);
        panel_product(handle,o,v,ni*v,v,group*v,nj,
                      a.p+(j*padded+k)*vv,1ll*padded*vv,x.ovvv+std::size_t(i)*vv*v,
                      b.p+k*o*vv,g.p+(j*o+i)*v*o,1ll*o*v*o,raw.p+std::size_t(tile.target[p])*v,
                      route && ni==group ? &*route : nullptr);
        products+=2*nj;
      }
      energy_blocks<Fock><<<dim3(blocks,tile.active),threads>>>(x,jobs.p+tile.begin,abc.p,rows,
                                                raw.p,partial.p+tile.begin*blocks,group);
      check(cudaGetLastError());
    }
    finish_queue<<<(queued*32+threads-1)/threads,threads>>>(partial.p,blocks,queued,reduced.p);
    check(cudaGetLastError());
    reduced.download(result.data(),queued);
    for (int q=0;q<queued;++q) energy+=result[q];
    total+=queued;
    ++transfers;
    groups=queued=0;
  };
  for (int ii=0; ii<o; ii+=group)
    for (int jj=0; jj<=ii; jj+=group)
      for (int kk=0; kk<=jj; kk+=group) {
        if (groups==capacity || (queued+jobs_per_tile>capacity && count(o)-total>capacity)) flush();
        auto& tile=tiles[groups];
        tile=GroupTile{queued,0,{ii,jj,kk},{}};
        const int* starts=tile.starts;
        int& active=tile.active;
        for (int i=ii; i<std::min(o,ii+group); ++i)
          for (int j=jj; j<=i && j<jj+group; ++j)
            for (int k=kk; k<=j && k<kk+group; ++k)
              if (i!=k) pending[queued+active++]=Job{i,j,k,{}};
        if (!active) continue;
        int offset[6], used=0;
        for (int p=0; p<6; ++p) {
          const auto& order=permutations[p];
          const int i=starts[order[0]], j=starts[order[1]], k=starts[order[2]];
          const int ni=std::min(group,o-i), nj=std::min(group,o-j);
          int prev=0;
          while (prev<p && (starts[permutations[prev][0]]!=i || starts[permutations[prev][1]]!=j))
            ++prev;
          if (prev<p) {
            offset[p]=offset[prev];
            tile.target[p]=-1;
          } else {
            tile.target[p]=offset[p]=used;
            used+=nj*ni*vv*group;
          }
          for (int q=0; q<active; ++q) {
            auto& job=pending[queued+q];
            const int labels[]={job.i,job.j,job.k};
            const int il=labels[order[0]]-i, jl=labels[order[1]]-j, kl=labels[order[2]]-k;
            job.slot[p]=offset[p]+(jl*ni+il)*vv*group+kl;
          }
        }
        queued+=active;
        ++groups;
      }
  flush();
  if (total!=count(o) || !std::isfinite(energy)) throw std::runtime_error("invalid_grouped_triples");
  cudaFuncAttributes attributes{};
  check(cudaFuncGetAttributes(&attributes, energy_blocks<Fock>));
  const auto after=device_traffic();
  std::cout << "CCSD_T_ROUTE backend=cuda order=jiabkc mode=resident borrowed_bytes=" << borrowed
            << " jobs=" << total << " group=" << group << " batch=" << jobs_per_tile << " panels=" << o
            << " queue=" << capacity << " transfers=" << transfers
            << " products=" << products << " blocks_per_job=" << blocks
            << " moduli=" << (route ? ozaki::Policy::critical : 0)
            << " int8_calls=" << (route ? route->stats.ozaki_calls : 0)
            << " reuse=" << (route ? route->stats.ozaki_reuse : 0)
            << " registers=" << attributes.numRegs << " local_bytes=" << attributes.localSizeBytes
            << " workspace_bytes=" << after.live - before.live
            << " h2d_bytes=" << after.h2d - before.h2d << " d2h_bytes=" << after.d2h - before.d2h << '\n';
  return energy;
}

template<bool Fock>
double run(const Arrays& x, std::size_t cap, double fraction, std::size_t borrowed,bool mixed) {
  const int o = x.o, v = x.v, vv = v * v;
  const int njobs = count(o), rows = count(v);
  const int blocks = std::min(max_blocks, (rows + threads - 1) / threads);
  const int width = o == 2 ? 3 : 6;
  const std::size_t cube = std::size_t(v) * vv, ov = o * v;
  const std::size_t base = (borrowed ? 0 : (o + v + ov * (1 + Fock + 2 * ov + o * o)) * sizeof(double))
                         + rows * sizeof(int3);
  const std::size_t panel = cube * sizeof(double);
  const std::size_t cost = width * (panel + 5 * sizeof(double*)) + sizeof(Job) + blocks * sizeof(double);
  Blas blas;
  check(cublasCreate(&blas.h));
  MemoryBudget memory{};
  check(cudaMemGetInfo(&memory.free, &memory.total));
  const auto budget = memory.remaining(fraction, borrowed, cap);
  if (borrowed && v>=48 && o>=8) {
    for (int group : {3,2}) {
      const int padded=((o+group-1)/group)*group;
      const std::size_t jobs=group*group*group;
      const std::size_t packing=std::size_t(o)*(2ul*padded*vv+o*o*v)*sizeof(double);
      const std::size_t work=jobs*6*panel;
      if (padded*10>o*11 || work>(4ul<<30) || base+packing+work>budget) continue;
      try {
        const auto energy=grouped<Fock>(x,blas.h,group,rows,blocks,borrowed,
                                         budget-base-packing-work,mixed);
        if (energy) return *energy;
      } catch (const std::runtime_error&) {
        if (cudaGetLastError()!=cudaErrorMemoryAllocation) throw;
        std::cout<<"CCSD_T_TRIAL group="<<group<<" selected=0 reason=device_allocation\n";
      }
      break;
    }
  }
  if (budget < base + (borrowed ? 0 : std::min(o, 3) * panel) + cost)
    throw std::runtime_error("triples_workspace_limit");
  const bool resident = borrowed || budget >= base + o * panel + cost;
  const int panels = resident ? o : int((budget - base - cost) / panel);
  // Keep the most frequently reused low occupied indices and reserve
  // three replaceable panels for the current i,j,k in streaming mode.
  const int prefix = resident ? o : panels - 3;
  const auto room = budget - base - (borrowed ? 0 : panels * panel);
  const int batch = resident ? int(std::min<std::size_t>(
      {room / cost, std::max<std::size_t>(1, (256ul << 20) / cost),
       std::size_t(max_batch), std::size_t(njobs)})) : 1;
  const int capacity = width * batch;
  const auto before = device_traffic();
  Buffer<> eps, t1, t2, ovov, ovoo, fov, ovvv(borrowed ? 0 : panels * cube), raw(capacity * cube);
  Buffer<> partial(batch * blocks);
  Buffer<int3> abc(rows);
  Buffer<Job> jobs(batch);
  Buffer<double*> pointers(5 * capacity);
  // The resident solver lends us the converged tensors. A separate
  // CPU->GPU stage owns its buffers only after fallback or a split solve.
  Arrays device=x;
  if (!borrowed) {
    eps.upload(x.eps, o + v);
    t1.upload(x.t1, ov);
    t2.upload(x.t2, ov * ov);
    ovov.upload(x.ovov, ov * ov);
    ovoo.upload(x.ovoo, ov * o * o);
    if (Fock) fov.upload(x.fov, ov);
    if (prefix) ovvv.upload(x.ovvv, prefix * cube);
    device={o,v,eps.p,t1.p,t2.p,ovov.p,ovoo.p,ovvv.p,fov.p};
  }
  virtual_triples<<<v - 1, threads>>>(abc.p);
  check(cudaGetLastError());

  vector<Job> host_jobs(batch);
  vector<double*> ptrs(resident ? 0 : 5 * capacity);
  vector<double> result(batch);
  const int waves=two_waves<Fock>();
  int max_used=0;
  int cached[3] = {-1, -1, -1};
  std::size_t products = 0;
  double energy = 0.;
  for (int start = 0; start < njobs; start += batch) {
    const int active = std::min(njobs - start, batch);
    int n = 0;
    for (int q = 0; q < active; ++q) {
      host_jobs[q] = prepare(o, start + q, [&](int i, int j, int k) {
        if (resident) return n++;
        int slot = i;
        if (i >= prefix) {
          // first two indices change less frequently than the last one
          const int s = i > j && i > k ? 0 : (i < j && i < k ? 2 : 1);
          slot = prefix + s;
          if (cached[s] != i) {
            check(cudaMemcpy(ovvv.p + slot * cube, x.ovvv + i * cube, panel, cudaMemcpyHostToDevice));
            device_traffic().h2d += panel;
            cached[s] = i;
          }
        }
        ptrs[n] = const_cast<double*>(device.t2) + std::size_t(k * o + j) * vv;
        ptrs[capacity + n] = const_cast<double*>(device.ovvv) + slot * cube;
        ptrs[2 * capacity + n] = const_cast<double*>(device.t2) + k * vv;
        ptrs[3 * capacity + n] = const_cast<double*>(device.ovoo) + std::size_t(i) * v * o * o + j * o;
        ptrs[4 * capacity + n] = raw.p + n * cube;
        return n++;
      });
    }
    products += n;
    jobs.upload(host_jobs.data(), active);
    if (resident) {
      pointer_batch<<<(active+threads-1)/threads,threads>>>(device,jobs.p,active,raw.p,pointers.p,capacity);
      check(cudaGetLastError());
    } else pointers.upload(ptrs);
    direct_product(blas.h,o,v,pointers.p,capacity,n);
    const int used=waves>0 ? std::min(blocks,(waves+active-1)/active) : blocks;
    max_used=std::max(max_used,used);
    energy_blocks<Fock><<<dim3(used, active), threads>>>(device, jobs.p, abc.p, rows,
                                                          raw.p, partial.p, 1);
    check(cudaGetLastError());
    // W is dead on the current stream. Reuse it for the per-job sums.
    finish_queue<<<(active*32+threads-1)/threads,threads>>>(partial.p,used,active,raw.p);
    check(cudaGetLastError());
    raw.download(result.data(),active);
    for (int p=0;p<active;++p) energy+=result[p];
  }
  if (!std::isfinite(energy)) throw std::runtime_error("nonfinite_device_triples");
  cudaFuncAttributes attributes{};
  check(cudaFuncGetAttributes(&attributes, energy_blocks<Fock>));
  const auto after = device_traffic();
  std::cout << "CCSD_T_ROUTE backend=cuda order=ijkabc mode=" << (resident ? "resident" : "stream_ovvv")
            << " borrowed_bytes=" << borrowed << " jobs=" << njobs << " batch=" << batch << " panels=" << panels
            << " products=" << 2 * products << " blocks_per_job=" << max_used
            << " transfers=" << (njobs+batch-1)/batch
            << " registers=" << attributes.numRegs << " local_bytes=" << attributes.localSizeBytes
            << " workspace_bytes=" << after.live - before.live
            << " h2d_bytes=" << after.h2d - before.h2d << " d2h_bytes=" << after.d2h - before.d2h << '\n';
  return energy;
}

} // namespace

bool cuda_energy(const Arrays& input, std::size_t limit_bytes, double fraction, int device, double& energy,
                 std::size_t borrowed,bool mixed) {
  try {
    gpu::check(cudaSetDevice(device));
    energy = input.fov ? run<true>(input, limit_bytes, fraction, borrowed,mixed)
                       : run<false>(input, limit_bytes, fraction, borrowed,mixed);
    return true;
  } catch (const std::exception& error) {
    cudaGetLastError();
    std::cout << "CCSD_T_FALLBACK reason=" << error.what() << '\n';
    return false;
  }
}

} } }
