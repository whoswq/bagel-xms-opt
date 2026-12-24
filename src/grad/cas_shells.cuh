// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/grad/cas_shells.h>

namespace bagel { namespace cas_response {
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
    ResponseNorm norm;
    norm.add(result.data(),reference,result.size());
    if (!norm.check_response(stage)) {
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
