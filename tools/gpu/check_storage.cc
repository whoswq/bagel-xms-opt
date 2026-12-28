// SPDX-License-Identifier: GPL-3.0-or-later
// Host-only boundary checks. No CUDA toolkit or device required.
#include <src/df/cuda/storage.h>
#include <cassert>

using namespace bagel::gpu;

template<class F>
void must_throw(F fn) {
  try { fn(); }
  catch (const std::runtime_error&) { return; }
  assert(false);
}

int main() {
  const double benign[] = {1., -.1, -.1, 1.};
  const double amplified[] = {3000., -2999., -2999., 3000.};
  const double invalid[] = {std::numeric_limits<double>::quiet_NaN()};
  assert(!sensitive_whitener(whitening_roundoff(benign, 2)));
  assert(sensitive_whitener(whitening_roundoff(amplified, 2)));
  must_throw([&] { whitening_roundoff(invalid, 1); });
  Basis ao;
  ao.shells.push_back({{}, 1., 3, 1593, 0, 1});
  ao.shells.push_back({{}, 1., 0, 1600, 1, 1});
  const size_t row = 1600 * 1601 / 2 - 1593 * 1594 / 2;
  assert(largest_shell_row(ao) == row);
  const size_t pairs = 1601 * 1602 / 2;
  assert(integral_panel(pairs, row, row-1, 0, 100) == row);
  assert(integral_panel(pairs, row, 2*row, 2*100*sizeof(double), 100) == row+1);
  assert(integral_panel(pairs, row, row+1, 4000, 100) == row+1);
  must_throw([&] { integral_panel(row-1, row, row, 0, 100); });
  for (auto mode : {Storage::Auto, Storage::Dense, Storage::Packed, Storage::Stream, Storage::Direct})
    assert(parse_storage(storage_name(mode)) == mode);
  must_throw([] { parse_storage("typo"); });

  const size_t n = 128, q = 256, packed = n * (n+1) / 2 * q;
  const size_t fixed = q*q + 5*n*n, reserve = 2*n*n*64;
  const size_t minimum = fixed + reserve, host = packed * sizeof(double);
  auto plan = [&](size_t capacity, size_t ram) {
    return plan_storage(Storage::Auto, n, q, capacity, ram, false, false);
  };
  assert(plan(minimum + n*n*q, 0).mode == Storage::Dense);
  assert(plan(minimum + n*n*q - 1, 0).mode == Storage::Packed);
  assert(plan(minimum + packed, 0).device == packed);
  auto stream = plan(minimum + packed - 1, host);
  assert(stream.mode == Storage::Stream && stream.host == packed && stream.device == 0);
  assert(plan(minimum, host - 1).mode == Storage::Direct);
  assert(plan(minimum - 1, host).mode == Storage::Direct);
  must_throw([&] { plan(fixed, host); });
  must_throw([&] { plan_storage(Storage::Stream, n, q, minimum, host-1, false, false); });
  must_throw([&] { plan_storage(Storage::Dense, n, q, minimum, host, false, false); });
  must_throw([&] { plan_storage(Storage::Auto, n, q, minimum, host, false, true); });
  must_throw([&] { plan_storage(Storage::Auto, n, q, minimum, 0, true, false); });
  must_throw([&] { plan_storage(Storage::Direct, n, q, fixed+1, 0, false, false); });
  const size_t direct_i = fixed + 13*(n*n + n*(n+1)/2) + 2*n*q;
  assert(plan_storage(Storage::Direct,n,q,direct_i,0,false,false,0,13).panel == 13);
  must_throw([&] { plan_storage(Storage::Direct,n,q,direct_i-1,0,false,false,0,13); });
  const size_t g_row = 9*5000 - 9*8/2;
  assert(plan_storage(Storage::Packed,5000,q,size_t(1)<<34,0,false,false,g_row,13).columns == g_row);
}
