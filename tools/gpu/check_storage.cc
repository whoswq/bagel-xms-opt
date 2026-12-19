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
}
