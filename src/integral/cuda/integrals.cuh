// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// Included inside bagel::gpu. Shared indexing and primitive screening.
constexpr double pi = 3.14159265358979323846;
__host__ __device__ inline size_t triangle(size_t i) {
  return i * (i + 1) / 2;
}
__device__ inline double sq(double a) {
  return a * a;
}
__device__ inline double bound(double p, double q, double product, double overlap) {
  return 16. * overlap * sqrt(sqrt(product * product * product)) / (sqrt(p + q) * p * q * sqrt(pi));
}
