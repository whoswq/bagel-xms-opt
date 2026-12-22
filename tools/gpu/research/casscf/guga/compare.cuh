// SPDX-License-Identifier: GPL-3.0-or-later
// Shared fixed-vector checks and timings. Include after the CUDA runtime.
#pragma once
struct Norm {
  double a=0.,b=0.,d=0.;
  void add(double x,double y) {
    a+=x*x; b+=y*y; d+=(x-y)*(x-y);
  }
  double error() const {
    const double scale=std::max(std::sqrt(a),std::sqrt(b));
    if (!std::isfinite(a+b+d) || std::sqrt(d)>1.e-12*scale)
      throw runtime_error("Nonfinite or relative norm check failed");
    return scale ? std::sqrt(d)/scale : 0.;
  }
};

template<class T> vector<T> read(std::ifstream& file,size_t count) {
  vector<T> v(count);
  if (!file.read(reinterpret_cast<char*>(v.data()),count*sizeof(T))) throw runtime_error("Truncated input");
  return v;
}
template<class T> vector<T> host(const Buffer<T>& data) {
  vector<T> out(data.count);
  data.download(out.data(),out.size());
  return out;
}

template<class F> double event_ms(F run,int count) {
  cudaEvent_t begin,end;
  check(cudaEventCreate(&begin));
  check(cudaEventCreate(&end));
  check(cudaEventRecord(begin));
  for (int i=0;i<count;++i) run();
  check(cudaEventRecord(end));
  check(cudaEventSynchronize(end));
  float elapsed=0;
  check(cudaEventElapsedTime(&elapsed,begin,end));
  check(cudaEventDestroy(begin));
  check(cudaEventDestroy(end));
  return elapsed/count;
}

template<class F> double setup_ms(F run) {
  check(cudaDeviceSynchronize());
  const auto t=Clock::now();
  run();
  check(cudaDeviceSynchronize());
  return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
