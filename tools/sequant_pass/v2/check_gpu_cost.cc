// SPDX-License-Identifier: GPL-3.0-or-later
// Synthetic devices for exercising the V2 search without a CUDA runtime.
#include "v2_cost.hpp"
#include <cassert>
#include <limits>

int main() {
  using namespace bagel::gpu::deci;
  smith_v2::CostHardwareProfile p;
  auto& h=p.device;
  const size_t room=size_t(1)<<30;
  auto test=[&](int moduli,size_t budget) {
    return plan_product(h,512,512,32769,moduli,budget,2048,1024);
  };
  assert(!p.gpu() && test(14,room).width==2048);
  h={64,600.,500.,120000.,2.,0};
  p.link_gbs=12.;
  assert(p.gpu());
  const auto fp=test(0,room), low=test(14,room);
  assert(!fp.encoded_width && fp.native_us==fp.best_us);
  assert(low.width>=2048 && low.encoded_width>=2048 && low.encoded_width<=16384);
  assert(low.encoding_bytes<=room && low.best_us<low.native_us);
  assert(low.pack_us==move_us(h,4096)+move_us(h,2048));
  assert(test(20,room).best_us>=low.best_us);
  assert(!test(14,1024).encoded_width && !test(13,room).encoded_width);
  assert(!plan_product(h,32,512,32769,14,room).encoded_width);
  assert(!plan_product(h,512,512,4095,14,room).encoded_width);
  h.int8_gops=100.;
  assert(!test(14,room).encoded_width);
  auto cost=[&]{return p.estimate_contract_ms(512,512,32769,2048,1024,0,true,true);};
  const double resident=cost();
  p.m_budget_bytes=1024;
  const double streamed=cost();
  assert(streamed>resident);
  p.link_gbs*=2;
  assert(cost()<streamed && cost()>resident);
  h.gb_s=std::numeric_limits<double>::infinity();
  assert(!p.gpu() && !test(14,room).encoded_width);
}
