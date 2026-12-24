// SPDX-License-Identifier: GPL-3.0-or-later
#include "schedule.h"
#include <cassert>

int main() {
  using namespace cold;
  constexpr size_t n=34763300, pair=16*n;
  const size_t device=2*GiB+35*pair;
  auto p=plan(n,5,105,105,device,GiB+55*pair);
  assert(p.resident==30 && p.capacity==75);
  p=plan(n,5,105,105,device,GiB+55*pair-1);
  assert(p.resident==30 && p.capacity==70);
  p=plan(n,5,105,105,device,GiB);
  assert(p.resident==30 && p.capacity==30);
  p=plan(n,5,105,105,device-pair,GiB+55*pair);
  assert(p.resident==25 && p.capacity==70);
  p=plan(n,5,105,105,device-15*pair,GiB+55*pair);
  assert(p.resident==15 && p.capacity==15);
  p=plan(1764,5,105,105,device,GiB);
  assert(p.resident==105 && p.capacity==105);
  for (int i=0;i<2;++i) {
    bool failed=false;
    try { plan(n,5,105,105,i ? 0 : device,i ? GiB : GiB-1); }
    catch (const bagel::gpu::CapacityError&) { failed=true; }
    assert(failed);
  }

  const Rates fast{1.e10,9.e9,2.4e10,2.3e10,1.9,16*GiB};
  const auto space=2*GiB+75*(pair/2);
  const Plan limit{30,75};
  auto a=schedule(n,5,limit,space,36*GiB,fast,5,25);
  assert(a.capacity==75 && a.q>a.h && a.pin_q && !a.pin_h);
  const Rates slow{1.e8,1.e8,1.e8,1.e8,1.9,0};
  a=schedule(n,5,limit,space,36*GiB,slow,5,25);
  assert(a.capacity==30 && !a.q && !a.h);
  auto pageable=fast;
  pageable.pin_bytes=0;
  a=schedule(n,5,limit,space,36*GiB,pageable,5,25);
  assert(!a.pin_q && !a.pin_h);
  for (int batch : {1,3,5}) {
    int previous=30;
    for (int pct=0;pct<=100;++pct) {
      a=schedule(n,5,limit,space,36*GiB,fast,batch,pct);
      assert(a.capacity>=previous && a.capacity<=75 && !(a.capacity%5));
      previous=a.capacity;
      if (a.capacity==30) continue;
      assert(a.seconds<=batch*fast.hc*pct/100.);
      assert(a.q>=5 && a.h>=5 && a.q+a.h+25<=75);
      assert(size_t(2*a.capacity-a.q-a.h)*(pair/2)+GiB<=36*GiB);
      assert(size_t((a.pin_q ? a.capacity-a.q : 0)+(a.pin_h ? a.capacity-a.h : 0))*
             (pair/2)<=fast.pin_bytes);
    }
  }
  setenv("GUGA_GPU_BYTES","19000000000",1);
  setenv("GUGA_GPU_RESERVE_BYTES","3221225472",1);
  assert(device_room(20*GiB,1000)==19000000000ull-1000-GiB);
  setenv("GUGA_HOST_RESERVE_BYTES","2147483648",1);
  assert(host_room(5*GiB)==4*GiB);
  setenv("GUGA_H2D_BPS","-1",1);
  try { setting("GUGA_H2D_BPS",0); assert(false); }
  catch (const std::invalid_argument&) {}
}
