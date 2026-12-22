// SPDX-License-Identifier: GPL-3.0-or-later
#include "plan.h"
#include <cassert>
#include <iostream>

using namespace bagel::gpu;
int main() {
  using choice::Route;
  constexpr size_t MiB=1<<20;
  plan::CiPlan cfg{{80,6*MiB,760.,500.,0.,3.},100,50,20};
  const size_t df=8*100*(2*50*20+2*100);
  assert(choice::available(8*MiB,10*MiB,7*MiB,cfg,SIZE_MAX)==3*MiB-df);
  assert(choice::available(3*MiB,10*MiB,5*MiB,cfg,SIZE_MAX)==3*MiB-df);
  assert(choice::available(8*MiB,10*MiB,7*MiB,cfg,MiB)==MiB);
  assert(!choice::available(8*MiB,10*MiB,11*MiB,cfg,SIZE_MAX));
  assert(!choice::available(8*MiB,10*MiB,9*MiB,cfg,SIZE_MAX));
  auto route=[&](size_t room,int roots=3,int ne=10,size_t links=1652408,size_t shared=100*1024) {
    return choice::choose(cfg,10,ne,19404,roots,links,links,768*MiB,room,shared);
  };
  auto packed=route(4096*MiB);
  assert(packed.route==Route::pair && packed.reserve+packed.budget==4096*MiB);
  auto index=route(1024*MiB);
  assert(index.route==Route::split && index.reserve+index.budget==1024*MiB);
  assert(route(index.reserve).route==Route::split);
  assert(route(index.reserve-1).route==Route::decline);
  assert(route(4096*MiB,9).route==Route::native);
  assert(route(4096*MiB,3,9).route==Route::native);
  assert(route(4096*MiB,3,10,(1<<25)+1).route==Route::native);
  assert(route(4096*MiB,3,10,1652408,48*1024).route==Route::split);
  assert(choice::choose(cfg,6,6,175,3,4018,4018,130*MiB,200*MiB,100*1024).route==Route::native);
  assert(choice::choose(cfg,12,12,226512,3,33546596,33546596,8ULL<<30,12ULL<<30,100*1024).route==Route::split);
  assert(choice::choose(cfg,14,14,2760615,3,1,1,60ULL<<30,20ULL<<30,100*1024).route==Route::decline);
  const size_t exact=choice::packed_bytes(19404,3,159839936,24620540,639);
  assert(exact==4*159839936+14*24620540+8*19405+4+8*19404*3+8*639*639);
  assert(choice::fits(19404,55,3,159839936,24620540,639,exact));
  assert(!choice::fits(19404,55,3,159839936,24620540,639,exact-1));
  assert(!cfg.fits(19404,55,3,159839936,24620540,exact));
  assert(!choice::fits(19404,55,3,159839936,24620540,1025,SIZE_MAX));
  assert(!choice::fits(19404,78,3,159839936,24620540,639,SIZE_MAX));
  cfg.ao=1200; cfg.aux=3000; cfg.occupied=40;
  assert(route(choice::available(4096*MiB,4096*MiB,1024*MiB,cfg,SIZE_MAX)).route==Route::split);
  cfg.device.fp64=0.;
  assert(route(4096*MiB).route==Route::native);
  std::cout<<"CI route and budget checks passed\n";
}
