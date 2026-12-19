// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// Five balanced integer digits. The 12- and 13-plane products have
// different bit counts, but use the same carry and centering rules.
namespace bagel::gpu::oz2 {
namespace tree=gm::undo_scaling::crt;
template<int Mods> struct BalancedCRT {
  static_assert(Mods==12 || Mods==13);
  using Moduli=gm::undo_scaling::crt_moduli<i8,Mods,false>;
  using Wide=__int128;
  static constexpr Wide modulus=tree::constant_value(tree::product<Moduli>(0,Mods));
  static constexpr int bits=Mods==12 ? 20 : 21, base=1<<bits, mask=base-1;
  static constexpr int power=Mods==12 ? 94 : 102;
  static_assert(modulus>=(Wide(1)<<power) && modulus<(Wide(1)<<(power+1)) && modulus%256==0);

  // c_i is one modulo m_i and zero at all other moduli. The last column
  // subtracts a multiple of M. Use five balanced radix-2^bits digits so each
  // column sum, INCLUDING the correction and carry, fits a signed int.
  static constexpr Wide term(int i) {
    if (i==Mods) return -modulus;
    const int m=Moduli::get(i);
    const Wide a=modulus/m;
    const Wide v=a*tree::constant_inverse(a,m);
    return v>modulus/2 ? v-modulus : v;
  }
  static constexpr int digit(int i,int j) {
    Wide v=term(i);
    for (int t=0;t<j;++t) v=(v+base/2)>>bits;
    return int((v+base/2)&mask)-base/2;
  }
  static constexpr bool bounded() {
    for (int i=0;i<=Mods;++i) {
      Wide v=0;
      for (int j=4;j>=0;--j) v=v*base+digit(i,j);
      if (v!=term(i)) return false;
    }
    for (int j=0;j<5;++j) {
      long long bound=1LL<<(31-bits); // Max carry from a signed 32-bit sum.
      for (int i=0;i<=Mods;++i) {
        int d=digit(i,j);
        bound+=(i==Mods ? (64*Mods+1LL) : 128LL)*(d<0 ? -d : d);
      }
      if (bound>2147483647) return false;
    }
    return true;
  }
  template<int I,int J> inline static constexpr int coefficient=digit(I,J);

  template<int I=0>
  __device__ __forceinline__ static void accumulate(int (&z)[5],const int8_t* x,int stride) {
    const int a=x[I*stride];
    z[0]+=coefficient<I,0>*a;
    z[1]+=coefficient<I,1>*a;
    z[2]+=coefficient<I,2>*a;
    z[3]+=coefficient<I,3>*a;
    z[4]+=coefficient<I,4>*a;
    if constexpr (I+1<Mods) accumulate<I+1>(z,x,stride);
  }

  // The discarded four digits shift the quotient by less than
  // 128*Mods*base^4/M (<0.094 for 12, <0.007 for 13). Truncating the
  // reciprocal costs at most 2^31/2^45. After rounding, |q| <= 64*Mods+1
  // and one correction suffices, including ties at half the modulus.
  static constexpr int shift=Mods==12 ? 13 : 16;
  static constexpr int inv=int((Wide(1)<<(4*bits+32+shift-8))/(modulus>>8));
  static_assert(inv>0);
  __device__ __forceinline__ static double reconstruct(const int8_t* x,int stride) {
    int z[5]={};
    accumulate(z,x,stride);
    const int q=(__mulhi(z[4],inv)+(1<<(shift-1)))>>shift;
    z[0]+=q*coefficient<Mods,0>;
    z[1]+=q*coefficient<Mods,1>+(z[0]>>bits);
    z[2]+=q*coefficient<Mods,2>+(z[1]>>bits);
    z[3]+=q*coefficient<Mods,3>+(z[2]>>bits);
    z[4]+=q*coefficient<Mods,4>+(z[3]>>bits);

    // Split at bit 50. Both signed high and unsigned low convert exactly
    // to FP64 after centering into (-M/2, M/2]. Round only once via FMA.
    constexpr long long low=(1LL<<50)-1;
    long long hi=z[4]*(1LL<<(4*bits-50))+(z[3]&mask)*(1LL<<(3*bits-50))+((z[2]&mask)>>(50-2*bits));
    long long lo=(z[0]&mask)+(z[1]&mask)*(1LL<<bits)+(z[2]&((1<<(50-2*bits))-1))*(1LL<<(2*bits));
    constexpr long long mh=modulus>>50, ml=modulus&low;
    constexpr long long hh=modulus>>51, hl=(modulus/2)&low;
    constexpr long long nh=(-modulus/2)>>50, nl=(-modulus/2)&low;
    if (hi>hh || (hi==hh && lo>hl)) {
      lo-=ml;
      hi-=mh+(lo<0);
    } else if (hi<nh || (hi==nh && lo<=nl)) {
      lo+=ml;
      hi+=mh+(lo>low);
    }
    return __fma_rn(__ll2double_rn(hi),0x1p50,__ll2double_rn(lo&low));
  }
};
static_assert(BalancedCRT<12>::bounded() && BalancedCRT<13>::bounded());
} // namespace bagel::gpu::oz2
