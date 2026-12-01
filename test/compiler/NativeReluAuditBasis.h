#pragma once

#include "ir/NativeArithmetic.h"
#include "pass3/PrimeInstantiator.h"
#include <iterator>
#include <set>
#include <stdexcept>

namespace snabf::native::test {
// Frozen proposals for reproducing historical ReLU audits, not certificates.
inline constexpr unsigned nativeReluArms=8;

inline pass3::Solution nativeReluBasis(const NativeArithmeticProgram &p,unsigned arm) {
  if(!(!p.reluSlotDomains.empty() && p.graph.n==65536 && p.graph.levels==29)) throw std::invalid_argument("wrong fixed ReLU arm");
  struct Basis {int d,base,lowCount,low,p;};
  static constexpr Basis bases[]={{43,53,0,43,54},{44,51,0,44,55},{45,50,6,40,56},{46,50,8,40,54},
                                   {46,28,1,28,49},{47,25,1,25,49},{46,28,1,28,54},{47,25,1,25,54}};
  static_assert(std::size(bases)==nativeReluArms);if(!(arm<nativeReluArms)) throw std::invalid_argument("invalid native ReLU arm");
  auto a=bases[arm];pass3::Solution s; std::set<int64_t> used; s.scale=a.d; s.k.assign(p.graph.edges.size(),0);
  for(int i=0;i<p.graph.levels;++i){
    int bits=i==0?a.base:i<=a.lowCount?a.low:a.d;
    if(arm==5 && (i==2 || i==28))bits=38; // the two matvec mask/rescale levels
    if(arm==6 && (i==2 || i==28))bits=40;
    if(arm==7){if(i==2 || i==28)bits=38;if(i==3 || i==27)bits=42;}
    s.q.push_back(pass3::nearestPrime(p.graph.n,bits,used));
  }
  for(int i=0;i<2;++i)s.p.push_back(pass3::nearestPrime(p.graph.n,a.p,used));
  return s;
}

inline pass3::Solution nativeReluFixedBasis(const NativeArithmeticProgram &p) {
  return nativeReluBasis(p,0);
}
} // namespace snabf::native::test
