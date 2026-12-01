#pragma once
#include <cstdint>
#include <set>
namespace snabf::pass3 {
bool prime(uint64_t n);
int64_t nearestPrime(int n, double bits, std::set<int64_t> &used);
// Returns zero if the declared interval contains no available NTT prime.
int64_t nearestAdmissiblePrime(int n,double bits,std::set<int64_t> &used,
                               uint64_t lower,uint64_t upper);
} // namespace snabf::pass3
