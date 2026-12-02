#pragma once
#include <gmpxx.h>

namespace snabf::encnoise::detail {
inline bool strictCentered(const mpq_class &bound,const mpq_class &q) {
  if (bound<0 || q<=2 || q.get_den()!=1) return false;
  const mpz_class integer=bound.get_num()/bound.get_den();
  // v6.2.0 PolyToBigintCentered maps +floor(q/2) to -(floor(q/2)+1).
  return 2*bound<q && 2*integer<q-1;
}
} // namespace snabf::encnoise::detail
