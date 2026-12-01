#include "CryptoParameterSpace.h"

#include <mpfr.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace snabf::ir {
namespace {

using Binary64 = std::numeric_limits<double>;
static_assert(Binary64::is_iec559 && Binary64::radix == 2 && Binary64::digits == 53 &&
              Binary64::min_exponent == -1021 && Binary64::max_exponent == 1024);

struct MpReal {
  mpfr_t x;
  MpReal() { mpfr_init2(x, 2 * Binary64::digits); }
  ~MpReal() { mpfr_clear(x); }
  MpReal(const MpReal &) = delete;
  MpReal &operator=(const MpReal &) = delete;
};

bool positiveFinite(double x) { return x > 0.0 && std::isfinite(x); }

void checkSecret(const SecretDistSpec &s, std::uint32_t n) {
  if (n < 2 || (n & (n - 1)) != 0)
    throw std::invalid_argument("ring degree must be a power of two >= 2");
  switch (s.kind) {
  case SecretKind::UniformTernary:
    if (s.hamming_weight != 0 || s.gaussian_sigma != 0.0)
      throw std::invalid_argument("uniform ternary requires zero hamming_weight and gaussian_sigma");
    return;
  case SecretKind::BalancedSparseTernary:
  case SecretKind::SignedSparseTernary:
    if (s.hamming_weight == 0 || s.hamming_weight >= n || s.gaussian_sigma != 0.0)
      throw std::invalid_argument("sparse ternary requires 0 < hamming_weight < N and zero gaussian_sigma");
    if (s.kind == SecretKind::BalancedSparseTernary && (s.hamming_weight & 1U))
      throw std::invalid_argument("balanced sparse ternary requires even hamming_weight");
    return;
  case SecretKind::DiscreteGaussian:
    if (s.hamming_weight != 0 || !positiveFinite(s.gaussian_sigma))
      throw std::invalid_argument("Gaussian secret requires zero hamming_weight and finite positive gaussian_sigma");
    return;
  }
  throw std::invalid_argument("unknown SecretKind");
}

} // namespace

double SecretDistSpec::canonicalSlotSubGaussianProxy(std::uint32_t n) const {
  checkSecret(*this, n);
  // a_j = Re(z^j) or Im(z^j). At every odd root, sum z^(2j) = 0, so
  // sum a_j^2 = N/2 for BOTH projections. No slot normalization is used.
  switch (kind) {
  case SecretKind::UniformTernary:
    // Centered iid coefficients in [-1,1]: Hoeffding's lemma gives proxy 1.
    // This bound does not depend on a floating sampler representing 1/3 exactly.
    return n / 2U;
  case SecretKind::SignedSparseTernary:
    // Conditional on the uniform h-subset S, the MGF is prod_{j in S} b_j,
    // b_j = cosh(t*a_j). Maclaurin's symmetric-means inequality bounds its
    // support average by (sum b_j/N)^h (no independent support indicators).
    // The cosh series gives b_j <= 1 + a_j^2*(cosh(t)-1); hence the mean
    // is <= cosh(t/2)^2 <= exp(t^2/4). Thus V = h/2, not N*h/4.
    return 0.5 * hamming_weight;
  case SecretKind::BalancedSparseTernary:
    // Pair the uniform support uniformly, then orient each pair by one fair
    // sign. By permutation symmetry this is uniform over all balanced words.
    // Conditional on the pairs, V <= sum (a_i-a_j)^2 <= 2*sum_{S} a_i^2
    // <= 2*min(h,N/2). This common bound survives averaging over the pairs.
    return 2.0 * std::min(hamming_weight, n / 2U);
  case SecretKind::DiscreteGaussian: {
    // Complete the square in the integer Gaussian MGF: the factor beyond
    // exp(sigma^2*t^2/2) is Z(sigma^2*t)/Z(0), Z(u)=sum_k exp(-(k-u)^2/(2*sigma^2)).
    // Poisson summation gives a cosine series for Z with nonnegative weights,
    // so Z(u) <= Z(0). Independence is part of this ideal coefficient law.
    // This proof says nothing about Lattigo's finite-precision bounded sampler.
    MpReal v;
    if (mpfr_set_d(v.x, gaussian_sigma, MPFR_RNDN) != 0)
      throw std::invalid_argument("gaussian_sigma outside MPFR exponent range");
    mpfr_sqr(v.x, v.x, MPFR_RNDU);
    mpfr_mul_ui(v.x, v.x, n / 2U, MPFR_RNDU);
    const double proxy = mpfr_get_d(v.x, MPFR_RNDU);
    if (!positiveFinite(proxy))
      throw std::invalid_argument("Gaussian slot-component proxy has no finite binary64 upper bound");
    return proxy;
  }
  }
  throw std::invalid_argument("unknown SecretKind");
}

double CryptoParameterSpace::precisionTolerance() const {
  if (!positiveFinite(target_precision_bits))
    throw std::invalid_argument("target_precision_bits must be finite and positive");
  // Below the smallest subnormal, not even directed rounding can return a
  // positive safe tolerance. This also rejects enormous inputs before exp2.
  if (target_precision_bits > Binary64::digits - Binary64::min_exponent)
    throw std::invalid_argument("precision tolerance has no positive binary64 lower bound");
  MpReal v;
  if (mpfr_set_d(v.x, -target_precision_bits, MPFR_RNDN) != 0)
    throw std::invalid_argument("target_precision_bits outside MPFR exponent range");
  mpfr_exp2(v.x, v.x, MPFR_RNDD);
  const double tolerance = mpfr_get_d(v.x, MPFR_RNDD);
  if (!positiveFinite(tolerance))
    throw std::invalid_argument("precision tolerance has no positive binary64 lower bound");
  return tolerance;
}

void CryptoParameterSpace::validate() const {
  if (candidate_rings.empty())
    throw std::invalid_argument("candidate_rings must not be empty");
  std::uint32_t seen = 0; // Each validated ring degree itself has just one set bit.
  for (auto n : candidate_rings) {
    (void)secret_dist.canonicalSlotSubGaussianProxy(n);
    if (seen & n)
      throw std::invalid_argument("duplicate degree in candidate_rings");
    seen |= n;
  }
  if (alpha_min == 0 || alpha_max < alpha_min)
    throw std::invalid_argument("require 1 <= alpha_min <= alpha_max");
  if (!positiveFinite(prime_bits_min) || !positiveFinite(prime_bits_max) ||
      prime_bits_max < prime_bits_min || prime_bits_max > std::numeric_limits<std::uint64_t>::digits)
    throw std::invalid_argument("invalid closed prime bit interval for a 64-bit RNS limb");
  // K=0 disables dropping limbs. Feasibility of K, alpha and this bit interval
  // depends on the concrete active Q/P basis, which is not part of a search space.
  if (!positiveFinite(fresh_error_sigma))
    throw std::invalid_argument("fresh_error_sigma must be finite and positive");
  (void)precisionTolerance();
  if (!positiveFinite(failure_budget_bits))
    throw std::invalid_argument("failure_budget_bits must be finite and positive");
  if (!positiveFinite(security_target_bits))
    throw std::invalid_argument("security_target_bits must be finite and positive");
  switch (attack_model) {
  case AttackModel::ClassicalRough:
  case AttackModel::ClassicalMatzov:
  case AttackModel::QuantumRough:
    return;
  }
  throw std::invalid_argument("unknown AttackModel");
}

void CryptoParameterSpace::requireRingAlpha(std::uint32_t n, std::uint32_t alpha) const {
  validate();
  if (std::find(candidate_rings.begin(), candidate_rings.end(), n) == candidate_rings.end())
    throw std::invalid_argument("ring not in candidate_rings");
  if (alpha < alpha_min || alpha > alpha_max)
    throw std::invalid_argument("alpha outside declared search interval");
}

std::pair<std::uint64_t,std::uint64_t> CryptoParameterSpace::concreteWordInterval() const {
  if (!(prime_bits_min>=0 && prime_bits_min<=prime_bits_max && prime_bits_max<64))
    throw std::invalid_argument("prime interval is not representable by native words");
  MpReal lo,hi;
  mpfr_set_d(lo.x,prime_bits_min,MPFR_RNDN);
  mpfr_set_d(hi.x,prime_bits_max,MPFR_RNDN);
  mpfr_exp2(lo.x,lo.x,MPFR_RNDU);
  mpfr_exp2(hi.x,hi.x,MPFR_RNDD);
  return {mpfr_get_uj(lo.x,MPFR_RNDU),mpfr_get_uj(hi.x,MPFR_RNDD)};
}

bool CryptoParameterSpace::admitsConcretePrimeWidth(std::uint64_t prime) const {
  if (prime < 2) return false;
  MpReal v, lower, upper;
  // Set high and low 32-bit limbs exactly even on LLP64.
  mpfr_set_ui(v.x, prime >> 32, MPFR_RNDN);
  mpfr_mul_2ui(v.x, v.x, 32, MPFR_RNDN);
  mpfr_add_ui(v.x, v.x, static_cast<std::uint32_t>(prime), MPFR_RNDN);
  mpfr_log2(lower.x, v.x, MPFR_RNDD);
  mpfr_log2(upper.x, v.x, MPFR_RNDU);
  return mpfr_cmp_d(lower.x, prime_bits_min) >= 0 && mpfr_cmp_d(upper.x, prime_bits_max) <= 0;
}

void CryptoParameterSpace::requireCurrentEvidenceProfile() const {
  validate();
  // Native security_cache.py: ND.Uniform(-1,1), ND.DiscreteGaussian(3.2),
  // LWE.estimate.rough with unbounded samples. The latter error law is the
  // estimator MODEL for runtime Xe{Sigma:3.2, Bound:19.2}, not a sampler proof.
  if (secret_dist.kind != SecretKind::UniformTernary)
    throw std::invalid_argument("no matching current security evidence profile for this secret law");
  if (fresh_error_sigma != 3.2)
    throw std::invalid_argument("no matching current runtime/estimator fresh error profile");
  if (attack_model != AttackModel::ClassicalRough)
    throw std::invalid_argument("no matching current security estimator for this attack model");
}

} // namespace snabf::ir
