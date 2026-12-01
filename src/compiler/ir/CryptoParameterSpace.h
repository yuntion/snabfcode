#pragma once

#include <cstdint>
#include <vector>
#include <utility>

namespace snabf::ir {

enum class SecretKind {
  UniformTernary, BalancedSparseTernary, SignedSparseTernary, DiscreteGaussian
};

enum class AttackModel { ClassicalRough, ClassicalMatzov, QuantumRough };

struct SecretDistSpec {
  SecretKind kind = SecretKind::UniformTernary;
  std::uint32_t hamming_weight = 0; // Sparse laws only, strictly between 0 and N.
  double gaussian_sigma = 0.0;      // Ideal discrete Gaussian width only.

  // For one real OR imaginary component X of s(z) at an odd root of X^N+1,
  // returns V with E exp(t X) <= exp(t^2 V/2) for every real t. This is an
  // unnormalized slot-component variance proxy, not a coefficient proxy or
  // standard deviation. Do NOT multiply it by N/2 again. It certifies no
  // joint independence between slots, components, or repeated uses of a key.
  // Sparse laws use uniform support: balanced has exactly h/2 signs of each
  // kind; signed has independent fair signs conditional on that support.
  // Gaussian denotes iid mass proportional to exp(-k^2/(2 sigma^2)) on Z,
  // not the bounded Lattigo sampler. A model bound is not runtime evidence.
  double canonicalSlotSubGaussianProxy(std::uint32_t n) const;
};

struct CryptoParameterSpace {
  std::vector<std::uint32_t> candidate_rings; // Caller-supplied, distinct degrees.
  std::uint32_t alpha_min = 1, alpha_max = 4;
  double prime_bits_min = 24.0, prime_bits_max = 60.0;
  std::uint32_t max_gadget_trunc_k = 8;
  SecretDistSpec secret_dist;
  double fresh_error_sigma = 3.2;
  double target_precision_bits = 12.0;
  double failure_budget_bits = 40.0;
  double security_target_bits = 128.0;
  AttackModel attack_model = AttackModel::ClassicalRough;

  // Invalid inputs to these operations throw std::invalid_argument.
  // Structural validity does not imply backend or estimator support.
  void validate() const;
  // Largest binary64 value <= 2^-target_precision_bits; rejects zero/underflow.
  double precisionTolerance() const;
  // Checks the full descriptor and membership in its declared search space.
  void requireRingAlpha(std::uint32_t n, std::uint32_t alpha) const;
  // Outward log2 enclosure of the *integer*, not of its binary64 conversion.
  bool admitsConcretePrimeWidth(std::uint64_t prime) const;
  std::pair<std::uint64_t,std::uint64_t> concreteWordInterval() const;
  // Necessary at evidence admission, NOT sufficient for a certificate. Only
  // checks compatibility of the declared sampler/attack profile with the
  // pinned runtime and estimator. Actual parameters, concrete attack costs,
  // and proof obligations must still be checked by the caller.
  void requireCurrentEvidenceProfile() const;
};

} // namespace snabf::ir
