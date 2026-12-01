#include "ir/CryptoParameterSpace.h"

#include <mpfr.h>

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using namespace snabf::ir;
using Limits = std::numeric_limits<double>;
constexpr double inf = Limits::infinity(), nan = Limits::quiet_NaN();

void check(bool ok, const char *why) {
  if (!ok) throw std::runtime_error(why);
}

template <class F> void rejects(F f, const char *why) {
  try { f(); } catch (const std::invalid_argument &) { return; }
  throw std::runtime_error(why);
}

CryptoParameterSpace space() {
  CryptoParameterSpace p;
  p.candidate_rings = {65536, 8, 1U << 31};
  return p;
}

void searchSpace() {
  rejects([] { CryptoParameterSpace{}.validate(); }, "empty search space accepted");
  auto p = space();
  p.validate();
  check(p.precisionTolerance() == 0x1p-12, "default precision");
  p.alpha_min = 6; p.alpha_max = 9;
  p.prime_bits_min = p.prime_bits_max = 52.25;
  p.max_gadget_trunc_k = 0;
  p.failure_budget_bits = 70.25; p.security_target_bits = 192.5;
  p.requireRingAlpha(1U << 31, 6);
  p.requireRingAlpha(8, 9);
  rejects([&] { p.requireRingAlpha(8, 5); }, "alpha below interval");
  rejects([&] { p.requireRingAlpha(8, 10); }, "alpha above interval");
  rejects([&] { p.requireRingAlpha(16, 7); }, "undeclared ring");
  for (auto bad : {0U, 1U, 6U, 8U}) {
    auto q = p; q.candidate_rings.push_back(bad);
    rejects([&] { q.requireRingAlpha(65536, 6); }, "invalid unselected/duplicate ring");
  }
  auto invalid = [&](auto change, const char *why) {
    auto q = p; change(q);
    rejects([&] { q.validate(); }, why);
  };
  invalid([](auto &q) { q.alpha_min = 0; }, "alpha zero");
  invalid([](auto &q) { q.alpha_max = q.alpha_min - 1; }, "reversed alpha");
  invalid([](auto &q) { q.prime_bits_max = q.prime_bits_min - 0.125; }, "reversed bits");
  invalid([](auto &q) { q.prime_bits_max = 65; }, "overwide RNS limb");
  invalid([](auto &q) { q.attack_model = static_cast<AttackModel>(-1); }, "unknown attack model");
  invalid([](auto &q) { q.secret_dist.kind = static_cast<SecretKind>(55); }, "unknown secret law");
  for (auto field : {&CryptoParameterSpace::prime_bits_min, &CryptoParameterSpace::prime_bits_max,
                     &CryptoParameterSpace::fresh_error_sigma, &CryptoParameterSpace::target_precision_bits,
                     &CryptoParameterSpace::failure_budget_bits, &CryptoParameterSpace::security_target_bits}) {
    for (double x : {0.0, -1.0, inf, -inf, nan})
      invalid([&](auto &q) { q.*field = x; }, "invalid real parameter");
  }
}

struct Reference {
  mpfr_t x;
  Reference() { mpfr_init2(x, 256); }
  ~Reference() { mpfr_clear(x); }
  Reference(const Reference &) = delete;
  Reference &operator=(const Reference &) = delete;
};

void precision() {
  auto p = space();
  auto tolerance = [&](double bits) { p.target_precision_bits = bits; return p.precisionTolerance(); };
  check(tolerance(12.5) == 0x1.6a09e667f3bccp-13, "fractional precision rounded up");
  check(tolerance(1022.0) == Limits::min(), "smallest normal tolerance");
  check(tolerance(1073.0) == 2 * Limits::denorm_min(), "subnormal tolerance");
  check(tolerance(1073.5) == Limits::denorm_min(), "subnormal floor rounded up");
  check(tolerance(1074.0) == Limits::denorm_min(), "smallest positive tolerance rejected");
  for (double b : {std::nextafter(1074.0, inf), 1075.0, Limits::max(), 0.0, -1.0, inf, nan}) {
    rejects([&] { tolerance(b); }, "invalid precision should not yield a tolerance");
    rejects([&] { p.validate(); }, "validate accepted unusable precision");
  }
  auto bracket = [&](double b) {
    double d = tolerance(b);
    Reference v;
    // Independent monotone oracle: log2(d) <= -b < log2(next(d)).
    mpfr_set_d(v.x, d, MPFR_RNDN); mpfr_log2(v.x, v.x, MPFR_RNDU);
    check(mpfr_cmp_d(v.x, -b) <= 0, "tolerance exceeds exact target");
    mpfr_set_d(v.x, std::nextafter(d, inf), MPFR_RNDN); mpfr_log2(v.x, v.x, MPFR_RNDD);
    check(mpfr_cmp_d(v.x, -b) > 0, "tolerance is not the greatest safe binary64");
  };
  for (double b : {Limits::denorm_min(), 0.5, 2.0, std::nextafter(12.0, inf),
                   757.125, 1022.125, std::nextafter(1074.0, 0.0), 1074.0}) bracket(b);
  for (int i = 1; i < 150; ++i) bracket((i * 977 % 17183) / 16.0);
}

void proxies() {
  using K = SecretKind;
  auto invalid = [](SecretDistSpec s, std::uint32_t n) {
    rejects([&] { s.canonicalSlotSubGaussianProxy(n); }, "invalid secret spec/ring accepted");
  };
  invalid({}, 0); invalid({}, 1); invalid({}, 7);
  invalid({K::UniformTernary, 1, 0}, 8); invalid({K::UniformTernary, 0, nan}, 8);
  for (auto k : {K::SignedSparseTernary, K::BalancedSparseTernary}) {
    for (auto h : {0U, 8U, 9U}) invalid({k, h, 0}, 8);
    invalid({k, 2, 3.2}, 8); invalid({k, 2, nan}, 8);
  }
  invalid({K::BalancedSparseTernary, 3, 0}, 8);
  invalid({K::DiscreteGaussian, 1, 3.2}, 8);
  for (double x : {0.0, -1.0, inf, -inf, nan}) invalid({K::DiscreteGaussian, 0, x}, 8);
  auto p = space(); p.secret_dist = {K::SignedSparseTernary, 9, 0};
  rejects([&] { p.requireRingAlpha(65536, 1); }, "h invalid on another candidate");
  check(SecretDistSpec{}.canonicalSlotSubGaussianProxy(32) == 16, "uniform slot normalization");
  check(SecretDistSpec{K::SignedSparseTernary, 3, 0}.canonicalSlotSubGaussianProxy(32) == 1.5,
        "fixed-weight signed slot normalization");
  check(SecretDistSpec{K::BalancedSparseTernary, 6, 0}.canonicalSlotSubGaussianProxy(8) == 8,
        "balanced dense-support normalization");
  // sigma is binary64-exact; its square requires at most 106 significand bits.
  for (double sigma : {Limits::denorm_min(), 0x1p-530, 0.1, 1.5, 3.2, 0x1p509}) {
    auto s = SecretDistSpec{K::DiscreteGaussian, 0, sigma};
    double v = s.canonicalSlotSubGaussianProxy(32);
    Reference exact;
    mpfr_set_d(exact.x, sigma, MPFR_RNDN);
    mpfr_sqr(exact.x, exact.x, MPFR_RNDN); mpfr_mul_2ui(exact.x, exact.x, 4, MPFR_RNDN);
    check(mpfr_cmp_d(exact.x, v) <= 0 && mpfr_cmp_d(exact.x, std::nextafter(v, 0.0)) > 0,
          "Gaussian proxy is not the upward-rounded sigma^2*N/2");
  }
  invalid({K::DiscreteGaussian, 0, 0x1p511}, 8);
  p.candidate_rings = {2, 8}; p.secret_dist = {K::DiscreteGaussian, 0, 0x1p511};
  rejects([&] { p.validate(); }, "overflow in a later ring was ignored");
}

// Small independent regression oracle. Enumerate words, not a construction
// with independent marginal support indicators. The analytic MGF proofs are
// in the implementation; this finite check cannot replace them.
void enumerateLaw(SecretDistSpec s, unsigned n, unsigned root, bool imaginary) {
  const long double pi = std::acos(-1.0L);
  std::vector<long double> a(n);
  unsigned words = 1;
  for (unsigned j = 0; j < n; ++j) {
    const auto angle = pi * root * j / n;
    a[j] = imaginary ? std::sin(angle) : std::cos(angle);
    words *= 3;
  }
  constexpr std::array<long double, 4> ts = {-2.0L, -0.25L, 0.25L, 2.0L};
  std::array<long double, ts.size()> mgfs{};
  long double mean = 0, second = 0;
  unsigned count = 0;
  for (unsigned word = 0; word < words; ++word) {
    unsigned id = word, plus = 0, minus = 0;
    long double x = 0;
    for (auto weight : a) {
      int d = static_cast<int>(id % 3) - 1; id /= 3;
      plus += (d == 1); minus += (d == -1); x += d * weight;
    }
    if (s.kind != SecretKind::UniformTernary && plus + minus != s.hamming_weight) continue;
    if (s.kind == SecretKind::BalancedSparseTernary && plus != minus) continue;
    ++count; mean += x; second += x * x;
    for (std::size_t i = 0; i < ts.size(); ++i) mgfs[i] += std::exp(ts[i] * x);
  }
  check(count != 0 && std::abs(mean / count) < 1e-12L, "enumerated law not centered");
  const double proxy = s.canonicalSlotSubGaussianProxy(n);
  check(second / count <= proxy + 1e-12L, "actual component variance exceeds proxy");
  for (std::size_t i = 0; i < ts.size(); ++i)
    check(std::log(mgfs[i] / count) <= ts[i] * ts[i] * proxy / 2 + 1e-12L, "slot MGF exceeds bound");
  if (s.kind == SecretKind::BalancedSparseTernary && n == 4 && root == 1 && !imaginary)
    check(std::abs(second / count - 7.0L / 6) < 1e-12L, "balanced counterexample to iid h/2 lost");
}

void evidenceProfile() {
  using K = SecretKind;
  auto p = space();
  p.requireCurrentEvidenceProfile();
  for (auto law : {SecretDistSpec{K::BalancedSparseTernary, 2, 0},
                   SecretDistSpec{K::SignedSparseTernary, 1, 0},
                   SecretDistSpec{K::DiscreteGaussian, 0, 3.2}}) {
    auto q = p; q.secret_dist = law; q.validate();
    rejects([&] { q.requireCurrentEvidenceProfile(); }, "ideal secret law treated as estimator evidence");
  }
  for (auto model : {AttackModel::ClassicalMatzov, AttackModel::QuantumRough}) {
    auto q = p; q.attack_model = model; q.validate();
    rejects([&] { q.requireCurrentEvidenceProfile(); }, "unavailable attack model admitted");
  }
  for (double sigma : {3.0, std::nextafter(3.2, 0.0), std::nextafter(3.2, inf)}) {
    auto q = p; q.fresh_error_sigma = sigma; q.validate();
    rejects([&] { q.requireCurrentEvidenceProfile(); }, "mismatched error profile admitted");
  }
  p.candidate_rings.clear();
  rejects([&] { p.requireCurrentEvidenceProfile(); }, "profile bypassed structural validation");
}
} // namespace

int main() {
  try {
    searchSpace(); precision(); proxies(); evidenceProfile();
    auto widths=space(); constexpr std::uint64_t center=std::uint64_t{1}<<55;
    widths.prime_bits_min=55; widths.prime_bits_max=56;
    if (static_cast<double>(center-1)!=static_cast<double>(center+1) ||
        widths.admitsConcretePrimeWidth(center-1) || !widths.admitsConcretePrimeWidth(center+1))
      throw std::runtime_error("integer lower width lost at binary64 collision");
    widths.prime_bits_min=54; widths.prime_bits_max=55;
    if (!widths.admitsConcretePrimeWidth(center-1) || widths.admitsConcretePrimeWidth(center+1) ||
        !widths.admitsConcretePrimeWidth(center) || widths.admitsConcretePrimeWidth(0))
      throw std::runtime_error("integer upper width lost at binary64 collision");
    for (unsigned n : {4U, 8U})
      for (unsigned r = 1; r < 2 * n; r += 2)
        for (bool im : {false, true})
          for (auto law : {SecretDistSpec{}, SecretDistSpec{SecretKind::SignedSparseTernary, 3, 0},
                           SecretDistSpec{SecretKind::BalancedSparseTernary, 2, 0}})
            enumerateLaw(law, n, r, im);
    std::cout << "CryptoParameterSpaceTest passed\n";
  } catch (const std::exception &e) {
    std::cerr << "CryptoParameterSpaceTest: " << e.what() << '\n'; return 1;
  }
}
