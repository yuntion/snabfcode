#include "NativePhysical.h"
#include "pass3/ParameterMILP.h"
#include <optional>
#include <set>
#include <tuple>

namespace snabf::native {
pass3::Solution searchNativeParameters(const NativeArithmeticProgram &p,
                                       const pass3::Options &requested) {
  pass3::validate(p.graph, requested);
  auto supported = requested;
  // The native materializer implements untruncated keys. Intersect this
  // capability with maxK for proposals; replay sees the original request.
  supported.maxK = 0;
  const ExactRational joinBudget = ExactRational(1) / (mpz_class(1) << 40);
  using Basis = std::tuple<int, std::vector<int64_t>, std::vector<int64_t>>;
  std::set<Basis> replayed; // k is zero throughout this backend.
  std::string firstRefusal;
  auto propose = [&](const pass3::Options &trial) -> std::optional<pass3::Solution> {
    pass3::Solution candidate;
    try {
      candidate = pass3::optimize(p.graph, trial);
    } catch (const std::exception &error) {
      if (llvm::StringRef(error.what()) != "Pass 3 infeasible under requested scale, precision and QP bounds")
        throw;
      return std::nullopt;
    }
    if (!replayed.emplace(candidate.scale, candidate.q, candidate.p).second)
      return std::nullopt;
    try {
      pass3::Solution verified;
      lowerNativePhysical(p, candidate, requested, joinBudget, nullptr, &verified);
      return verified;
    } catch (const std::invalid_argument &error) {
      if (firstRefusal.empty()) firstRefusal = error.what();
      return std::nullopt;
    }
  };

  // Preserve Pass 3's objective across the whole window first. Only a real
  // physical miss warrants searching the remaining deterministic strata.
  if (auto s = propose(supported)) return std::move(*s);
  if (!replayed.empty()) {
    for (int d = requested.minScale; d <= requested.maxScale; ++d) {
      const int lo = requested.alpha == 0 ? 1 : requested.alpha;
      const int hi = requested.alpha == 0 ? 2 : requested.alpha;
      for (int alpha = lo; alpha <= hi; ++alpha) {
        if (supported.minScale == d && supported.maxScale == d && supported.alpha == alpha) continue;
        auto trial = supported;
        trial.minScale = trial.maxScale = d;
        trial.alpha = alpha; // -1 remains legacy one-P, never an auto search.
        if (auto s = propose(trial)) return std::move(*s);
      }
    }
  }
  throw NativeParameterSearchExhausted("no admitted native candidate; physical_replays=" +
      std::to_string(replayed.size()) + "; " + (firstRefusal.empty() ?
      "Pass 3 infeasible under requested scale, precision and QP bounds" : firstRefusal));
}
} // namespace snabf::native
