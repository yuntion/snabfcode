#include "NativePhysical.h"
#include "NativeLinearRouteNoise.h"
#include "pass3/ParameterMILP.h"
#include <optional>
#include <set>
#include <tuple>

namespace snabf::native {
pass3::Solution searchNativeParameters(const NativeArithmeticProgram &p,
                                       const pass3::Options &requested) {
  auto model = linearPass3NoiseView(p, requested);
  if (mlir::failed(model)) throw std::invalid_argument("invalid source-derived linear route evidence");
  pass3::validate(*model, requested);
  auto supported = requested;
  // The native materializer implements untruncated keys. Intersect this
  // capability with maxK for proposals; replay sees the original request.
  supported.maxK = 0;
  const ExactRational joinBudget = ExactRational(1) / (mpz_class(1) << 40);
  using Basis = std::tuple<int, std::vector<int64_t>, std::vector<int64_t>>;
  std::set<Basis> replayed; // k is zero throughout this backend.
  std::string firstRefusal;
  pass3::Solution verified;
  auto admit = [&](const pass3::Solution &candidate) {
    if (!replayed.emplace(candidate.scale, candidate.q, candidate.p).second)
      return false;
    try {
      lowerNativePhysical(p, candidate, requested, joinBudget, nullptr, &verified);
      return true;
    } catch (const std::invalid_argument &error) {
      if (firstRefusal.empty()) firstRefusal = error.what();
      return false;
    }
  };
  if (pass3::admitMaterialized(*model,supported,admit)) return verified;
  throw NativeParameterSearchExhausted("no admitted native candidate; physical_replays=" +
      std::to_string(replayed.size()) + "; " + (firstRefusal.empty() ?
      "Pass 3 infeasible under requested scale, precision and QP bounds" : firstRefusal));
}
} // namespace snabf::native
