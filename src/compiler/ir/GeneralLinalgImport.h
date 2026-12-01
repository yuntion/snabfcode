#pragma once

#include "NativeLinearRoute.h"
#include <optional>

namespace snabf::native {

// Trusted handoff from a source checker, not an MLIR operation recognizer.
// The period is in physical lanes. Slot maps run from logical coordinates to lanes.
mlir::LogicalResult appendLinearSite(NativeLinearProgram &, NativeMatvec &&, unsigned period);
mlir::LogicalResult verifyLinearSite(const NativeLinearProgram &, size_t site);
mlir::LogicalResult verifyLinearSourceBindings(const NativeLinearProgram &);
std::optional<size_t> findLinearSite(const NativeLinearProgram &, llvm::StringRef resultID);

// An owning projection of the verified mask schedule. A later mutation of a
// caller's import record cannot change words in an already bound route.
class BoundLinearRoute {
public:
  mlir::LogicalResult materializeMask(size_t term, std::span<uint64_t> bits) const;
private:
  BoundLinearRoute(const NativeLinearProgram &p, size_t s, size_t c)
      : domain(p.domain), width(p.width), terms(p.matvecs[s].candidates[c].terms),
        diagonals(p.matvecs[s].diagonals) {}
  PeriodicSingleDomain domain;
  unsigned width;
  std::vector<RotationTerm> terms;
  std::map<unsigned, NativeDiagonal> diagonals;
  friend std::optional<BoundLinearRoute> bindLinearRoute(const NativeLinearProgram &, size_t, size_t);
};

std::optional<BoundLinearRoute> bindLinearRoute(const NativeLinearProgram &, size_t site,
                                               size_t candidate);
} // namespace snabf::native
