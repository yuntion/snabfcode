#pragma once

#include "NativeLinalgImport.h"
#include "pass1/SubgroupTower.h"
#include <cstddef>
#include <span>
#include <string>

namespace snabf::native {
// N1 only: one ciphertext, one vector repeated contiguously across all E
// encoded slots. The CKKS rotation group has order N/2, not necessarily E.
struct PeriodicSingleDomain {
  unsigned logN = 0, encodedSlots = 0;
  bool valid() const;
};

struct NativeDiagonal {
  int64_t signedOffset;
  std::vector<uint64_t> rowBits; // One logical period, before BSGS adjustment.
};

struct NativeLinearProgram;
class BoundLinearRoute;
struct NativeMatvec {
  std::string resultID, weightID, inputID, outsID, outsKind, weightSHA256;
  unsigned elementBits = 0;
  std::map<unsigned, NativeDiagonal> diagonals; // Key: physical left rotation mod N/2.
  std::vector<SubgroupRoute> candidates;        // Pass 1 candidates, not a selection.
  // Spatial rows are already mapped to one physical period.
  std::vector<double> initialAccumulator;
  std::vector<unsigned> inputSlots, outputSlots;
  unsigned outsElementBits = 0;
  std::vector<uint64_t> sourceOutsBits;
  double weightRoundingL1 = 0, biasRounding = 0;
  const std::string &operatorSHA256() const { return operatorDigest; }
private:
  std::string operatorDigest, bindingDigest;
  friend mlir::LogicalResult appendLinearSite(NativeLinearProgram &, NativeMatvec &&, unsigned);
  friend mlir::LogicalResult verifyLinearSite(const NativeLinearProgram &, size_t);
};

struct NativeLinearProgram {
  PeriodicSingleDomain domain{};
  unsigned width = 0;
  llvm::json::Object inspection; // Unmodified C-1 receipt; SSA IDs are scoped to it.
  std::vector<NativeMatvec> matvecs;

  // Expand a specific candidate's inverse-giant-adjusted public mask into
  // exactly E caller-owned words. f32 words are zero-extended, never promoted.
  mlir::LogicalResult materializeMask(size_t site, size_t candidate, size_t term,
                                      std::span<uint64_t> bits) const;
private:
  std::string inspectionDigest;
  void sealInspection();
  friend mlir::LogicalResult verifyLinearSourceBindings(const NativeLinearProgram &);
  friend mlir::LogicalResult deriveNativeLinear(llvm::StringRef, llvm::StringRef, llvm::StringRef,
                                               PeriodicSingleDomain, NativeLinearProgram &, llvm::raw_ostream &);
};

// One parse of the supplied bytes. On any source/domain failure, leave out
// untouched. No receipt input, CKKS parameters, pricing or HEIR dependency.
mlir::LogicalResult deriveNativeLinear(llvm::StringRef sourceBytes, llvm::StringRef sourceName,
                                      llvm::StringRef specBytes, PeriodicSingleDomain domain,
                                      NativeLinearProgram &out, llvm::raw_ostream &diagnostics);
// Consumes the inspection. Default-constructed or already consumed results
// cannot produce a detached receipt.
mlir::FailureOr<llvm::json::Object> takeNativeLinearReceipt(NativeLinearProgram &&program);
// Opt-in v2: the v1 CLI receipt remains wire-compatible.
mlir::FailureOr<llvm::json::Object> takeNativeLinearContractReceipt(NativeLinearProgram &&);

} // namespace snabf::native
