#pragma once

#include "NativeLinearRoute.h"
#include "pass2/CompositePolyDP.h"
#include "pass3/GadgetNoiseContract.h"
#include <set>
#include <stdexcept>

namespace snabf::native {
// One periodic ciphertext; Pass 1 is priced in work/key counts, not time.
struct ArithmeticOptions {
  PeriodicSingleDomain domain;
  int qCount = 8;
  double activationTolerance = 0x1p-16;
  pass2::DPOptions polynomial;
  bool nativeRelu = false; // Allow a source-witnessed ReLU.
  bool requireReluWitness = false; // Opt-in historical audit, not a capability.
};

struct NativeArithmeticProgram {
  struct ReluSpan {
    std::string site;
    int entry, first, output;
    std::set<int> stageEnds;
  };
  NativeLinearProgram source;
  std::vector<size_t> routeIndices;
  std::vector<pass2::PolyCandidate> polynomials;
  std::vector<std::string> activationSites; // same indices as polynomials
  std::map<std::string,std::vector<pass2::PlanRange>> reluSlotDomains;
  std::vector<ReluSpan> reluSpans; // source/DAG-derived physical edge indices
  pass3::Graph graph;
  // Masks contain one inverse-giant-adjusted period. Coefficient/AddPlain
  // carry one signed binary64 operand; Pass 3 magnitude is not its value.
  std::map<int, std::vector<double>> publicOperands;
  std::map<std::string, int> sourceValues;
};

void configureNativeRelu(ArithmeticOptions &,pass3::Options &);
// Historical audit fixtures only. Neither search nor the checker selects a
// basis by comparing the source, its witness, or its parameters to these arms.
pass3::Solution nativeReluFixedBasis(const NativeArithmeticProgram &);
inline constexpr unsigned nativeReluArms=8;
pass3::Solution nativeReluBasis(const NativeArithmeticProgram &, unsigned arm);

// No disk receipts as inputs; failure leaves the destination unchanged.
mlir::LogicalResult deriveNativeArithmetic(llvm::StringRef bytes, llvm::StringRef sourceName,
    llvm::StringRef inputSpec, const ArithmeticOptions &, NativeArithmeticProgram &,
    llvm::raw_ostream &diagnostics);
class NativeParameterSearchExhausted : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};
// The physical replay, not merely the MILP proposal. Security-oracle approval
// for the returned exact Q/P remains a separate issuance requirement.
pass3::Solution searchNativeParameters(const NativeArithmeticProgram &, const pass3::Options &);

// Try distinct certified Pass 2 schedules against the unchanged Pass 3
// options. The frontier for a downstream activation depends on its parents.
// The budget limits attempts, not precision or security; never silently relax.
mlir::LogicalResult specializeNativeArithmetic(llvm::StringRef bytes, llvm::StringRef sourceName,
    llvm::StringRef inputSpec, const ArithmeticOptions &, const pass3::Options &, size_t maxAttempts,
    NativeArithmeticProgram &, pass3::Solution &, size_t &attempts, llvm::raw_ostream &diagnostics);
} // namespace snabf::native
