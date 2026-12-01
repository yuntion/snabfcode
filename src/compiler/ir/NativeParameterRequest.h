#pragma once
#include "CryptoParameterSpace.h"
#include "NativeArithmetic.h"
#include <map>

namespace snabf::native {
// Transport to the planner, not a security certificate. Each envelope is
// independently checked against concrete evidence at both public consumers.
struct NativeParameterRequest {
  std::shared_ptr<const ir::CryptoParameterSpace> space;
  std::string wire;
  std::map<uint32_t, int> cap;
  unsigned slots = 0;
  int qCount = 0, auxMargin = 0;
  bool wide = false;
};
NativeParameterRequest parseNativeParameterRequest(llvm::StringRef);
void specializeParameterRequest(const NativeParameterRequest &, llvm::StringRef source,
                               llvm::StringRef ports, pass3::Options &, NativeArithmeticProgram &,
                               pass3::Solution &, size_t &attempts);
} // namespace snabf::native
