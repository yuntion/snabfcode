#pragma once
#include "AffineIntervalAnalyzer.h"
#include "NativeArithmetic.h"

namespace snabf::native {
struct BilinearValue { int e; ir::affine::AffineIntervalAnalyzer::Value value; double approximation; };
BilinearValue lowerBilinear(NativeArithmeticProgram &, ir::affine::AffineIntervalAnalyzer &,
    const std::string &id, BilinearValue lhs, BilinearValue rhs);
} // namespace snabf::native
