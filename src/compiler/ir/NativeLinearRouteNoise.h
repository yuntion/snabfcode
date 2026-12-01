#pragma once
#include "NativeArithmetic.h"

namespace snabf::native {
// Verify the emitted BSGS schedule and co-slot gains against each SSA site's
// typed contract. The scalar view retains all scalar transfer and fresh terms.
mlir::FailureOr<pass3::Graph> linearPass3NoiseView(const NativeArithmeticProgram &,
                                                  const pass3::Options &consumer);
} // namespace snabf::native
