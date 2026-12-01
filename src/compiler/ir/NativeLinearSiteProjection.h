#pragma once

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"

namespace snabf::pass3 { struct Solution; }
namespace snabf::native {
struct NativeArithmeticProgram;
void registerLinearSiteDialects(mlir::DialectRegistry &);
void writeLinearSiteProjection(mlir::ModuleOp, llvm::StringRef source,
    const NativeArithmeticProgram &, const pass3::Solution &, mlir::ArrayAttr sites);
void checkLinearSiteProjection(mlir::ModuleOp, llvm::StringRef source,
    const NativeArithmeticProgram &, const pass3::Solution &, mlir::ArrayAttr sites);
} // namespace snabf::native
