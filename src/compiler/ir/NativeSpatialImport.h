#pragma once

#include "NativeLinalgImport.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "mlir/IR/DialectRegistry.h"
#include <vector>
namespace mlir { class Operation; }

namespace snabf::native {
struct Source;
struct NativeArithmeticProgram;
struct NativeMatvec;
struct NativeLinearProgram;
using CheckedSpatial = llvm::function_ref<mlir::LogicalResult(NativeMatvec &&)>;
void registerSpatialSource(mlir::DialectRegistry &);
bool isSpatialSource(mlir::Operation *);
mlir::LogicalResult inspectSpatial(const Source &, mlir::Operation *, unsigned period,
    llvm::StringRef input, llvm::StringRef outs, llvm::StringRef site,
    llvm::json::Object &node, CheckedSpatial);
mlir::LogicalResult routeSpatial(NativeLinearProgram &, NativeMatvec &&);
void annotateSpatialGains(NativeArithmeticProgram &, int entrance, size_t first, int rescaled);
void bindSpatialWitness(const NativeLinearProgram &, llvm::json::Object &plan);
double publicMagnitude(const std::vector<double> &);
} // namespace snabf::native
