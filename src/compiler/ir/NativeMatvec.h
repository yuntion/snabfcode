#pragma once
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"

namespace snabf::native::matvec {
enum class Operands { PlainPlain, CipherPlain, PlainCipher, CipherCipher };
struct Source {
  uint32_t rows, columns;
  mlir::StringAttr domain;
  mlir::FloatAttr absW, absX;
};
void registerDialects(mlir::DialectRegistry &);
bool matchesSource(mlir::ModuleOp);
mlir::FailureOr<Source> readSource(mlir::ModuleOp);
mlir::LogicalResult plan(mlir::ModuleOp, llvm::StringRef spaceFile, llvm::StringRef clientFile);
mlir::LogicalResult check(mlir::ModuleOp, llvm::StringRef auditFile);
mlir::LogicalResult dispatchSource(mlir::ModuleOp, llvm::StringRef policy, llvm::StringRef client,
                                   llvm::StringRef handoff);
}
