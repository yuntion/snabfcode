#pragma once
#include "lib/Dialect/CKKS/IR/CKKSAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "ir/EncMatvecNoise.h"
namespace snabf::ckksartifact {
inline constexpr char kExact[]="snabf.scale_exact";
inline constexpr char layout[]="snabf.periodic_diagonals.v1";
inline constexpr char contract[]="snabf.enc_matvec";
void registerDialects(mlir::DialectRegistry &);
bool isArtifact(mlir::ModuleOp);
mlir::LogicalResult checkInput(mlir::ModuleOp, mlir::heir::ckks::SchemeParamAttr,
                               encnoise::Request *reconstructed=nullptr);
}
