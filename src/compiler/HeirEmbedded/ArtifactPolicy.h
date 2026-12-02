#pragma once
#include "ir/CryptoParameterSpace.h"
#include "mlir/IR/Builders.h"
namespace snabf::ckksartifact {
mlir::DictionaryAttr defaultPolicy(mlir::Builder &);
ir::CryptoParameterSpace readPolicy(mlir::DictionaryAttr);
}
