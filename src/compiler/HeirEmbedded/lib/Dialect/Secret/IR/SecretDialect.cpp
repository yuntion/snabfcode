// Modified for SN-ABF embedded CKKS. Original and adapted hashes: UPSTREAM.json.
#include "lib/Dialect/Secret/IR/SecretDialect.h"

// IWYU pragma: begin_keep
#include "lib/Dialect/Secret/IR/SecretTypes.h"
#include "llvm/ADT/TypeSwitch.h"            // from @llvm-project
#include "mlir/IR/Builders.h"               // from @llvm-project
#include "mlir/IR/DialectImplementation.h"  // from @llvm-project
// IWYU pragma: end_keep

#include "lib/Dialect/Secret/IR/SecretDialect.cpp.inc"
#define GET_TYPEDEF_CLASSES
#include "lib/Dialect/Secret/IR/SecretTypes.cpp.inc"

namespace mlir {
namespace heir {
namespace secret {

//===----------------------------------------------------------------------===//
// Secret dialect.
//===----------------------------------------------------------------------===//

// Dialect construction: there is one instance per context and it registers its
// operations, types, and interfaces here.
void SecretDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "lib/Dialect/Secret/IR/SecretTypes.cpp.inc"
      >();
}

}  // namespace secret
}  // namespace heir
}  // namespace mlir
