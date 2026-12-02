// Modified for SN-ABF embedded CKKS. Original and adapted hashes: UPSTREAM.json.
#include "lib/Dialect/CKKS/IR/CKKSAttributes.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "lib/Dialect/CKKS/IR/CKKSEnums.h"
#include "mlir/IR/BuiltinAttributes.h"   // from @llvm-project
#include "mlir/IR/Diagnostics.h"         // from @llvm-project
#include "mlir/Support/LLVM.h"           // from @llvm-project
#include "mlir/Support/LogicalResult.h"  // from @llvm-project

namespace mlir {
namespace heir {
namespace ckks {

LogicalResult SchemeParamAttr::verify(
    function_ref<InFlightDiagnostic()> emitError, int logN, DenseI64ArrayAttr Q,
    DenseI64ArrayAttr P, int logDefaultScale, CKKSEncryptionType encryptionType,
    CKKSEncryptionTechnique encryptionTechnique,
    DenseI32ArrayAttr moduliPerLevel) {
  if (Q.empty()) {
    return emitError() << "Q must not be empty";
  }
  for (int64_t qi : Q.asArrayRef()) {
    if (qi <= 1) {
      return emitError() << "primes in Q must be > 1, got " << qi;
    }
  }
  if (moduliPerLevel) {
    int64_t totalModuli = 0;
    for (int32_t count : moduliPerLevel.asArrayRef()) {
      if (count <= 0) {
        return emitError() << "moduliPerLevel entries must be positive, got "
                           << count;
      }
      totalModuli += count;
    }
    if (totalModuli != static_cast<int64_t>(Q.size())) {
      return emitError() << "sum of moduliPerLevel (" << totalModuli
                         << ") must match the number of primes in Q ("
                         << Q.size() << ")";
    }
  }
  return success();
}

SmallVector<int64_t> getModuliBitWidths(ArrayRef<int64_t> moduli) {
  SmallVector<int64_t> bitWidths;
  bitWidths.reserve(moduli.size());
  for (int64_t modulus : moduli) {
    bitWidths.push_back(static_cast<int64_t>(std::ceil(std::log2(modulus))));
  }
  return bitWidths;
}

SmallVector<int32_t> getModuliPerLevelOrDefault(SchemeParamAttr attr) {
  if (DenseI32ArrayAttr moduliPerLevel = attr.getModuliPerLevel()) {
    ArrayRef<int32_t> ref = moduliPerLevel.asArrayRef();
    return SmallVector<int32_t>(ref.begin(), ref.end());
  }
  return SmallVector<int32_t>(attr.getQ().size(), 1);
}

}  // namespace ckks
}  // namespace heir
}  // namespace mlir
