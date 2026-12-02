// Modified for SN-ABF embedded CKKS. Original and adapted hashes: UPSTREAM.json.
#ifndef LIB_TARGET_LATTIGO_LATTIGOEMITTER_H_
#define LIB_TARGET_LATTIGO_LATTIGOEMITTER_H_

#include <set>
#include <string>
#include <string_view>
#include "lib/Dialect/Lattigo/IR/LattigoOps.h"
#include "llvm/ADT/DenseMap.h"            // from @llvm-project
#include "llvm/Support/raw_ostream.h"     // from @llvm-project
#include "mlir/Dialect/Arith/IR/Arith.h"    // from @llvm-project
#include "mlir/Dialect/Func/IR/FuncOps.h"   // from @llvm-project
#include "mlir/Dialect/MemRef/IR/MemRef.h"  // from @llvm-project
#include "mlir/IR/BuiltinOps.h"             // from @llvm-project
#include "mlir/IR/Operation.h"              // from @llvm-project
#include "mlir/IR/Types.h"                  // from @llvm-project
#include "mlir/IR/Value.h"                  // from @llvm-project
#include "mlir/IR/ValueRange.h"             // from @llvm-project
#include "mlir/Support/IndentedOstream.h"   // from @llvm-project
#include "mlir/Support/LLVM.h"              // from @llvm-project
#include "mlir/Support/LogicalResult.h"     // from @llvm-project

namespace mlir {
namespace heir {
namespace lattigo {

/// Translates the given operation to Lattigo
::mlir::LogicalResult translateToLattigo(
    ::mlir::Operation* op, llvm::raw_ostream& os,
    const std::string& packageName);

class LattigoEmitter {
 public:
  explicit LattigoEmitter(raw_ostream& out) : os(out) {}
  LogicalResult printOperation(::mlir::func::FuncOp op);

 private:
  raw_indented_ostream os;
  llvm::DenseMap<Value, std::string> names;
  std::set<std::string> declaredVars;
  unsigned errCount = 0;
  std::string getErrName() { return "err" + std::to_string(errCount++); }
  std::string getName(Value value) const { return names.lookup(value); }
  std::string getCommaSeparatedNames(ValueRange values) const;
  FailureOr<std::string> convertType(Type type);
  LogicalResult translate(Operation& op);
  LogicalResult printOperation(::mlir::func::ReturnOp op);
  LogicalResult printOperation(::mlir::arith::ConstantOp op);
  LogicalResult printOperation(::mlir::memref::LoadOp op);
  LogicalResult printOperation(CKKSNewParametersFromLiteralOp op);
  LogicalResult printOperation(CKKSNewEvaluatorOp op);
  LogicalResult printOperation(CKKSMulNewOp op);
  LogicalResult printOperation(CKKSAddNewOp op);
  LogicalResult printOperation(CKKSSubNewOp op);
  LogicalResult printOperation(CKKSRelinearizeNewOp op);
  LogicalResult printOperation(CKKSRotateNewOp op);
  LogicalResult printOperation(CKKSRescaleNewOp op);

  void emitAssignment(std::string_view name, std::string_view valueExpr);
  void emitAssignmentWithErr(std::string_view name, std::string_view valueExpr);

  void printErrPanic(std::string_view errName);
  LogicalResult printNewMethod(::mlir::Value result,
                               ::mlir::ValueRange operands, std::string_view op,
                               bool err);

  LogicalResult printEvalInPlaceMethod(::mlir::Value evaluator,
                                       ::mlir::ValueRange operands,
                                       std::string_view op, bool err);

  LogicalResult printEvalNewMethod(::mlir::ValueRange results,
                                   ::mlir::Value evaluator,
                                   ::mlir::ValueRange operands,
                                   std::string_view op, bool err);

  LogicalResult printEvalNewMethod(::mlir::Value result,
                                   ::mlir::Value evaluator,
                                   ::mlir::ValueRange operands,
                                   std::string_view op, bool err) {
    return printEvalNewMethod(::mlir::ValueRange(result), evaluator, operands,
                              op, err);
  }

};

}  // namespace lattigo
}  // namespace heir
}  // namespace mlir

#endif  // LIB_TARGET_LATTIGO_LATTIGOEMITTER_H_
