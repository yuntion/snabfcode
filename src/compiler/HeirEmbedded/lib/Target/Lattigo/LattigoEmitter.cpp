// Modified for SN-ABF embedded CKKS. Original and adapted hashes: UPSTREAM.json.
#include "lib/Target/Lattigo/LattigoEmitter.h"
#include <cstdint>
#include "llvm/ADT/STLExtras.h"           // from @llvm-project
#include "llvm/ADT/SmallVector.h"         // from @llvm-project
#include "llvm/ADT/StringExtras.h"        // from @llvm-project
#include "llvm/ADT/TypeSwitch.h"          // from @llvm-project
#include "llvm/Support/Casting.h"         // from @llvm-project
#include "mlir/IR/BuiltinAttributes.h"      // from @llvm-project
#include "mlir/IR/BuiltinTypes.h"           // from @llvm-project
#include "mlir/IR/Diagnostics.h"            // from @llvm-project

#include "mlir/IR/Verifier.h"

namespace mlir {
namespace heir {
namespace lattigo {

namespace {
bool isWeightSlice(Type type) {
  auto t = dyn_cast<MemRefType>(type);
  return t && t.getRank() == 1 && t.hasStaticShape() && t.getDimSize(0) > 0 &&
         t.getLayout().isIdentity() && !t.getMemorySpace() &&
         isa<RLWECiphertextType>(t.getElementType());
}

bool isPackageName(llvm::StringRef name) {
  static const llvm::StringRef keywords[] = {
      "break", "default", "func", "interface", "select", "case", "defer", "go",
      "map", "struct", "chan", "else", "goto", "package", "switch", "const",
      "fallthrough", "if", "range", "type", "continue", "for", "import", "return", "var"};
  return !name.empty() && name != "_" && (llvm::isAlpha(name.front()) || name.front() == '_') &&
         llvm::all_of(name, [](char c) { return llvm::isAlnum(c) || c == '_'; }) &&
         !llvm::is_contained(keywords, name);
}
}  // namespace

LogicalResult translateToLattigo(Operation* op, llvm::raw_ostream& os,
                                 const std::string& packageName) {
  if (!op) return failure();
  auto module = dyn_cast<ModuleOp>(op);
  if (!module || !isPackageName(packageName))
    return op->emitError("expected a server module and a Go package name");
  if (failed(verify(op))) return failure();
  auto entry = module.lookupSymbol<func::FuncOp>("eval");
  if (!entry || !llvm::hasSingleElement(module.getBody()->getOperations()))
    return module.emitError("expected only the server entry @eval");

  // Publish nothing (including the package declaration) on a rejected op.
  std::string body;
  {
    llvm::raw_string_ostream stream(body);
    LattigoEmitter emitter(stream);
    if (failed(emitter.printOperation(entry))) return failure();
  }
  os << "package " << packageName << "\n\nimport (\n"
     << "  \"github.com/tuneinsight/lattigo/v6/core/rlwe\"\n"
     << "  \"github.com/tuneinsight/lattigo/v6/schemes/ckks\"\n)\n\n" << body;
  return success();
}

std::string LattigoEmitter::getCommaSeparatedNames(ValueRange values) const {
  std::string text;
  llvm::raw_string_ostream out(text);
  llvm::interleaveComma(values, out, [&](Value v) { out << getName(v); });
  return text;
}

LogicalResult LattigoEmitter::translate(Operation& op) {
  for (Value v : op.getOperands())
    if (!names.count(v) || failed(convertType(v.getType())))
      return op.emitError("unmodeled server operand");
  for (Value v : op.getResults()) {
    if (failed(convertType(v.getType()))) return op.emitError("unmodeled server result");
    names[v] = "v" + std::to_string(names.size());
  }
  auto result = llvm::TypeSwitch<Operation&, LogicalResult>(op)
      .Case<func::ReturnOp,
            arith::ConstantOp,
            memref::LoadOp,
            CKKSNewParametersFromLiteralOp,
            CKKSNewEvaluatorOp,
            CKKSMulNewOp,
            CKKSAddNewOp,
            CKKSSubNewOp,
            CKKSRelinearizeNewOp,
            CKKSRotateNewOp,
            CKKSRescaleNewOp>([&](auto typed) { return printOperation(typed); })
      .Default([&](Operation& other) -> LogicalResult {
        return other.emitError("operation outside the server CKKS subset");
      });
  if (failed(result)) return failure();
  // Even a dead RescaleNew needs a real temporary as the destination of Rescale.
  for (Value v : op.getResults())
    if (v.use_empty()) os << "_ = " << getName(v) << "\n";
  return success();
}

static std::string printDenseU64ArrayAttr(DenseI64ArrayAttr attr) {
  std::string res = "[]uint64{";
  llvm::raw_string_ostream out(res);
  llvm::interleaveComma(attr.asArrayRef(), out);
  out << "}";
  return res;
}

LogicalResult LattigoEmitter::printOperation(func::FuncOp funcOp) {
  auto fn = funcOp.getFunctionType();
  if (funcOp.getName() != "eval" || !funcOp->getAttrOfType<UnitAttr>("snabf.server_abi") ||
      !llvm::hasSingleElement(funcOp.getBody()) || fn.getNumInputs() != 3 ||
      fn.getNumResults() != 1 || !isa<RLWEEvaluationKeySetType>(fn.getInput(0)) ||
      !isWeightSlice(fn.getInput(1)) || !isa<RLWECiphertextType>(fn.getInput(2)) ||
      !isa<RLWECiphertextType>(fn.getResult(0)))
    return funcOp.emitError("expected @eval(evaluation keys, ciphertext slice, ciphertext) -> ciphertext");
  if (!llvm::hasSingleElement(funcOp.getBody().front().getOps<CKKSNewParametersFromLiteralOp>()))
    return funcOp.emitError("expected exactly one CKKS parameter literal");
  const char* argNames[] = {"evk", "w", "x"};
  os << "func Eval(";
  for (BlockArgument arg : funcOp.getArguments()) {
    const auto i = arg.getArgNumber();
    auto ty = convertType(arg.getType());
    if (failed(ty)) return funcOp.emitError("unmodeled server argument type");
    names[arg] = argNames[i];
    os << (i ? ", " : "") << argNames[i] << " " << *ty;
  }
  auto resTy = convertType(fn.getResult(0));
  if (failed(resTy)) return funcOp.emitError("unmodeled server return type");
  os << ") " << *resTy << " {\n";
  os.indent();

  // body
  for (Block& block : funcOp.getBlocks()) {
    for (Operation& op : block.getOperations()) {
      if (failed(translate(op))) {
        return failure();
      }
    }
  }

  os.unindent();
  os << "}\n";

  return success();
}

LogicalResult LattigoEmitter::printOperation(func::ReturnOp op) {
  os << "return ";
  os << getCommaSeparatedNames(op.getOperands());
  os << "\n";
  return success();
}

LogicalResult LattigoEmitter::printOperation(arith::ConstantOp op) {
  auto index = dyn_cast<IntegerAttr>(op.getValue());
  if (!op.getType().isIndex() || !index) return op.emitError("expected an index constant");
  emitAssignment(getName(op.getResult()), "int64(" + std::to_string(index.getInt()) + ")");
  return success();
}

LogicalResult LattigoEmitter::printOperation(memref::LoadOp op) {
  std::string name = getName(op.getResult());
  std::string rhsExpr = getName(op.getMemref()) + "[";
  auto mem = op.getMemref().getType();
  if (!isWeightSlice(mem) || op.getIndices().size() != 1)
    return op.emitError("expected one index into the ciphertext slice");
  Value idx = op.getIndices().front();
  auto c = idx.getDefiningOp<arith::ConstantOp>();
  auto n = c ? dyn_cast<IntegerAttr>(c.getValue()) : IntegerAttr{};
  if (!idx.getType().isIndex() || !n || n.getInt() < 0 || n.getInt() >= mem.getDimSize(0))
    return op.emitError("expected a constant in-bounds ciphertext slice index");
  rhsExpr += getName(idx);
  rhsExpr += "]";

  emitAssignment(name, rhsExpr);
  return success();
}

LogicalResult LattigoEmitter::printOperation(
    CKKSNewParametersFromLiteralOp op) {
  auto literal = op.getParamsLiteral();
  auto Q = literal.getQ(), P = literal.getP();
  if (!Q || !P || Q.empty() || P.empty() || literal.getLogQ() || literal.getLogP())
    return op.emitError("expected nonempty exact Q and P only, not modulus bit sizes");
  auto invalid = [](int64_t v) { return v <= 1; };
  if (llvm::any_of(Q.asArrayRef(), invalid) || llvm::any_of(P.asArrayRef(), invalid))
    return op.emitError("invalid exact modulus");
  auto errName = getErrName();
  std::string resultName = getName(op.getResult());
  os << resultName << ", " << errName << " := ckks.NewParametersFromLiteral(";
  os << "ckks.ParametersLiteral{\n";
  os.indent();
  os << "LogN: " << op.getParamsLiteral().getLogN() << ",\n";
  os << "Q: " << printDenseU64ArrayAttr(Q) << ",\n";
  os << "P: " << printDenseU64ArrayAttr(P) << ",\n";
  os << "LogDefaultScale: " << op.getParamsLiteral().getLogDefaultScale()
     << ",\n";
  os.unindent();
  os << "})\n";
  printErrPanic(errName);
  if (resultName != "_") {
    declaredVars.insert(resultName);
  }
  return success();
}

LogicalResult LattigoEmitter::printOperation(CKKSNewEvaluatorOp op) {
  SmallVector<Value, 2> operands;
  operands.push_back(op.getParams());
  auto evk = op.getEvaluationKeySet();
  if (!evk) return op.emitError("server evaluator requires the evaluation-key argument");
  operands.push_back(evk);
  return printNewMethod(op.getResult(), operands, "ckks.NewEvaluator", false);
}

LogicalResult LattigoEmitter::printOperation(CKKSMulNewOp op) {
  return printEvalNewMethod(op.getResult(), op.getEvaluator(),
                            {op.getLhs(), op.getRhs()}, "MulNew", true);
}

LogicalResult LattigoEmitter::printOperation(CKKSAddNewOp op) {
  return printEvalNewMethod(op.getResult(), op.getEvaluator(),
                            {op.getLhs(), op.getRhs()}, "AddNew", true);
}

LogicalResult LattigoEmitter::printOperation(CKKSSubNewOp op) {
  return printEvalNewMethod(op.getResult(), op.getEvaluator(),
                            {op.getLhs(), op.getRhs()}, "SubNew", true);
}

LogicalResult LattigoEmitter::printOperation(CKKSRelinearizeNewOp op) {
  return printEvalNewMethod(op.getOutput(), op.getEvaluator(), op.getInput(),
                            "RelinearizeNew", true);
}

LogicalResult LattigoEmitter::printOperation(CKKSRotateNewOp op) {
  auto errName = getErrName();
  std::string resultName = getName(op.getOutput());
  os << resultName << ", " << errName << " := " << getName(op.getEvaluator())
     << ".RotateNew(";
  os << getName(op.getInput()) << ", ";

  auto shift = op.getStaticShift();
  if (!shift || op.getDynamicShift() || shift->getValue().getBitWidth() > 64 ||
      !(shift->getType().isIndex() || shift->getType().isSignlessInteger()))
    return op.emitError("expected a static signed rotation offset");
  os << shift->getInt();

  os << ")\n";
  printErrPanic(errName);
  if (resultName != "_") {
    declaredVars.insert(resultName);
  }
  return success();
}

LogicalResult LattigoEmitter::printOperation(CKKSRescaleNewOp op) {
  // there is no RescaleNew method in Lattigo, manually create new ciphertext
  std::string resultName = getName(op.getOutput());
  emitAssignment(resultName, getName(op.getInput()) + ".CopyNew()");
  return printEvalInPlaceMethod(
      op.getEvaluator(), {op.getInput(), op.getOutput()}, "Rescale", true);
}

void LattigoEmitter::emitAssignment(std::string_view name,
                                    std::string_view valueExpr) {
  if (name == "_") {
    os << "_ = " << valueExpr << "\n";
  } else if (declaredVars.count(std::string(name))) {
    os << name << " = " << valueExpr << "\n";
  } else {
    os << name << " := " << valueExpr << "\n";
    declaredVars.insert(std::string(name));
  }
}

void LattigoEmitter::emitAssignmentWithErr(std::string_view name,
                                           std::string_view valueExpr) {
  std::string errName = getErrName();
  // since errName is unique, we always use :=
  os << name << ", " << errName << " := " << valueExpr << "\n";
  if (name != "_") {
    declaredVars.insert(std::string(name));
  }
  printErrPanic(errName);
}

void LattigoEmitter::printErrPanic(std::string_view errName) {
  os << "if " << errName << " != nil {\n";
  os.indent();
  os << "panic(" << errName << ")\n";
  os.unindent();
  os << "}\n";
}

LogicalResult LattigoEmitter::printNewMethod(::mlir::Value result,
                                             ::mlir::ValueRange operands,
                                             std::string_view op, bool err) {
  [[maybe_unused]] std::string errName = getErrName();
  std::string resultName = getName(result);
  if (err) {
    emitAssignmentWithErr(
        resultName,
        std::string(op) + "(" + getCommaSeparatedNames(operands) + ")");
  } else {
    if (resultName == "_" || declaredVars.count(resultName)) {
      os << resultName << " = " << op << "(" << getCommaSeparatedNames(operands)
         << ")\n";
    } else {
      os << resultName << " := " << op << "("
         << getCommaSeparatedNames(operands) << ")\n";
      declaredVars.insert(resultName);
    }
  }
  return success();
}

LogicalResult LattigoEmitter::printEvalInPlaceMethod(
    ::mlir::Value evaluator, ::mlir::ValueRange operands, std::string_view op,
    bool err) {
  std::string errName = getErrName();
  if (err) {
    os << errName << " := ";
  }
  os << getName(evaluator) << "." << op << "("
     << getCommaSeparatedNames(operands) << ")\n";

  if (err) {
    printErrPanic(errName);
  }
  return success();
}

LogicalResult LattigoEmitter::printEvalNewMethod(::mlir::ValueRange results,
                                                 ::mlir::Value evaluator,
                                                 ::mlir::ValueRange operands,
                                                 std::string_view op,
                                                 bool err) {
  std::string errName = getErrName();
  if (err) {
    os << getCommaSeparatedNames(results) << ", " << errName
       << " := " << getName(evaluator) << "." << op << "("
       << getCommaSeparatedNames(operands) << ")\n";
    for (Value res : results) {
      std::string name = getName(res);
      if (name != "_") {
        declaredVars.insert(name);
      }
    }
    printErrPanic(errName);
  } else {
    bool allDeclared = true;
    for (Value res : results) {
      std::string name = getName(res);
      if (name != "_" && !declaredVars.count(name)) {
        allDeclared = false;
        break;
      }
    }
    if (allDeclared) {
      os << getCommaSeparatedNames(results) << " = " << getName(evaluator)
         << "." << op << "(" << getCommaSeparatedNames(operands) << ")\n";
    } else {
      os << getCommaSeparatedNames(results) << " := " << getName(evaluator)
         << "." << op << "(" << getCommaSeparatedNames(operands) << ")\n";
      for (Value res : results) {
        std::string name = getName(res);
        if (name != "_") {
          declaredVars.insert(name);
        }
      }
    }
  }
  return success();
}

FailureOr<std::string> LattigoEmitter::convertType(Type type) {
  return llvm::TypeSwitch<Type, FailureOr<std::string>>(type)
      .Case<RLWECiphertextType>(
          [&](auto ty) { return std::string("*rlwe.Ciphertext"); })
      .Case<RLWEEvaluationKeySetType>(
          [&](auto ty) { return std::string("rlwe.EvaluationKeySet"); })
      .Case<CKKSParameterType>(
          [&](auto ty) { return std::string("ckks.Parameters"); })
      .Case<CKKSEvaluatorType>(
          [&](auto ty) { return std::string("*ckks.Evaluator"); })
      .Case<IndexType>([&](auto ty) -> FailureOr<std::string> {
        // Translate IndexType to int64 in GO
        return std::string("int64");
      })
      .Case<MemRefType>([&](auto ty) -> FailureOr<std::string> {
        if (!isWeightSlice(ty)) return failure();
        auto eltTyResult = convertType(ty.getElementType());
        if (failed(eltTyResult)) {
          return failure();
        }
        auto result = eltTyResult.value();
        return std::string("[]") + result;
      })
      .Default([&](Type) -> FailureOr<std::string> { return failure(); });
}

}  // namespace lattigo
}  // namespace heir
}  // namespace mlir
