// Modified for SN-ABF embedded CKKS. Original and adapted hashes: UPSTREAM.json.
#include "lib/Dialect/LWE/Conversions/LWEToLattigo/LWEToLattigo.h"

#include <utility>

#include "lib/Dialect/CKKS/IR/CKKSOps.h"
#include "lib/Dialect/LWE/IR/LWEDialect.h"
#include "lib/Dialect/LWE/IR/LWEOps.h"
#include "lib/Dialect/LWE/IR/LWETypes.h"
#include "lib/Dialect/Lattigo/IR/LattigoDialect.h"
#include "lib/Dialect/Lattigo/IR/LattigoOps.h"
#include "lib/Dialect/Lattigo/IR/LattigoTypes.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::heir::lwe {

class ToLattigoTypeConverter : public TypeConverter {
 public:
  ToLattigoTypeConverter(MLIRContext* ctx) {
    addConversion([](Type type) { return type; });
    addConversion([ctx](lwe::LWECiphertextType type) -> Type {
      return lattigo::RLWECiphertextType::get(ctx);
    });
    addConversion([this](RankedTensorType type) -> Type {
      return RankedTensorType::get(type.getShape(),
                                   this->convertType(type.getElementType()));
    });
  }
};

namespace {

template <typename EvaluatorType>
FailureOr<Value> getContextualEvaluator(Operation* op) {
  auto entry = op->getParentOfType<func::FuncOp>();
  if (!entry || !entry.getNumArguments() ||
      !isa<EvaluatorType>(entry.getArgument(0).getType()))
    return failure();
  return entry.getArgument(0);
}

struct ConvertServerExtract : OpConversionPattern<tensor::ExtractOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(tensor::ExtractOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter& rewriter) const override {
    // Infer the scalar result from the *converted* tensor. The ABI binder
    // subsequently turns this same SSA load into a memref.load.
    rewriter.replaceOpWithNewOp<tensor::ExtractOp>(op, adaptor.getTensor(),
                                                  adaptor.getIndices());
    return success();
  }
};

bool isCipherInput(Type type) {
  if (auto tensor = dyn_cast<RankedTensorType>(type)) {
    if (tensor.getRank() != 1 || !tensor.hasStaticShape() ||
        tensor.getDimSize(0) <= 0 || tensor.getEncoding())
      return false;
    type = tensor.getElementType();
  }
  return isa<lwe::LWECiphertextType>(type);
}

LogicalResult checkServerEntry(func::FuncOp entry) {
  auto sig = entry.getFunctionType();
  if (!sig.getNumInputs() || !llvm::all_of(sig.getInputs(), isCipherInput) ||
      sig.getNumResults() != 1 || !isa<lwe::LWECiphertextType>(sig.getResult(0)))
    return entry.emitOpError("expected ciphertext inputs and one scalar ciphertext result");

  for (Operation& op : entry.getBody().front()) {
    if (auto c = dyn_cast<arith::ConstantOp>(op)) {
      if (!c.getType().isIndex() || !isa<IntegerAttr>(c.getValue()))
        return c.emitOpError("only index constants are supported");
      continue;
    }
    if (isa<tensor::ExtractOp, func::ReturnOp>(op)) continue;
    if (!isa<lwe::RAddOp, lwe::RSubOp, lwe::RMulOp, ckks::RotateOp,
             ckks::RelinearizeOp, ckks::RescaleOp>(op))
      return op.emitOpError("not a server CKKS operation");
    if (auto rot = dyn_cast<ckks::RotateOp>(op);
        rot && (!rot.getStaticShiftAttr() || rot.getDynamicShift()))
      return op.emitOpError("expected a static rotation");
    if (isa<ckks::RelinearizeOp>(op) && op.getNumOperands() != 1)
      return op.emitOpError("relinearization uses the evaluator key set");
    auto scalar = [](Type t) { return isa<lwe::LWECiphertextType>(t); };
    if (!llvm::all_of(op.getOperandTypes(), scalar) ||
        !llvm::all_of(op.getResultTypes(), scalar))
      return op.emitOpError("expected scalar ciphertext arithmetic");
  }
  return success();
}

template <typename EvaluatorType, typename UnaryOp, typename LattigoUnaryOp>
struct ConvertRlweUnaryOp : public OpConversionPattern<UnaryOp> {
  using OpConversionPattern<UnaryOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(
      UnaryOp op, typename UnaryOp::Adaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    FailureOr<Value> result =
        getContextualEvaluator<EvaluatorType>(op.getOperation());
    if (failed(result)) return result;

    Value evaluator = result.value();
    rewriter.replaceOp(
        op, LattigoUnaryOp::create(
                rewriter, op.getLoc(),
                this->typeConverter->convertType(op.getOutput().getType()),
                evaluator, adaptor.getInput()));
    return success();
  }
};

template <typename EvaluatorType, typename BinOp, typename LattigoBinOp>
struct ConvertRlweBinOp : public OpConversionPattern<BinOp> {
  using OpConversionPattern<BinOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(
      BinOp op, typename BinOp::Adaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    FailureOr<Value> result =
        getContextualEvaluator<EvaluatorType>(op.getOperation());
    if (failed(result)) return result;

    Value evaluator = result.value();
    rewriter.replaceOpWithNewOp<LattigoBinOp>(
        op, this->typeConverter->convertType(op.getOutput().getType()),
        evaluator, adaptor.getLhs(), adaptor.getRhs());
    return success();
  }
};

template <typename EvaluatorType, typename RlweRotateOp,
          typename LattigoRotateOp>
struct ConvertRlweRotateOp : public OpConversionPattern<RlweRotateOp> {
  ConvertRlweRotateOp(mlir::MLIRContext* context)
      : OpConversionPattern<RlweRotateOp>(context) {}

  using OpConversionPattern<RlweRotateOp>::OpConversionPattern;

  LogicalResult matchAndRewrite(
      RlweRotateOp op, typename RlweRotateOp::Adaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    FailureOr<Value> result =
        getContextualEvaluator<EvaluatorType>(op.getOperation());
    if (failed(result))
      return rewriter.notifyMatchFailure(op,
                                         "Failed to get contextual evaluator");

    Value evaluator = result.value();
    // Use dynamic_shift SSA value if available, otherwise fall back to
    // static_shift attribute (static case for backward compatibility)
    Value dynamicShift = adaptor.getDynamicShift();
    IntegerAttr staticShift = op.getStaticShiftAttr();
    if (!staticShift && !dynamicShift) {
      return rewriter.notifyMatchFailure(
          op, "rotate op must have either static or dynamic shift");
    }

    if (dynamicShift) {
      rewriter.replaceOp(
          op, LattigoRotateOp::create(
                  rewriter, op.getLoc(),
                  this->typeConverter->convertType(op.getOutput().getType()),
                  evaluator, adaptor.getInput(), dynamicShift,
                  /*static_shift=*/nullptr));
    } else {
      rewriter.replaceOp(
          op, LattigoRotateOp::create(
                  rewriter, op.getLoc(),
                  this->typeConverter->convertType(op.getOutput().getType()),
                  evaluator, adaptor.getInput(), /*dynamic_shift=*/nullptr,
                  staticShift));
    }
    return success();
  }
};

}  // namespace

using ConvertCKKSAddOp = ConvertRlweBinOp<lattigo::CKKSEvaluatorType,
                                          lwe::RAddOp, lattigo::CKKSAddNewOp>;
using ConvertCKKSSubOp = ConvertRlweBinOp<lattigo::CKKSEvaluatorType,
                                          lwe::RSubOp, lattigo::CKKSSubNewOp>;
using ConvertCKKSMulOp = ConvertRlweBinOp<lattigo::CKKSEvaluatorType,
                                          lwe::RMulOp, lattigo::CKKSMulNewOp>;
using ConvertCKKSRelinOp =
    ConvertRlweUnaryOp<lattigo::CKKSEvaluatorType, ckks::RelinearizeOp,
                       lattigo::CKKSRelinearizeNewOp>;
using ConvertCKKSModulusSwitchOp =
    ConvertRlweUnaryOp<lattigo::CKKSEvaluatorType, ckks::RescaleOp,
                       lattigo::CKKSRescaleNewOp>;
using ConvertCKKSRotateOp =
    ConvertRlweRotateOp<lattigo::CKKSEvaluatorType, ckks::RotateOp,
                        lattigo::CKKSRotateNewOp>;

#define GEN_PASS_DEF_LWETOLATTIGO
#include "lib/Dialect/LWE/Conversions/LWEToLattigo/LWEToLattigo.h.inc"

struct LWEToLattigo : public impl::LWEToLattigoBase<LWEToLattigo> {
  void runOnOperation() override {
    auto module = dyn_cast<ModuleOp>(getOperation());
    if (!module || !module->getAttrOfType<UnitAttr>("scheme.ckks") ||
        !llvm::hasSingleElement(module.getBody()->getOperations())) {
      getOperation()->emitError("expected a CKKS module containing only @eval");
      return signalPassFailure();
    }
    auto entry = module.lookupSymbol<func::FuncOp>("eval");
    if (!entry || entry.isDeclaration() || !llvm::hasSingleElement(entry.getBody())) {
      module.emitError("expected one defined single-block @eval");
      return signalPassFailure();
    }
    if (failed(checkServerEntry(entry))) return signalPassFailure();

    // No call sites. Insert once, before signature conversion, so the entry
    // block, function type and per-input attributes stay in the same order.
    MLIRContext* context = &getContext();
    auto evaluator = lattigo::CKKSEvaluatorType::get(context);
    if (failed(entry.insertArgument(0, evaluator, nullptr, entry.getLoc()))) {
      entry.emitOpError("could not insert the CKKS evaluator argument");
      return signalPassFailure();
    }

    ToLattigoTypeConverter typeConverter(context);
    ConversionTarget target(*context);
    target.addLegalOp<ModuleOp, arith::ConstantOp, lattigo::CKKSAddNewOp,
                      lattigo::CKKSSubNewOp, lattigo::CKKSMulNewOp,
                      lattigo::CKKSRotateNewOp, lattigo::CKKSRelinearizeNewOp,
                      lattigo::CKKSRescaleNewOp>();
    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
      return typeConverter.isSignatureLegal(op.getFunctionType()) &&
             typeConverter.isLegal(&op.getBody());
    });
    target.addDynamicallyLegalOp<func::ReturnOp, tensor::ExtractOp>(
        [&](Operation* op) { return typeConverter.isLegal(op); });

    RewritePatternSet patterns(context);
    populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(patterns,
                                                                    typeConverter);
    populateReturnOpTypeConversionPattern(patterns, typeConverter);
    patterns.add<ConvertServerExtract, ConvertCKKSAddOp, ConvertCKKSSubOp,
                 ConvertCKKSMulOp, ConvertCKKSRotateOp, ConvertCKKSRelinOp,
                 ConvertCKKSModulusSwitchOp>(typeConverter, context);
    ConversionConfig config;
    config.allowPatternRollback = false;
    if (failed(applyFullConversion(module, target, std::move(patterns), config)))
      signalPassFailure();
  }
};

}  // namespace mlir::heir::lwe
