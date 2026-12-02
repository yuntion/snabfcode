#include "NativeMatvec.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/FileSystem.h"

namespace snabf::native::matvec {
using namespace mlir;
void registerDialects(DialectRegistry &r) {
  r.insert<arith::ArithDialect,func::FuncDialect,linalg::LinalgDialect,
           math::MathDialect,tensor::TensorDialect>();
}

bool matchesSource(ModuleOp m) {
  bool found=false;
  m.walk([&](linalg::MatvecOp op) {
    // A compile-time public weight is still handled by the historical N1 path.
    // Two independent source arguments, including unsupported ct/pt modes,
    // must not fall back to that path if a confidentiality attribute is wrong.
    auto inputs=op.getInputs();
    if (inputs.size()==2 && isa<BlockArgument>(inputs[0]) && isa<BlockArgument>(inputs[1])) found=true;
  });
  return found;
}

// CLI transports original bytes, not an asserted graph kind. Historical
// graphs are reparsed by their original importer (including its private
// spatial dialect); a matched source never falls back on a planning failure.
LogicalResult dispatchSource(ModuleOp carrier, StringRef policy, StringRef client, StringRef handoff) {
  auto raw=carrier->getAttrOfType<StringAttr>("snabf.native_source");
  if(!raw || carrier->getAttrs().size()!=1 || !carrier.getBody()->empty()) return carrier.emitError("invalid source transport");
  OwningOpRef<ModuleOp> original;
  {
    ScopedDiagnosticHandler quiet(carrier.getContext(),[](Diagnostic &){return success();});
    original=parseSourceString<ModuleOp>(raw.getValue(),ParserConfig(carrier.getContext(),false));
  }
  if(original && matchesSource(*original)) {
    if(failed(plan(*original,policy,client)))return failure();
    carrier->setAttrs((*original)->getAttrs());carrier.getBodyRegion().takeBody(original->getBodyRegion());return success();
  }
  if(handoff.empty()) return carrier.emitError("no matching source rule; historical native import needs original port specification");
  std::error_code ec;llvm::raw_fd_ostream file(handoff,ec,llvm::sys::fs::OF_None);
  if(ec) return carrier.emitError("cannot write native importer handoff");
  file<<"native-single\n";file.flush();return failure(file.has_error());
}

static bool isZero(ElementsAttr e) {
  auto dense=dyn_cast_or_null<DenseFPElementsAttr>(e);
  return dense && dense.isSplat() && dense.getSplatValue<APFloat>().isZero();
}

FailureOr<Source> readSource(ModuleOp m) {
  if (failed(verify(m)) || !m->getAttrs().empty() || !llvm::hasSingleElement(*m.getBody()))
    return m.emitError("expected one ordinary unadorned source function");
  auto f=dyn_cast<func::FuncOp>(m.getBody()->front());
  if (!f || !f.isPublic() || !llvm::hasSingleElement(f.getBody()) || f.getNumArguments()!=2 ||
      f.getNumResults()!=1 || !f->getDiscardableAttrs().empty() || f->hasAttr("res_attrs"))
    return m.emitError("expected public (W,x) -> vector");
  auto w=dyn_cast<RankedTensorType>(f.getArgument(0).getType());
  auto x=dyn_cast<RankedTensorType>(f.getArgument(1).getType());
  auto y=dyn_cast<RankedTensorType>(f.getResultTypes()[0]);
  if (!w || !x || !y || w.getRank()!=2 || x.getRank()!=1 || y.getRank()!=1 || !w.hasStaticShape() ||
      w.getEncoding() || x.getEncoding() || y.getEncoding() || w.getDimSize(0)<=0 || w.getDimSize(1)<=0 ||
      std::max(w.getDimSize(0),w.getDimSize(1))>(1<<19) || x.getDimSize(0)!=w.getDimSize(1) ||
      y.getDimSize(0)!=w.getDimSize(0) || w.getElementType()!=x.getElementType() ||
      w.getElementType()!=y.getElementType() || !(w.getElementType().isF32() || w.getElementType().isF64()))
    return f.emitError("expected static compatible unencoded [M,K], [K], [M] f32/f64");
  auto mode=static_cast<Operands>((f.getArgAttr(0,"secret.secret") ? 1 : 0) |
                                  (f.getArgAttr(1,"secret.secret") ? 2 : 0));
  if (mode!=Operands::CipherCipher) return f.emitError("unsupported operand confidentiality: only ct x ct implemented");
  for(unsigned i=0;i<2;++i) {
    auto d=f.getArgAttrOfType<StringAttr>(i,"snabf.key_domain");
    auto fresh=f.getArgAttrOfType<StringAttr>(i,"snabf.freshness");
    auto a=f.getArgAttrOfType<FloatAttr>(i,"snabf.abs_bound");
    if (!f.getArgAttrDict(i) || f.getArgAttrDict(i).size()!=4 || !f.getArgAttrOfType<UnitAttr>(i,"secret.secret") ||
        !d || d.getValue().empty() || d!=f.getArgAttr(0,"snabf.key_domain") ||
        !fresh || fresh.getValue()!="fresh-pk" || !a || !a.getType().isF64() ||
        !a.getValue().isFinite() || a.getValue().isNegative())
      return f.emitError("both inputs require bounded fresh public-key encryption in one domain");
  }
  auto &block=f.front(); auto ret=dyn_cast<func::ReturnOp>(block.back());
  auto mv=ret && ret.getNumOperands()==1 ? ret.getOperand(0).getDefiningOp<linalg::MatvecOp>() : linalg::MatvecOp{};
  if (!mv || mv.getInputs().size()!=2 || mv.getInputs()[0]!=f.getArgument(0) ||
      mv.getInputs()[1]!=f.getArgument(1) || mv.getOutputs().size()!=1 || !ret->getAttrs().empty())
    return f.emitError("expected return of standard matvec(W,x,zero)");
  // Named linalg ops may override indexing maps or have a noncanonical region in generic syntax.
  OpBuilder probe(m.getContext()); Block temporary; probe.setInsertionPointToEnd(&temporary);
  auto canonical=linalg::MatvecOp::create(probe,mv.getLoc(),mv.getResultTypes(),mv.getInputs(),mv.getOutputs());
  if (!OperationEquivalence::isEquivalentTo(mv,canonical,OperationEquivalence::IgnoreLocations))
    return mv.emitError("noncanonical matvec attributes, indexing maps or arithmetic body");
  llvm::SmallPtrSet<Operation *,8> accepted{ret.getOperation(),mv.getOperation()};
  auto init=mv.getOutputs()[0];
  if(auto c=init.getDefiningOp<arith::ConstantOp>()) {
    if (!isZero(dyn_cast<ElementsAttr>(c.getValue()))) return c.emitError("outs is not a proven zero splat");
    accepted.insert(c);
  } else if(auto fill=init.getDefiningOp<linalg::FillOp>()) {
    auto empty=fill.getOutputs()[0].getDefiningOp<tensor::EmptyOp>();
    auto c=fill.getInputs()[0].getDefiningOp<arith::ConstantOp>();
    auto a=c ? dyn_cast<FloatAttr>(c.getValue()) : FloatAttr{};
    auto canonicalFill=linalg::FillOp::create(probe,fill.getLoc(),fill.getResultTypes(),fill.getInputs(),fill.getOutputs());
    if (!empty || empty.getNumOperands() || !c || !a || !a.getValue().isZero() ||
        !OperationEquivalence::isEquivalentTo(fill,canonicalFill,OperationEquivalence::IgnoreLocations))
      return fill.emitError("outs must fill a new static tensor with zero");
    accepted.insert(empty); accepted.insert(c); accepted.insert(fill);
  } else return mv.emitError("outs lacks a proven zero initializer");
  for(auto &op:block) if(!accepted.contains(&op) || !op.getDiscardableAttrs().empty())
    return op.emitError("extra operation or attributes outside source subset");
  return Source{uint32_t(w.getDimSize(0)),uint32_t(w.getDimSize(1)),
    f.getArgAttrOfType<StringAttr>(0,"snabf.key_domain"),f.getArgAttrOfType<FloatAttr>(0,"snabf.abs_bound"),
    f.getArgAttrOfType<FloatAttr>(1,"snabf.abs_bound")};
}
}
