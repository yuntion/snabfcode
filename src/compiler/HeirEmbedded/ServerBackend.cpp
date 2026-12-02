// Standalone CKKS artifact consumer. No frontend, planner, sidecars, or client code.
#include "ArtifactContract.h"
#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <set>
#include <string>

#include "lib/Dialect/CKKS/IR/CKKSAttributes.h"
#include "lib/Dialect/CKKS/IR/CKKSDialect.h"
#include "lib/Dialect/CKKS/IR/CKKSEnums.h"
#include "lib/Dialect/CKKS/IR/CKKSOps.h"
#include "lib/Dialect/CKKS/Transforms/CKKSToLWE.h"
#include "lib/Dialect/LWE/Conversions/LWEToLattigo/LWEToLattigo.h"
#include "lib/Dialect/LWE/IR/LWEAttributes.h"
#include "lib/Dialect/LWE/IR/LWEDialect.h"
#include "lib/Dialect/LWE/IR/LWETypes.h"
#include "lib/Dialect/Lattigo/IR/LattigoDialect.h"
#include "lib/Dialect/Lattigo/IR/LattigoOps.h"
#include "lib/Dialect/ModArith/IR/ModArithDialect.h"
#include "lib/Dialect/ModArith/IR/ModArithTypes.h"
#include "lib/Dialect/Polynomial/IR/PolynomialDialect.h"
#include "lib/Dialect/RNS/IR/RNSDialect.h"
#include "lib/Dialect/RNS/IR/RNSTypes.h"
#include "lib/Target/Lattigo/LattigoEmitter.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"

namespace {
using namespace mlir;
using namespace mlir::heir;

using snabf::ckksartifact::checkInput;
using snabf::ckksartifact::kExact;

// Only after *all* claims have passed. In particular, FuncOp's arg_attrs
// and res_attrs are arrays of dictionaries, not discardable 'snabf.*' names.
void stripAudit(ModuleOp m) {
  auto f = m.lookupSymbol<func::FuncOp>("eval");
  if(m->removeAttr(snabf::ckksartifact::contract)) {
    auto w=cast<RankedTensorType>(f.getArgument(0).getType());
    auto plain=RankedTensorType::get(w.getShape(),w.getElementType());
    f.getArgument(0).setType(plain);
    f.setFunctionType(FunctionType::get(m.getContext(),{plain,f.getArgument(1).getType()},f.getResultTypes()));
  }
  m->removeAttr("snabf.ks_rns");
  m->removeAttr("snabf.key_domain");
  f->removeAttr("arg_attrs");
  f->removeAttr("res_attrs");
  for (Operation &op : f.getBody().front()) op.removeAttr(kExact);
}

// Consume HEIR's context arguments, not its client-side ConfigureCryptoContext
// pass. All arithmetic remains the actual lowered Lattigo SSA in the function.
LogicalResult bindServer(ModuleOp m, ckks::SchemeParamAttr p) {
  auto old=m.lookupSymbol<func::FuncOp>("eval");
  if (!old || old.isDeclaration() || old.getNumArguments() != 3 || !isa<lattigo::CKKSEvaluatorType>(old.getArgument(0).getType()) ||
      !isa<RankedTensorType>(old.getArgument(1).getType()) ||
      !isa<lattigo::RLWECiphertextType>(old.getArgument(2).getType()) || old.getFunctionType().getNumResults() != 1 ||
      !isa<lattigo::RLWECiphertextType>(old.getFunctionType().getResult(0))) return m.emitError("conversion changed the server ABI");
  auto *ctx=m.getContext(); auto loc=old.getLoc(); OpBuilder b(ctx);
  SmallVector<Type> args{lattigo::RLWEEvaluationKeySetType::get(ctx)};
  auto isContext=[](Type t){return isa<lattigo::CKKSEvaluatorType,lattigo::CKKSEncoderType,lattigo::CKKSParameterType>(t);};
  for (Type t:old.getFunctionType().getInputs()) {
    if (isContext(t)) continue;
    if (auto r=dyn_cast<RankedTensorType>(t)) {
      if (r.getRank()!=1 || !isa<lattigo::RLWECiphertextType>(r.getElementType())) return old.emitError("unexpected container after lowering");
      args.push_back(MemRefType::get(r.getShape(),r.getElementType()));
    } else if (isa<lattigo::RLWECiphertextType>(t)) args.push_back(t);
    else return old.emitError("unexpected server context or data type");
  }
  old.setSymName("snabf_lowered_body"); b.setInsertionPoint(old);
  auto entry=func::FuncOp::create(b,loc,"eval",b.getFunctionType(args,old.getFunctionType().getResults()));
  entry->setAttr("snabf.server_abi", b.getUnitAttr());
  auto *block=entry.addEntryBlock(); b.setInsertionPointToStart(block);
  auto literal=lattigo::CKKSParametersLiteralAttr::get(ctx,p.getLogN(),p.getQ(),p.getP(),nullptr,nullptr,p.getLogDefaultScale());
  auto params=lattigo::CKKSNewParametersFromLiteralOp::create(b,loc,lattigo::CKKSParameterType::get(ctx),literal);
  IRMapping map; unsigned pos=1;
  for (BlockArgument a:old.getArguments()) {
    auto t=a.getType();
    if (isa<lattigo::CKKSEvaluatorType>(t)) {
      if (!a.use_empty()) map.map(a,lattigo::CKKSNewEvaluatorOp::create(b,loc,t,params.getResult(),block->getArgument(0)).getResult());
    } else if (isa<lattigo::CKKSParameterType>(t)) map.map(a,params.getResult());
    else if (isa<lattigo::CKKSEncoderType>(t)) {
      if (!a.use_empty()) return old.emitError("unexpected server plaintext encoding");
    } else map.map(a,block->getArgument(pos++));
  }
  for (Operation &op:old.getBody().front()) {
    if (auto load=dyn_cast<tensor::ExtractOp>(op)) {
      SmallVector<Value> i; for (auto v:load.getIndices()) i.push_back(map.lookup(v));
      map.map(load.getResult(),memref::LoadOp::create(b,load.getLoc(),map.lookup(load.getTensor()),i).getResult());
    } else b.clone(op,map);
  }
  old.erase(); return verify(m);
}
} // namespace

int main(int argc,char **argv) {
  using namespace mlir; using namespace mlir::heir;
  if (argc!=2 || llvm::sys::path::filename(argv[1])!="program.ckks.mlir") { llvm::errs()<<"usage: snabf-ckks-codegen program.ckks.mlir\n"; return 2; }
  auto bytes=llvm::MemoryBuffer::getFile(argv[1]);
  if (!bytes) { llvm::errs()<<bytes.getError().message()<<"\n"; return 1; }
  DialectRegistry r; r.insert<func::FuncDialect,arith::ArithDialect,tensor::TensorDialect,memref::MemRefDialect,ckks::CKKSDialect,lwe::LWEDialect,rns::RNSDialect,polynomial::PolynomialDialect,mod_arith::ModArithDialect,lattigo::LattigoDialect>();
  MLIRContext ctx(r); ctx.loadAllAvailableDialects();
  auto m=parseSourceString<ModuleOp>((*bytes)->getBuffer(),ParserConfig(&ctx, /*verifyAfterParse=*/false));
  if (!m || failed(verify(*m, /*verifyRecursively=*/false))) return 1;
  auto p=(*m)->getAttrOfType<ckks::SchemeParamAttr>(ckks::CKKSDialect::kSchemeParamAttrName);
  if (failed(checkInput(*m,p)) || failed(verify(*m))) return 1;
  stripAudit(*m);
  PassManager pm(&ctx); pm.addPass(ckks::createCKKSToLWE()); pm.addPass(lwe::createLWEToLattigo());
  if (failed(pm.run(*m)) || failed(bindServer(*m,p))) return 1;
  std::string result; llvm::raw_string_ostream os(result);
  if (failed(lattigo::translateToLattigo(m->getOperation(),os,"planned"))) return 1;
  llvm::outs()<<result; return 0;
}
