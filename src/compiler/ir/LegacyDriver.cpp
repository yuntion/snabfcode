// Compatibility process for the pinned external HEIR producer. The native and
// general drivers still register the embedded, typed CKKS artifact dialects.
#include "Pipeline.h"
#include "Target/Lattigo/DirectEmitter.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/SHA256.h"
#include "lib/Dialect/Lattigo/IR/LattigoDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/InitAllDialects.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/FileUtilities.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/ToolOutputFile.h"

namespace {
using namespace mlir;

llvm::cl::opt<bool> sealedInput("legacy-require-sealed-pass3",
    llvm::cl::desc("Require an existing concrete checkpoint, not a first-time plan"));
llvm::cl::opt<std::string> archiveSHA("legacy-replay-pass3-sha256",
    llvm::cl::desc("Trusted SHA-256 of a sealed pre-encoding-receipt Pass 3 checkpoint"));

std::string sha256(StringRef bytes) {
  return llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(bytes)), true);
}

// Import the pre-receipt wire format on a private clone. Its old seal bound
// the whole module except the digest itself. Nothing excluded from that seal
// (in particular, lowering artifacts) can be imported through this entry.
LogicalResult replayArchive(ModuleOp input) {
  using namespace snabf::ir;
  constexpr StringLiteral seal = "snabf.emit_sha256", receipts = "snabf.encoding_receipts";
  auto old = input->getAttrOfType<StringAttr>(seal);
  if (!old || !input->hasAttr("snabf.pass3") || !input->hasAttr("snabf.security_screen"))
    return input.emitError("expected a concrete, sealed historical Pass 3 checkpoint");
  for (StringRef k : {"snabf.encoding_receipts", "snabf.ckks_epochs", "snabf.ckks_direct",
                      "snabf.ring_search", "snabf.ring_decision", "snabf.mixed_parameters", "snabf.switch_price"})
    if (input->hasAttr(k)) return input.emitError("not a pre-receipt, pre-Pass4 historical checkpoint");
  OwningOpRef<ModuleOp> draft(cast<ModuleOp>(input->clone()));
  (*draft)->removeAttr(seal);
  std::string text = "snabf.direct-go.v1\n";
  llvm::raw_string_ostream os(text);
  draft->print(os, OpPrintingFlags().printGenericOpForm().useLocalScope());
  if (sha256(text) != old.getValue()) return input.emitError("stale historical Pass 3 fingerprint");
  constexpr StringLiteral trusted[] = {
#include "LegacyCheckpointHashes.inc"
  };
  if (!llvm::is_contained(trusted, StringRef(archiveSHA)))
    return input.emitError("checkpoint bytes not in the pinned historical manifest");
  try {
    // Recheck the graph, concrete parameters and security screen; derive the
    // current binding from this SSA, not the archive or a recompiled source.
    lattigo_target::checkAndSeal(*draft);
    auto fresh = field<DictionaryAttr>(*draft, receipts);
    auto digest = field<StringAttr>(*draft, seal);
    input->setAttr(receipts, fresh);
    input->setAttr(seal, digest);
    return success();
  } catch (const std::exception &e) {
    return input.emitError(e.what());
  }
}

bool ciphertext(Type t) {
  auto o = dyn_cast<OpaqueType>(t);
  return o && o.getDialectNamespace() == "lwe" &&
         o.getTypeData().take_until([](char c) { return c == '<'; }).trim() == "lwe_ciphertext";
}

bool legacyCiphertext(OpaqueType o) {
  // Check the canonical outer record of the historical producer, not the
  // printed module or strings in an audit. The payload remains opaque here;
  // the existing importer/checker owns its value and security validation.
  StringRef data = o.getTypeData().split('<').second.trim();
  if (!data.consume_back(">")) return false;
  auto field = [&](StringRef name) {
    data = data.ltrim();
    if (!data.consume_front(name)) return false;
    data = data.ltrim();
    if (!data.consume_front("=")) return false;
    data = data.ltrim();
    if (!data.consume_front("<")) return false;
    unsigned depth = 1;
    while (depth && !data.empty()) {
      char c = data.front(); data = data.drop_front();
      if (c == '<') ++depth;
      if (c == '>') --depth;
      // No strings or comments occur in this numeric CKKS producer ABI.
      if (c == '"' || c == '/') return false;
    }
    data = data.ltrim();
    return depth == 0;
  };
  if (!field("plaintext_space") || !data.consume_front(",")) return false;
  if (data.ltrim().starts_with("ciphertext_space") &&
      (!field("ciphertext_space") || !data.consume_front(","))) return false;
  return field("key") && (data.empty() || (data.consume_front(",") &&
                                          field("modulus_chain") && data.empty()));
}

bool foreignKey(StringRef k) {
  return k == "snabf.enc_matvec" || k == "snabf.ks_rns" ||
         k == "snabf.native_source" || k == "snabf.freshness" ||
         k.starts_with("snabf.n1_") || k.starts_with("snabf.a2b_");
}

// Runs before *any* requested pipeline, including bare parse/print and nested
// pass pipelines. A modern program must not be 'verified' as opaque legacy IR.
struct LegacyInput final : PassWrapper<LegacyInput, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LegacyInput)
  explicit LegacyInput(const OpPassManager &requested) : pipeline(requested) {}
  void getDependentDialects(DialectRegistry &r) const override { pipeline.getDependentDialects(r); }
  void runOnOperation() override {
    AttrTypeWalker fields;
    fields.addWalk([](OpaqueType o) {
      return ciphertext(o) && !legacyCiphertext(o) ? WalkResult::interrupt() : WalkResult::advance();
    });
    fields.addWalk([](DictionaryAttr a) {
      return llvm::any_of(a, [](NamedAttribute n) { return foreignKey(n.getName()); })
                 ? WalkResult::interrupt() : WalkResult::advance();
    });
    auto result = getOperation().walk([&](Operation *op) {
      // Even if markings are removed and both wire types are respelled, the
      // encrypted diagonal-table + encrypted vector ABI is not a legacy site.
      if (auto f = dyn_cast<func::FuncOp>(op); f && f.getNumArguments() == 2) {
        auto w = dyn_cast<RankedTensorType>(f.getArgumentTypes()[0]);
        if (w && ciphertext(w.getElementType()) && ciphertext(f.getArgumentTypes()[1]))
          return WalkResult::interrupt();
      }
      if (fields.walk(op->getAttrDictionary()).wasInterrupted()) return WalkResult::interrupt();
      for (Type t : op->getResultTypes())
        if (fields.walk(t).wasInterrupted()) return WalkResult::interrupt();
      for (Region &region : op->getRegions())
        for (Block &block : region)
          for (Type t : block.getArgumentTypes())
            if (fields.walk(t).wasInterrupted()) return WalkResult::interrupt();
      return WalkResult::advance();
    });
    if (result.wasInterrupted()) {
      getOperation().emitError("[SNABF_LEGACY_HEIR_BOUNDARY] not a legacy HEIR input; use the strict CKKS entry");
      signalPassFailure();
      return;
    }
    auto m = getOperation();
    if (sealedInput && (!m->hasAttr("snabf.emit_sha256") || !m->hasAttr("snabf.pass3") ||
                        !m->hasAttr("snabf.security_screen"))) {
      m.emitError("expected a concrete, sealed historical Pass 3 checkpoint");
      signalPassFailure();
      return;
    }
    if (!archiveSHA.empty() && failed(replayArchive(getOperation()))) {
      signalPassFailure();
      return;
    }
    if (failed(runPipeline(pipeline, getOperation()))) signalPassFailure();
  }
private:
  OpPassManager pipeline;
};
}  // namespace

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  mlir::registerAllDialects(registry);
  registry.insert<snabf::ir::SNABF, mlir::heir::lattigo::LattigoDialect>();
  snabf::ir::registerLegacyHEIRPasses();
  auto [src, dst] = mlir::registerAndParseCLIOptions(argc, argv, "SN-ABF historical HEIR compiler", registry);
  auto requested = mlir::MlirOptMainConfig::createFromCLOptions();
  if (requested.shouldRunReproducer()) {
    llvm::errs() << "external reproducer pipelines are not accepted by the historical HEIR entry\n";
    return 1;
  }
  auto config = requested;
  config.setPassPipelineSetupFn([&](mlir::PassManager &pm) -> mlir::LogicalResult {
    if (mlir::failed(requested.setupPassPipeline(pm))) return mlir::failure();
    if (pm.getOpName() && *pm.getOpName() != mlir::ModuleOp::getOperationName()) {
      llvm::errs() << "historical HEIR pipelines must accept a module\n";
      return mlir::failure();
    }
    auto guarded = std::make_unique<LegacyInput>(pm);
    pm.clear();
    pm.addPass(std::move(guarded));
    return mlir::success();
  });
  std::string error;
  auto input = mlir::openInputFile(src, &error);
  if (!input) { llvm::errs() << error << '\n'; return 1; }
  if (!archiveSHA.empty() && sha256(input->getBuffer()) != archiveSHA) {
    llvm::errs() << "historical Pass 3 input SHA-256 mismatch\n";
    return 1;
  }
  auto output = mlir::openOutputFile(dst, &error);
  if (!output) { llvm::errs() << error << '\n'; return 1; }
  if (mlir::failed(mlir::MlirOptMain(output->os(), std::move(input), registry, config))) return 1;
  output->keep();
  return 0;
}
