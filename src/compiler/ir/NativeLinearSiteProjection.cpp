#include "NativeLinearSiteProjection.h"
#include "IR.h"
#include "NativeArithmetic.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/SHA256.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <tuple>

namespace snabf::native {
using namespace mlir;

void registerLinearSiteDialects(DialectRegistry &r) {
  r.insert<ir::SNABF, arith::ArithDialect, func::FuncDialect>();
}

namespace {
constexpr llvm::StringLiteral profile("__native_site_profile");

void require(bool ok, const char *why) {
  if (!ok) throw std::runtime_error(std::string("[SNABF_NATIVE_SITE_PROJECTION] ") + why);
}

Operation *make(OpBuilder &b, StringRef name, ValueRange operands,
                TypeRange results, ArrayRef<NamedAttribute> attributes) {
  OperationState state(b.getUnknownLoc(), name);
  state.addOperands(operands);
  state.addTypes(results);
  state.addAttributes(attributes);
  return b.create(state);
}

ir::LayoutSpecAttr layout(OpBuilder &b,RankedTensorType tensor,
                          ArrayRef<unsigned> map,const NativeLinearProgram &src, int64_t physicalSlots) {
  SmallVector<int64_t> axes,slots(map.begin(),map.end());
  for(int64_t i=0;i<tensor.getRank();++i) axes.push_back(i);
  auto d=b.getDictionaryAttr({
    b.getNamedAttr("kind",b.getStringAttr("periodic_single")),
    b.getNamedAttr("logical_dims",b.getDenseI64ArrayAttr(tensor.getShape())),
    b.getNamedAttr("axis_order",b.getDenseI64ArrayAttr(axes)),
    b.getNamedAttr("slot_map",b.getDenseI64ArrayAttr(slots)),
    b.getNamedAttr("used_slots",b.getI64IntegerAttr(slots.size())),
    b.getNamedAttr("period",b.getI64IntegerAttr(src.width)),
    b.getNamedAttr("num_slots", b.getI64IntegerAttr(physicalSlots)),
    b.getNamedAttr("rotate_direction",b.getStringAttr("left"))});
  return ir::LayoutSpecAttr::get(b.getContext(),d);
}

void addProfile(OpBuilder &b, const NativeArithmeticProgram &p, const pass3::Solution &s) {
  const auto &src = p.source;
  // Full-level, uncompressed k=0 Galois key for this profile (not site execution cost).
  const int64_t q=s.q.size(),aux=s.p.size(),n=p.graph.n;
  require(q>0 && aux>0,"missing actual Q/P basis");
  const int64_t polyQP=16+(q+aux)*(8+8*n);
  const int64_t keyBytes=32+((q+aux-1)/aux)*(16+2*polyQP);
  make(b,ir::ProfileOp::getOperationName(),{}, {},{
    b.getNamedAttr("sym_name",b.getStringAttr(profile)),b.getNamedAttr("ring",b.getI64IntegerAttr(n)),
    b.getNamedAttr("q",b.getDenseI64ArrayAttr(s.q)),b.getNamedAttr("p",b.getDenseI64ArrayAttr(s.p)),
    b.getNamedAttr("default_log_scale",b.getI64IntegerAttr(s.scale)),
    b.getNamedAttr("key_id",b.getStringAttr("native-site-view")),
    b.getNamedAttr("layout",b.getStringAttr("periodic_single")),
    b.getNamedAttr("slots",b.getI64IntegerAttr(src.domain.encodedSlots)),
    b.getNamedAttr("key_bytes",b.getI64IntegerAttr(keyBytes))});
}

llvm::APFloat fromBits(unsigned width, uint64_t bits) {
  require(width == 32 || width == 64, "unsupported public coefficient precision");
  require(width == 64 || bits <= UINT32_MAX, "noncanonical binary32 bits");
  return llvm::APFloat(width == 32 ? llvm::APFloat::IEEEsingle() : llvm::APFloat::IEEEdouble(),
                       llvm::APInt(width, bits));
}

llvm::APFloat exactCast(llvm::APFloat value, FloatType type) {
  bool loses = false;
  value.convert(type.getFloatSemantics(), llvm::APFloat::rmNearestTiesToEven, &loses);
  require(!loses && value.isFinite(), "public value not exactly representable in site type");
  return value;
}

int64_t residue(int64_t x, int64_t mod) {
  const int64_t r = x % mod;
  return r < 0 ? r + mod : r;
}

struct Entry { int64_t row, col; llvm::APFloat value; };
struct Matrix { ElementsAttr value; SmallVector<int64_t> offsets; };

Matrix matrix(OpBuilder &b, const NativeLinearProgram &src, const NativeMatvec &m,
              RankedTensorType type) {
  const int64_t period = src.width, slots = src.domain.encodedSlots;
  require(period > 0 && slots >= period && slots % period == 0, "invalid periodic domain");
  SmallVector<int64_t> inColumn(period, -1), outRow(period, -1);
  auto index = [](ArrayRef<unsigned> map, SmallVectorImpl<int64_t> &reverse) {
    for (auto [i, slot] : llvm::enumerate(map)) {
      require(slot < reverse.size() && reverse[slot] < 0, "invalid logical-to-slot map");
      reverse[slot] = i;
    }
  };
  index(m.inputSlots, inColumn);
  index(m.outputSlots, outRow);
  auto element = cast<FloatType>(type.getElementType());
  SmallVector<Entry> entries;
  SmallVector<int64_t> offsets;
  for (const auto &[physical, diagonal] : m.diagonals) {
    require(diagonal.rowBits.size() == size_t(period), "mask length differs from period");
    int64_t d = residue(diagonal.signedOffset, period);
    int64_t encoded = residue(physical, slots);
    require(encoded == residue(diagonal.signedOffset, slots), "physical and signed rotations disagree");
    offsets.push_back(encoded);
    for (int64_t slot = 0; slot < period; ++slot) {
      auto w = fromBits(m.elementBits, diagonal.rowBits[slot]);
      if (w.isZero()) continue;
      // A left rotation reads input (output slot + d) modulo the replicated period.
      int64_t row = outRow[slot], col = inColumn[(slot + d) % period];
      require(row >= 0 && col >= 0, "nonzero coefficient outside the source layout");
      entries.push_back({row, col, exactCast(w, element)});
    }
  }
  llvm::sort(offsets);
  require(std::adjacent_find(offsets.begin(), offsets.end()) == offsets.end(),
          "distinct physical rotations alias in the encoded domain");
  llvm::sort(entries, [](const Entry &a, const Entry &b) {
    return std::tie(a.row, a.col) < std::tie(b.row, b.col);
  });
  if (entries.empty()) {
    require(offsets.empty(), "a nonempty support has no coefficient");
    // A zero splat stores one scalar, regardless of the logical matrix area.
    return {DenseElementsAttr::get(type, b.getFloatAttr(element, 0.0)), {}};
  }
  SmallVector<int64_t> indices;
  SmallVector<llvm::APFloat> values;
  for (const auto &e : entries) {
    require(indices.empty() || indices[indices.size()-2] != e.row || indices.back() != e.col,
            "duplicate logical matrix entry");
    indices.push_back(e.row);
    indices.push_back(e.col);
    values.push_back(e.value);
  }
  int64_t nnz = values.size();
  auto coords = DenseIntElementsAttr::get(RankedTensorType::get({nnz, 2}, b.getI64Type()),
                                          ArrayRef<int64_t>(indices));
  auto data = DenseElementsAttr::get(RankedTensorType::get({nnz}, element),
                                     ArrayRef<llvm::APFloat>(values));
  return {SparseElementsAttr::get(type, coords, data), std::move(offsets)};
}

Value boundConstant(OpBuilder &b, ElementsAttr value, StringRef role, StringRef source) {
  auto c = arith::ConstantOp::create(b, b.getUnknownLoc(), value.getType(), value);
  c->setAttr("snabf.site_role", b.getStringAttr(role));
  c->setAttr("snabf.source_edge", b.getStringAttr(source));
  return c.getResult();
}

void addSite(OpBuilder &b, const NativeArithmeticProgram &p, const NativeMatvec &m,
             unsigned ordinal, DictionaryAttr fields, const llvm::StringMap<StringRef> &types) {
  const auto &src = p.source;
  const int64_t no = m.outputSlots.size(), ni = m.inputSlots.size();
  require(ni && no && m.sourceOutsBits.size() == src.width &&
          m.initialAccumulator.size() == src.width, "incomplete source accumulator or layout");
  require(m.elementBits == 32 || m.elementBits == 64, "invalid weight element type");
  require(m.outsElementBits == 32 || m.outsElementBits == 64, "invalid raw outs element type");
  // Use binary32 when it can carry every folded accumulator exactly; otherwise widen.
  bool narrow = m.elementBits == 32 && m.outsElementBits == 32;
  for (double a : m.initialAccumulator) {
    require(std::isfinite(a), "nonfinite effective accumulator");
    narrow &= double(float(a)) == a;
  }
  FloatType element = narrow ? b.getF32Type() : b.getF64Type();
  auto input = RankedTensorType::get({ni}, element), output = RankedTensorType::get({no}, element);
  auto ct = [&](StringRef id, RankedTensorType logical) {
    auto edge = p.sourceValues.find(id.str());
    require(edge != p.sourceValues.end(), "source edge missing from physical graph");
    return ir::CtType::get(b.getContext(), logical, p.graph.n, p.graph.edges.at(edge->second).level,
                           FlatSymbolRefAttr::get(b.getContext(), profile));
  };
  auto loc = b.getUnknownLoc();
  auto outCt = ct(m.resultID, output);
  auto fn = func::FuncOp::create(b, loc, "site_" + std::to_string(ordinal),
                                 b.getFunctionType({ct(m.inputID, input)}, {outCt}));
  fn.setPrivate();
  fn->setAttr("snabf.site_kind", b.getStringAttr("independent-source-edge-contract"));
  fn->setAttr("snabf.site", b.getStringAttr(m.resultID));
  require(types.count(m.inputID) && types.count(m.resultID), "source edge has no logical type");
  fn.setArgAttr(0, "snabf.source_edge", b.getStringAttr(m.inputID));
  fn.setArgAttr(0, "snabf.source_logical_type", b.getStringAttr(types.lookup(m.inputID)));
  fn.setResultAttr(0, "snabf.source_edge", b.getStringAttr(m.resultID));
  fn.setResultAttr(0, "snabf.source_logical_type", b.getStringAttr(types.lookup(m.resultID)));
  OpBuilder::InsertionGuard guard(b);
  auto *block = fn.addEntryBlock();
  b.setInsertionPointToStart(block);
  auto mat = matrix(b, src, m, RankedTensorType::get({no, ni}, element));
  auto weights = boundConstant(b, mat.value, "derived-normalized-diagonal-table", m.weightID);
  FloatType rawElement = m.outsElementBits == 32 ? b.getF32Type() : b.getF64Type();
  SmallVector<llvm::APFloat> raw, init;
  for (uint64_t bits : m.sourceOutsBits) raw.push_back(fromBits(m.outsElementBits, bits));
  for (unsigned slot : m.outputSlots) init.push_back(exactCast(llvm::APFloat(m.initialAccumulator.at(slot)), element));
  auto rawType = RankedTensorType::get({int64_t(raw.size())}, rawElement);
  // Raw outs is the original full storage vector. Lintrans consumes the effective
  // accumulator gathered in logical output order, not the raw buffer or a second bias.
  boundConstant(b, DenseElementsAttr::get(rawType, ArrayRef<llvm::APFloat>(raw)),
                "raw-source-outs-storage", m.outsID);
  auto effective = boundConstant(b, DenseElementsAttr::get(output, ArrayRef<llvm::APFloat>(init)),
                                 "derived-effective-init-bias", m.outsID);
  auto *op = make(b, ir::LintransOp::getOperationName(), {block->getArgument(0), weights, effective},
                  {outCt}, {b.getNamedAttr("diagonals", b.getDenseI64ArrayAttr(mat.offsets)),
                            b.getNamedAttr("in_layout", layout(b, input, m.inputSlots, src, p.graph.n / 2)),
                            b.getNamedAttr("out_layout", layout(b, output, m.outputSlots, src, p.graph.n / 2))});
  for (auto field : fields)
    op->setAttr(("snabf.site_" + field.getName().strref()).str(), field.getValue());
  op->setAttr("snabf.source_weight", b.getStringAttr(m.weightID));
  op->setAttr("snabf.table_origin", b.getStringAttr("derived-normalized-diagonals"));
  op->setAttr("snabf.outs_origin", b.getStringAttr("derived-effective-init-bias"));
  if (mat.offsets.empty()) op->setAttr("snabf.exact_zero_support", b.getUnitAttr());
  func::ReturnOp::create(b, loc, op->getResults());
}

OwningOpRef<ModuleOp> build(ModuleOp carrier, StringRef source, const NativeArithmeticProgram &p,
                            const pass3::Solution &s, ArrayAttr attrs) {
  const auto &src = p.source;
  require(attrs && attrs.size() == src.matvecs.size(), "source site count mismatch");
  auto *ctx = carrier.getContext();
  ctx->loadDialect<ir::SNABF, arith::ArithDialect, func::FuncDialect>();
  OpBuilder b(ctx);
  OwningOpRef<ModuleOp> view(ModuleOp::create(b.getUnknownLoc(), StringRef("__native_linear_sites")));
  auto sha = src.inspection.getString("source_sha256"), ports = src.inspection.getString("input_spec_sha256");
  auto digest = llvm::SHA256::hash(arrayRefFromStringRef(source));
  require(sha && ports && *sha == llvm::toHex(digest, true), "unbound native source or ports");
  (*view)->setAttr("snabf.source_sha256", b.getStringAttr(*sha));
  (*view)->setAttr("snabf.ports_sha256", b.getStringAttr(*ports));
  llvm::StringMap<StringRef> types;
  for (StringRef key : {"inputs", "nodes"}) {
    auto *records = src.inspection.getArray(key);
    require(records, "missing source value table");
    for (const auto &record : *records) {
      const auto *o = record.getAsObject();
      require(o, "invalid source value");
      auto id = o->getString("id"), type = o->getString("logical_type");
      if (id && type) require(types.try_emplace(*id, *type).second, "duplicate source edge");
    }
  }
  b.setInsertionPointToEnd(view->getBody());
  addProfile(b, p, s);
  for (auto [i, m] : llvm::enumerate(src.matvecs))
    addSite(b, p, m, i, cast<DictionaryAttr>(attrs[i]), types);
  require(succeeded(verify(*view)), "reconstructed site IR failed the registered verifier");
  return view;
}
} // namespace

void writeLinearSiteProjection(ModuleOp carrier, StringRef source, const NativeArithmeticProgram &p,
                               const pass3::Solution &s, ArrayAttr attrs) {
  require(carrier.getBody()->empty(), "unexpected input body");
  auto view = build(carrier, source, p, s, attrs);
  carrier.getBody()->push_back(view.release().getOperation());
}

void checkLinearSiteProjection(ModuleOp carrier, StringRef source, const NativeArithmeticProgram &p,
                               const pass3::Solution &s, ArrayAttr attrs) {
  auto expected = build(carrier, source, p, s, attrs);
  auto &ops = carrier.getBody()->getOperations();
  require(ops.size() == 1 && OperationEquivalence::isEquivalentTo(
              &ops.front(), expected->getOperation(), OperationEquivalence::Flags::IgnoreLocations),
          "site IR does not match source-bound reconstruction");
}
} // namespace snabf::native
