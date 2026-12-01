#include "NativeLinearRoute.h"
#include "mlir/IR/Builders.h"
#include <bit>

namespace snabf::native {
// The native carrier exposes the very same pre-specialization operators used
// to build the MILP. These are typed MLIR attributes, never trusted inputs.
mlir::ArrayAttr linearSiteAttrs(mlir::MLIRContext *ctx,const NativeLinearProgram &p) {
  mlir::Builder b(ctx);
  llvm::SmallVector<mlir::Attribute> sites;
  auto array=[&](const auto &xs,auto convert) {
    llvm::SmallVector<int64_t> words; words.reserve(xs.size());
    for (auto x:xs) words.push_back(convert(x));
    return b.getDenseI64ArrayAttr(words);
  };
  auto word=[](uint64_t v){return std::bit_cast<int64_t>(v);};
  auto index=[](unsigned v){return int64_t(v);};
  auto layout=[&](const auto &positions){return b.getDictionaryAttr({
    b.getNamedAttr("ring_dimension",b.getI64IntegerAttr(uint64_t{1}<<p.domain.logN)),
    b.getNamedAttr("encoded_slots",b.getI64IntegerAttr(p.domain.encodedSlots)),
    b.getNamedAttr("period",b.getI64IntegerAttr(p.width)),
    b.getNamedAttr("logical_to_slot",array(positions,index))});};
  for (const auto &m:p.matvecs) {
    llvm::SmallVector<mlir::Attribute> ds;
    for (const auto &[offset,d]:m.diagonals) ds.push_back(b.getDictionaryAttr({
      b.getNamedAttr("rotation",b.getI64IntegerAttr(offset)),
      b.getNamedAttr("signed_offset",b.getI64IntegerAttr(d.signedOffset)),
      b.getNamedAttr("row_bits",array(d.rowBits,word))}));
    sites.push_back(b.getDictionaryAttr({
      b.getNamedAttr("site",b.getStringAttr(m.resultID)),b.getNamedAttr("input",b.getStringAttr(m.inputID)),
      b.getNamedAttr("outs",b.getStringAttr(m.outsID)),b.getNamedAttr("outs_kind",b.getStringAttr(m.outsKind)),
      b.getNamedAttr("operator_sha256",b.getStringAttr(m.operatorSHA256())),
      b.getNamedAttr("in_layout",layout(m.inputSlots)), b.getNamedAttr("out_layout",layout(m.outputSlots)),
      b.getNamedAttr("weight_bits",b.getI32IntegerAttr(m.elementBits)), b.getNamedAttr("diagonals",b.getArrayAttr(ds)),
      b.getNamedAttr("outs_element_bits",b.getI32IntegerAttr(m.outsElementBits)),
      b.getNamedAttr("source_outs_bits",array(m.sourceOutsBits,word)),
      b.getNamedAttr("init_bias_bits",array(m.initialAccumulator,[](double v){return std::bit_cast<int64_t>(v);}))}));
  }
  return b.getArrayAttr(sites);
}
} // namespace snabf::native
