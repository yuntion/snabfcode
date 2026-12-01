#include "GeneralLinalgImport.h"
#include <bit>
#include "NativeLinearRoute.h"
#include "llvm/Support/Format.h"
#include <utility>

namespace snabf::native {
namespace {
llvm::json::Array bitStrings(const std::vector<uint64_t> &words, unsigned bits) {
  constexpr char hex[] = "0123456789abcdef";
  llvm::json::Array out;
  for (uint64_t x : words) {
    std::string s(bits / 4, '0');
    for (size_t i = s.size(); i-- > 0;) { s[i] = hex[x & 15]; x >>= 4; }
    out.push_back(std::move(s));
  }
  return out;
}
llvm::json::Array accumulatorBits(const std::vector<double> &values) {
  std::vector<uint64_t> words; words.reserve(values.size());
  for (double v : values) words.push_back(std::bit_cast<uint64_t>(v));
  return bitStrings(words, 64);
}
} // namespace

namespace json = llvm::json;
namespace {
template <typename T> json::Array numbers(const T &v) {
  json::Array a;
  for (auto x : v) a.push_back(x);
  return a;
}

json::Object route(const SubgroupRoute &r) {
  json::Array terms, splits;
  for (auto t : r.terms) terms.push_back(json::Array{t.diagonal, t.baby, t.giant});
  for (auto s : r.splits) splits.push_back(json::Array{s.rung, s.stride, s.order, s.index});
  return json::Object{{"terms", std::move(terms)}, {"equivalent_splits", std::move(splits)},
                      {"baby_rotations", numbers(r.babyRotations)}, {"giant_rotations", numbers(r.giantRotations)},
                      {"galois_keys", numbers(r.galoisKeys)}};
}
} // namespace

mlir::FailureOr<json::Object> takeNativeLinearReceipt(NativeLinearProgram &&p) {
  if (mlir::failed(verifyLinearSourceBindings(p))) return mlir::failure();
  if (!p.domain.valid() || !p.width || p.domain.encodedSlots % p.width ||
      p.inspection.empty() || p.matvecs.empty()) return mlir::failure();
  unsigned ring = 1u << p.domain.logN, slots = p.domain.encodedSlots;
  json::Array firstSlots, sites;
  for (unsigned i = 0; i < p.width; ++i) firstSlots.push_back(i);
  json::Object layout{{"kind", "periodic_single"}, {"rotate_direction", "left"}, {"ring_dimension", ring},
                      {"rotation_modulus", ring / 2}, {"encoded_slots", slots}, {"logical_width", p.width},
                      {"first_slot_for_row", std::move(firstSlots)}, {"replica_stride", p.width},
                      {"replica_count", slots / p.width}};
  for (const auto &m : p.matvecs) {
    json::Array ds, routes;
    for (const auto &[physical, diag] : m.diagonals) {
      json::Array bits;
      for (auto word : diag.rowBits) {
        std::string text;
        llvm::raw_string_ostream(text) << llvm::format_hex(word, m.elementBits / 4 + 2);
        bits.push_back(std::move(text));
      }
      ds.push_back(json::Object{{"signed_offset", diag.signedOffset}, {"physical_offset", physical},
                                {"encoded_offset", physical % slots}, {"row_bits", std::move(bits)}});
    }
    for (const auto &r : m.candidates) routes.push_back(route(r));
    sites.push_back(json::Object{{"result_id", m.resultID}, {"input_id", m.inputID}, {"weight_id", m.weightID},
                                 {"outs_id", m.outsID}, {"outs_kind", m.outsKind}, {"weight_sha256", m.weightSHA256},
                                 {"element_bits", m.elementBits}, {"diagonals", std::move(ds)},
                                 {"route_candidates", std::move(routes)}});
  }
  return json::Object{{"schema", "snabf.native-linear.v1"}, {"stage", "pass1-route-candidates"},
                      {"inspection", std::exchange(p.inspection, {})}, {"layout", std::move(layout)}, {"matvecs", std::move(sites)}};
}
mlir::FailureOr<llvm::json::Object> takeNativeLinearContractReceipt(NativeLinearProgram &&p) {
  if (mlir::failed(verifyLinearSourceBindings(p))) return mlir::failure();
  llvm::json::Array contracts;
  for (const auto &m : p.matvecs)
    contracts.push_back(llvm::json::Object{{"operator_sha256", m.operatorSHA256()},
       {"input_slots", numbers(m.inputSlots)}, {"output_slots", numbers(m.outputSlots)},
       {"source_outs_element_bits", m.outsElementBits},
       {"source_outs_bits", bitStrings(m.sourceOutsBits, m.outsElementBits)},
       {"initial_accumulator_f64_bits", accumulatorBits(m.initialAccumulator)},
       {"weight_rounding_l1", m.weightRoundingL1}, {"bias_rounding", m.biasRounding}});
  auto base = takeNativeLinearReceipt(std::move(p));
  if (mlir::failed(base)) return mlir::failure();
  (*base)["schema"] = "snabf.native-linear.v2";
  auto &sites = *base->getArray("matvecs");
  for (size_t i = 0; i < sites.size(); ++i)
    (*sites[i].getAsObject())["operator_contract"] = std::move(contracts[i]);
  return base;
}

} // namespace snabf::native
