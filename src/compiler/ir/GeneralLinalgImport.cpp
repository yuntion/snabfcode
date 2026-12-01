#include "GeneralLinalgImport.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/SHA256.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <set>

namespace snabf::native {
bool PeriodicSingleDomain::valid() const {
  return logN >= 2 && logN <= 30 && std::has_single_bit(encodedSlots) &&
         encodedSlots <= (1u << (logN - 1));
}

namespace {
// Length-prefixed strings/sequences and little-endian words; no native padding.
class Digest {
  llvm::SHA256 hash;
public:
  void word(uint64_t n) {
    std::array<uint8_t, 8> b;
    for (auto &v : b) { v = static_cast<uint8_t>(n); n >>= 8; }
    hash.update(llvm::ArrayRef<uint8_t>(b));
  }
  void text(llvm::StringRef s) { word(s.size()); hash.update(s); }
  template <class T> void words(const T &v) { word(v.size()); for (auto x : v) word(x); }
  std::string finish() { return llvm::toHex(hash.final(), true); }
};

unsigned residue(int64_t offset, unsigned modulus) {
  int64_t r = offset % static_cast<int64_t>(modulus);
  return static_cast<unsigned>(r < 0 ? r + modulus : r);
}

bool finiteWord(uint64_t u, unsigned bits) {
  if (bits == 32) return u <= UINT32_MAX && std::isfinite(std::bit_cast<float>(uint32_t(u)));
  return bits == 64 && std::isfinite(std::bit_cast<double>(u));
}

uint64_t binary64(uint64_t u, unsigned bits) {
  return bits == 64 ? u : std::bit_cast<uint64_t>(double(std::bit_cast<float>(uint32_t(u))));
}

bool slotMap(const std::vector<unsigned> &slots, std::vector<bool> &active) {
  if (slots.empty() || slots.size() > active.size()) return false;
  for (unsigned slot : slots) {
    if (slot >= active.size() || active[slot]) return false;
    active[slot] = true;
  }
  return true;
}

std::string operatorHash(const NativeMatvec &m, unsigned w) {
  Digest h; h.text("snabf.linear-operator.v1"); h.word(w);
  h.words(m.inputSlots); h.words(m.outputSlots);
  h.word(m.diagonals.size());
  for (const auto &[_, d] : m.diagonals) {
    h.word(d.signedOffset); h.word(d.rowBits.size());
    for (auto bits : d.rowBits) h.word(binary64(bits, m.elementBits));
  }
  h.word(m.initialAccumulator.size());
  for (double x : m.initialAccumulator) h.word(std::bit_cast<uint64_t>(x));
  h.word(std::bit_cast<uint64_t>(m.weightRoundingL1));
  h.word(std::bit_cast<uint64_t>(m.biasRounding));
  return h.finish();
}

std::string siteHash(const NativeMatvec &m, PeriodicSingleDomain d, unsigned w) {
  Digest h; h.text("snabf.linear-binding.v1"); h.word(d.logN); h.word(d.encodedSlots); h.word(w);
  h.text(m.operatorSHA256()); h.text(m.resultID); h.text(m.inputID); h.text(m.outsID);
  h.text(m.weightID); h.text(m.weightSHA256); h.text(m.outsKind);
  h.word(m.elementBits); h.word(m.outsElementBits); h.words(m.sourceOutsBits);
  h.word(m.diagonals.size());
  for (const auto &[offset, diag] : m.diagonals) {
    h.word(offset); h.word(diag.signedOffset); h.words(diag.rowBits);
  }
  h.word(m.candidates.size());
  for (const auto &r : m.candidates) {
    h.word(r.towerIndex); h.word(r.subgroupStride); h.word(r.babyStride);
    h.word(r.terms.size());
    for (const auto &t : r.terms) { h.word(t.diagonal); h.word(t.baby); h.word(t.giant); }
    h.words(r.babyRotations); h.words(r.giantRotations); h.words(r.galoisKeys);
    h.word(r.splits.size());
    for (const auto &s : r.splits) { h.word(s.rung); h.word(s.stride); h.word(s.order); h.word(s.index); }
    h.word(r.cosets.size());
    for (const auto &[key, values] : r.cosets) { h.word(key); h.words(values); }
  }
  return h.finish();
}

std::string inspectionHash(const NativeLinearProgram &p) {
  Digest h; h.text("snabf.linear-inspection.v1");
  h.text(llvm::formatv("{0}", llvm::json::Value(llvm::json::Object(p.inspection))).str());
  return h.finish();
}
} // namespace

mlir::LogicalResult appendLinearSite(NativeLinearProgram &p, NativeMatvec &&m, unsigned w) {
  if (!p.domain.valid() || !w || p.domain.encodedSlots % w || (p.width && p.width != w) ||
      !m.bindingDigest.empty() || m.resultID.empty() || m.inputID.empty() || m.outsID.empty() ||
      m.weightID.empty() || m.weightSHA256.empty() || m.outsKind.empty() ||
      (m.elementBits != 32 && m.elementBits != 64) || (m.outsElementBits != 32 && m.outsElementBits != 64) ||
      m.initialAccumulator.size() != w || m.sourceOutsBits.size() != w || !m.candidates.empty() ||
      !std::isfinite(m.weightRoundingL1) || m.weightRoundingL1 < 0 ||
      !std::isfinite(m.biasRounding) || m.biasRounding < 0) return mlir::failure();
  for (const auto &other : p.matvecs) if (m.resultID == other.resultID) return mlir::failure();
  std::vector<bool> in(w), out(w);
  if (!slotMap(m.inputSlots, in) || !slotMap(m.outputSlots, out)) return mlir::failure();
  for (unsigned r = 0; r != w; ++r) {
    if (!std::isfinite(m.initialAccumulator[r]) || !finiteWord(m.sourceOutsBits[r], m.outsElementBits))
      return mlir::failure();
    if (!out[r] && (m.initialAccumulator[r] != 0 ||
                    std::bit_cast<double>(binary64(m.sourceOutsBits[r], m.outsElementBits)) != 0))
      return mlir::failure();
  }
  const unsigned group = 1u << (p.domain.logN - 1);
  std::map<unsigned, NativeDiagonal> physical;
  std::vector<int64_t> offsets;
  for (auto &[key, diag] : m.diagonals) {
    const unsigned delta = residue(diag.signedOffset, w);
    if ((key != delta && key != residue(diag.signedOffset, group)) || diag.rowBits.size() != w)
      return mlir::failure();
    for (unsigned r = 0; r != w; ++r) {
      uint64_t u = diag.rowBits[r];
      if (!finiteWord(u, m.elementBits)) return mlir::failure();
      if (std::bit_cast<double>(binary64(u, m.elementBits)) != 0 && (!out[r] || !in[(r + delta) % w]))
        return mlir::failure();
    }
    // Preserve a signed zero literal; it is still a distinct mask payload.
    if (std::all_of(diag.rowBits.begin(), diag.rowBits.end(), [](uint64_t x){ return x == 0; })) continue;
    // The half-period has two representatives; use the existing negative tie.
    const int64_t d = 2 * delta < w ? int64_t(delta) : int64_t(delta) - w;
    diag.signedOffset = d;
    if (!physical.emplace(residue(d, group), std::move(diag)).second) return mlir::failure();
  }
  for (const auto &[_, diag] : physical) offsets.push_back(diag.signedOffset);
  m.diagonals = std::move(physical);
  m.candidates = executableRoutes(p.domain.logN, offsets);
  if (m.candidates.empty()) return mlir::failure();
  m.operatorDigest = operatorHash(m, w);
  m.bindingDigest = siteHash(m, p.domain, w);
  p.width = w; p.matvecs.push_back(std::move(m));
  return mlir::success();
}

mlir::LogicalResult verifyLinearSite(const NativeLinearProgram &p, size_t site) {
  if (!p.domain.valid() || !p.width || p.domain.encodedSlots % p.width || site >= p.matvecs.size())
    return mlir::failure();
  const auto &m = p.matvecs[site];
  if (m.bindingDigest.empty() || m.operatorDigest != operatorHash(m, p.width) ||
      m.bindingDigest != siteHash(m, p.domain, p.width)) return mlir::failure();
  return mlir::success();
}

std::optional<size_t> findLinearSite(const NativeLinearProgram &p, llvm::StringRef id) {
  std::optional<size_t> found;
  for (size_t i = 0; i < p.matvecs.size(); ++i) if (p.matvecs[i].resultID == id) {
    if (found) return std::nullopt;
    found = i;
  }
  return found;
}

void NativeLinearProgram::sealInspection() { inspectionDigest = inspectionHash(*this); }

mlir::LogicalResult verifyLinearSourceBindings(const NativeLinearProgram &p) {
  auto *nodes = p.inspection.getArray("nodes");
  if (!nodes || p.inspectionDigest.empty() || p.inspectionDigest != inspectionHash(p)) return mlir::failure();
  std::set<size_t> visited;
  for (const auto &node : *nodes) {
    const auto *n = node.getAsObject(); if (!n) return mlir::failure();
    auto kind = n->getString("kind"), id = n->getString("id");
    if (!kind || !id) return mlir::failure();
    if (*kind != "matvec" && *kind != "spatial_linear") continue;
    auto index = findLinearSite(p, *id);
    if (!index || !visited.insert(*index).second || mlir::failed(verifyLinearSite(p, *index))) return mlir::failure();
    auto *args = n->getArray("inputs"); const auto &m = p.matvecs[*index];
    if (!args || args->size() != (*kind == "matvec" ? 3u : 2u)) return mlir::failure();
    auto eq = [&](size_t i, llvm::StringRef want) { auto s = (*args)[i].getAsString(); return s && *s == want; };
    if (!eq(args->size()-2, m.inputID) || !eq(args->size()-1, m.outsID) ||
        (args->size() == 3 && !eq(0, m.weightID))) return mlir::failure();
  }
  return mlir::success(visited.size() == p.matvecs.size());
}

std::optional<BoundLinearRoute> bindLinearRoute(const NativeLinearProgram &p, size_t site, size_t candidate) {
  if (mlir::failed(verifyLinearSite(p, site)) || candidate >= p.matvecs[site].candidates.size()) return std::nullopt;
  return BoundLinearRoute(p, site, candidate);
}
} // namespace snabf::native
