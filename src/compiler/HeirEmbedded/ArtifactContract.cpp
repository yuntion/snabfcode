// Shared semantic verification; no planner, estimator, client or file access.
#include "ArtifactContract.h"
#include "ArtifactPolicy.h"
#include <bit>
#include <cmath>
#include <gmpxx.h>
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
#include "lib/Dialect/LWE/IR/LWEAttributes.h"
#include "lib/Dialect/LWE/IR/LWEDialect.h"
#include "lib/Dialect/LWE/IR/LWETypes.h"
#include "lib/Dialect/ModArith/IR/ModArithDialect.h"
#include "lib/Dialect/ModArith/IR/ModArithTypes.h"
#include "lib/Dialect/Polynomial/IR/PolynomialDialect.h"
#include "lib/Dialect/RNS/IR/RNSDialect.h"
#include "lib/Dialect/RNS/IR/RNSTypes.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Verifier.h"

namespace snabf::ckksartifact {
using namespace mlir;
using namespace mlir::heir;
namespace {
// getRlweRNSRing uses common i32/i64 storage with a spare sign bit. The
// storage width is not the scale, nor the bit length of each individual Q.
bool matchLimb(IntegerAttr z, int64_t prime, Type storage) {
  return z && (storage.isSignlessInteger(32) || storage.isSignlessInteger(64)) &&
         z.getType() == storage && !z.getValue().isNegative() &&
         z.getValue().getZExtValue() == static_cast<uint64_t>(prime);
}

bool matchBasis(Type type, ArrayRef<int64_t> primes, Type storage) {
  auto r = dyn_cast<rns::RNSType>(type);
  if (!r || r.getBasisTypes().size() != primes.size()) return false;
  for (auto [i, t] : llvm::enumerate(r.getBasisTypes())) {
    auto z = dyn_cast<mod_arith::ModArithType>(t);
    if (!z || !matchLimb(z.getModulus(), primes[i], storage)) return false;
  }
  return true;
}

// Deterministic for all unsigned 64-bit integers; use double-width products.
bool prime64(uint64_t n) {
  if (n < 2 || !(n & 1)) return n == 2;
  uint64_t d = n - 1;
  unsigned s = 0;
  while (!(d & 1)) { d >>= 1; ++s; }
  auto mul = [n](uint64_t a, uint64_t b) -> uint64_t {
    return (static_cast<unsigned __int128>(a) * b) % n;
  };
  for (uint64_t a : {2ULL,325ULL,9375ULL,28178ULL,450775ULL,9780504ULL,1795265022ULL}) {
    if ((a %= n) == 0) continue;
    uint64_t t = 1;
    for (uint64_t e=d; e; e >>= 1, a=mul(a,a)) if (e & 1) t=mul(t,a);
    if (t == 1 || t == n-1) continue;
    bool ok = false;
    for (unsigned i=1; i<s; ++i) if ((t=mul(t,t)) == n-1) { ok=true; break; }
    if (!ok) return false;
  }
  return true;
}

// The physical scale is exactly 2^twos / odd. The denominator can only
// contain the (odd) dropped Q primes, so this fraction is already reduced.
// Separately replay Lattigo's 128-significand-bit big.Float metadata: even
// identical mathematical products reached by different paths can round apart.
constexpr int kMaxScaleBits = 16384;  // fail closed on unbounded scale growth
struct Metadata {
  llvm::APInt mantissa = llvm::APInt::getOneBitSet(128, 127);
  int exponent = 0;  // floor(log2(value))
  bool operator==(const Metadata &r) const {
    return exponent == r.exponent && mantissa == r.mantissa;
  }
};

Metadata round128(const llvm::APInt &num, const llvm::APInt &den, int offset) {
  // Round num/den * 2^offset to nearest, ties to even, without a host float.
  unsigned w = num.getActiveBits() + den.getActiveBits() + 130;
  auto a = num.zextOrTrunc(w), b = den.zextOrTrunc(w);
  int top = int(num.getActiveBits()) - int(den.getActiveBits());
  if (top >= 0 ? a.ult(b.shl(top)) : a.shl(-top).ult(b)) --top;
  if (top <= 127) a <<= 127 - top;
  else b <<= top - 127;
  auto m = a.udiv(b), twiceRem = a.urem(b).shl(1);
  if (twiceRem.ugt(b) || (twiceRem == b && m[0])) ++m;
  if (m.getActiveBits() > 128) { m = m.lshr(1); ++top; }
  return {m.trunc(128), top + offset};
}

struct Scale {
  int twos = 0;
  llvm::APInt odd{1, 1};
  Metadata meta;
  bool operator==(const Scale &r) const {
    return twos == r.twos && odd.getBitWidth() == r.odd.getBitWidth() &&
           odd == r.odd && meta == r.meta;
  }
};

bool mulOdd(const llvm::APInt &a, const llvm::APInt &b, llvm::APInt &dst) {
  unsigned w = a.getActiveBits() + b.getActiveBits();
  if (w > kMaxScaleBits + 1) return false;
  auto product = a.zextOrTrunc(w) * b.zextOrTrunc(w);
  if (product.getActiveBits() > kMaxScaleBits) return false;
  dst = product.zextOrTrunc(product.getActiveBits());
  return true;
}

// Optional witnesses are canonical decimal rational strings in the SAME
// program. They are assertions, never instructions to rewrite a scale.
bool matchesWitness(Attribute attr, const Scale &s) {
  if (!attr) return true;
  auto text = dyn_cast<StringAttr>(attr);
  if (!text) return false;
  llvm::SmallString<80> expected;
  llvm::APInt::getOneBitSet(s.twos + 1, s.twos).toStringUnsigned(expected);
  if (!s.odd.isOne()) {
    expected.push_back('/');
    llvm::SmallString<80> divisor;
    s.odd.toStringUnsigned(divisor);
    expected.append(divisor.str());
  }
  return text.getValue() == expected.str();
}

struct CipherState {
  int level, logScale;
  unsigned size, sources;
  Scale scale;
};

struct Domain {
  ArrayRef<int64_t> q;
  Type storage;
  uint64_t n;

  bool matches(Type t, const CipherState &s) const {
    auto ct = dyn_cast<lwe::LWECiphertextType>(t);
    if (!ct || !ct.getKey() || ct.getKey().getSlotIndex() != 0) return false;
    auto enc = dyn_cast<lwe::InverseCanonicalEncodingAttr>(ct.getEncoding());
    auto cs = ct.getCiphertextSpace();
    auto chain = ct.getModulusChain();
    if (!enc || enc.getScalingFactor() != s.logScale || !cs || cs.getSize() != s.size ||
        cs.getEncryptionType() != lwe::LweEncryptionType::mix || !chain ||
        chain.getCurrent() != s.level || chain.getElements().size() != q.size()) return false;
    for (auto [i, z] : llvm::enumerate(chain.getElements()))
      if (!matchLimb(z, q[i], storage)) return false;
    auto ring = cs.getRing();
    if (!ring || !ring.getPolynomialModulus() ||
        !matchBasis(ring.getCoefficientType(), q.take_front(s.level + 1), storage)) return false;
    // getPolynomial returns by value; keep it alive for its ArrayRef of terms.
    auto poly = ring.getPolynomialModulus().getPolynomial();
    auto terms = poly.getTerms();
    return terms.size() == 2 && terms[0].isMonic() && terms[0].getExponent().isZero() &&
           terms[1].isMonic() && terms[1].getExponent() == n;
  }
};

template <class Range>
bool only(Range attrs, std::initializer_list<StringRef> names) {
  for (NamedAttribute a : attrs)
    if (!llvm::is_contained(names, a.getName().getValue())) return false;
  return true;
}

} // namespace

void registerDialects(DialectRegistry &r) {
  r.insert<ckks::CKKSDialect,lwe::LWEDialect,mod_arith::ModArithDialect,rns::RNSDialect,polynomial::PolynomialDialect>();
}

bool isArtifact(ModuleOp m) {
  if(m->hasAttr(contract))return true;
  // Do not intercept unrelated legacy HEIR modules carrying scheme.ckks.
  auto f=m.lookupSymbol<func::FuncOp>("eval");if(!f || f.getNumArguments()!=2)return false;
  auto w=dyn_cast<RankedTensorType>(f.getFunctionType().getInput(0));
  return w && isa<lwe::LWECiphertextType>(w.getElementType()) &&
    (w.getEncoding()==StringAttr::get(m.getContext(),layout) ||
     (m->hasAttr("snabf.ks_rns") && isa<lwe::LWECiphertextType>(f.getFunctionType().getInput(1))));
}

// Convert the *replayed* big.Float significand/exponent to a reduced rational
// without going through double or reusing the planner's scale witness.
static std::string rational(const Metadata &s) {
  llvm::SmallString<48> digits; s.mantissa.toStringUnsigned(digits);
  mpq_class v(digits.str().str()); const int shift=s.exponent-127;
  if(shift>=0) v<<=shift; else v>>=-shift;
  return v.get_str();
}

// Structural replay of the three integer-bound estimate records. Only the
// compiler-side checker re-runs the estimator; this consumer has no oracle.
static bool boundSecurity(DictionaryAttr d, const ir::CryptoParameterSpace &space,
                          ckks::SchemeParamAttr p, int cap, uint64_t n) {
  if(!d || d.size()!=11 || d.getAs<StringAttr>("pin")!="ae45d740ceb138af87a4f92edc592a0ab0d4f43f" ||
     d.getAs<StringAttr>("model")!="LWE.estimate.rough/classical ADPS16; GSA uSVP, dual_hybrid" ||
     d.getAs<StringAttr>("secret")!="iid uniform ternary" || d.getAs<StringAttr>("samples")!="unbounded" ||
     d.getAs<StringAttr>("error")!="discrete Gaussian sigma=3.2 (estimator model for bounded sampler)" ||
     d.get("ordered_q")!=p.getQ() || d.get("ordered_p")!=p.getP() || cap<=0 || cap>512)return false;
  auto target=d.getAs<FloatAttr>("target");if(!target || !target.getType().isF64() || target.getValueAsDouble()!=space.security_target_bits)return false;
  mpz_class Q=1,P=1,env=mpz_class(1)<<cap;
  for(auto q:p.getQ().asArrayRef())Q*=q;
  for(auto v:p.getP().asArrayRef())P*=v;
  if(Q*P>=env || p.getP().size()!=1 || llvm::any_of(p.getQ().asArrayRef(),[&](auto q){return P<(mpz_class(q)<<2);}))return false;
  auto entry=[&](StringRef k,const mpz_class &mod) {
    auto sub=d.getAs<DictionaryAttr>(k);if(!sub || sub.size()!=3)return false;
    auto ring=sub.getAs<IntegerAttr>("n");auto attacks=sub.getAs<DictionaryAttr>("attacks");
    if(!ring || !ring.getType().isSignlessInteger(64) || ring.getInt()!=int64_t(n) ||
       sub.getAs<StringAttr>("modulus")!=mod.get_str() || !attacks || attacks.size()!=2)return false;
    for(auto algorithm:{"usvp","dual_hybrid"}){auto v=attacks.getAs<FloatAttr>(algorithm);if(!v || !v.getType().isF64() ||
       !v.getValue().isFinite() || v.getValueAsDouble()==std::numeric_limits<double>::max() ||
       v.getValueAsDouble()<space.security_target_bits)return false;}
    return true;
  };
  return entry("envelope",env) && entry("q",Q) && entry("qp",Q*P);
}

LogicalResult checkInput(ModuleOp m, ckks::SchemeParamAttr p, encnoise::Request *reconstructed) {
  if (!only(m->getDiscardableAttrs(), {"scheme.ckks", "ckks.schemeParam", "snabf.ks_rns", "snabf.key_domain", contract}) ||
      !p || !m->getAttrOfType<UnitAttr>("scheme.ckks") ||
      p.getEncryptionType() != ckks::CKKSEncryptionType::pk ||
      p.getEncryptionTechnique() != ckks::CKKSEncryptionTechnique::extended ||
      p.getQ().empty() || p.getP().empty() || p.getLogN() < 4 || p.getLogN() > 20 ||
      p.getLogDefaultScale() < 1 || p.getLogDefaultScale() > 64)
    return m.emitError("expected explicit extended public-key CKKS/PREC64 parameters only");
  auto q = p.getQ().asArrayRef();
  if (q.size() > size_t(std::numeric_limits<int>::max())) return m.emitError("level index out of range");
  if (auto groups = p.getModuliPerLevel(); groups &&
      (groups.size() != q.size() || llvm::any_of(groups.asArrayRef(), [](int32_t x){ return x != 1; })))
    return m.emitError("one physical Q prime per level is required");
  const uint64_t n = uint64_t{1} << p.getLogN();
  SmallVector<int64_t> qp(q.begin(), q.end());
  llvm::append_range(qp, p.getP().asArrayRef());
  std::set<uint64_t> seen;
  for (auto [i, v] : llvm::enumerate(qp)) {
    // v6.2.0 rlwe.CheckModuli uses floor(log2) <= 61 for Q, <= 62 for P.
    if (v <= 1 || (i < q.size() && uint64_t(v) >= (uint64_t{1} << 62)) ||
        uint64_t(v) % (2*n) != 1 || !seen.insert(v).second || !prime64(v))
      return m.emitError("invalid, non-NTT, oversized or duplicate ordered Q/P prime");
  }
  auto domain = m->getAttrOfType<StringAttr>("snabf.key_domain");
  auto basis = m->getAttrOfType<TypeAttr>("snabf.ks_rns");
  auto rnsBasis = basis ? dyn_cast<rns::RNSType>(basis.getValue()) : rns::RNSType{};
  if (!domain || domain.getValue().empty() || !rnsBasis || rnsBasis.getBasisTypes().empty())
    return m.emitError("missing key domain or switch basis");
  auto limb = dyn_cast<mod_arith::ModArithType>(rnsBasis.getBasisTypes().front());
  if (!limb || !matchBasis(rnsBasis, qp, limb.getModulus().getType()))
    return m.emitError("key-switch RNS must be ordered Q then P with consistent storage");
  Domain d{q, limb.getModulus().getType(), n};

  if (!llvm::hasSingleElement(m.getBody()->getOperations())) return m.emitError("expected only @eval");
  auto f = dyn_cast<func::FuncOp>(m.getBody()->front());
  if (!f || failed(verify(f, /*verifyRecursively=*/false))) return m.emitError("malformed function");
  if (f.getSymName() != "eval" || !f.isPublic() || !llvm::hasSingleElement(f.getBody()) ||
      !only(f->getDiscardableAttrs(), {}) || f.getFunctionType().getNumInputs() != 2 ||
      f.getBody().front().getNumArguments() != 2 || f.getFunctionType().getNumResults() != 1 ||
      !isa<lwe::LWECiphertextType>(f.getFunctionType().getResult(0)))
    return m.emitError("expected one public @eval(weight slice, ciphertext) -> ciphertext");
  auto w = dyn_cast<RankedTensorType>(f.getArgument(0).getType());
  bool periodic=m->hasAttr(contract);
  if (!w || w.getRank() != 1 || !w.hasStaticShape() || w.getDimSize(0) <= 0 ||
      (periodic ? w.getEncoding()!=StringAttr::get(m.getContext(),layout) : bool(w.getEncoding())) ||
      !isa<lwe::LWECiphertextType>(w.getElementType()) || !isa<lwe::LWECiphertextType>(f.getArgument(1).getType()))
    return f.emitError("expected a static rank-one ciphertext slice followed by a scalar ciphertext");
  auto args = f->getAttrOfType<ArrayAttr>("arg_attrs");
  auto results = f->getAttrOfType<ArrayAttr>("res_attrs");
  if (!args || args.size() != 2 || (results && (results.size() != 1 || !isa<DictionaryAttr>(results[0]))))
    return f.emitError("missing or malformed ABI audit dictionaries");
  if (results && !only(cast<DictionaryAttr>(results[0]), {kExact}))
    return f.emitError("unrecognized result contract");
  encnoise::Request ledger;
  llvm::DenseMap<Value,int> ids;
  SmallVector<int64_t> rotations,keys;
  auto spec=m->getAttrOfType<DictionaryAttr>(contract);
  if(periodic) {
    if(!spec || !only(spec.getValue(),{"rows","columns","period","diagonals","rotations","galois_keys","relin","model","schedule","tolerance","failure_bits","policy","security","cap_bits"}) ||
       !spec.getAs<DictionaryAttr>("policy") || !spec.getAs<DictionaryAttr>("security") ||
       !results || !cast<DictionaryAttr>(results[0]).get(kExact)) return m.emitError("missing typed periodic program evidence");
    auto positive=[&](StringRef k) -> int { auto a=spec.getAs<IntegerAttr>(k);
      return a && a.getType().isSignlessInteger(64) && a.getInt()>0 && a.getInt()<=INT32_MAX ? int(a.getInt()) : -1; };
    auto real=[&](StringRef k) -> double { auto a=spec.getAs<FloatAttr>(k);return a && a.getType().isF64()?a.getValueAsDouble():-1; };
    auto schedule=spec.getAs<StringAttr>("schedule"),model=spec.getAs<StringAttr>("model");
    auto offsets=spec.getAs<DenseI64ArrayAttr>("diagonals");
    ledger.n=int(n);ledger.log_scale=p.getLogDefaultScale();ledger.domain=domain.str();
    ledger.q.assign(q.begin(),q.end());ledger.p.assign(p.getP().asArrayRef().begin(),p.getP().asArrayRef().end());
    ledger.rows=positive("rows");ledger.columns=positive("columns");ledger.period=positive("period");
    if(ledger.period<=0 || ledger.period>int(n/2) || !offsets || offsets.size()!=w.getDimSize(0) ||
       !schedule || (schedule!="lazy" && schedule!="per-term") || !model || positive("cap_bits")<1 ||
       !spec.getAs<BoolAttr>("relin") || !spec.getAs<BoolAttr>("relin").getValue()) return m.emitError("invalid physical packing or schedule");
    for(int64_t d:offsets.asArrayRef()) { if(d<0 || d>=ledger.period) return m.emitError("invalid diagonal offset");ledger.diagonals.push_back(int(d)); }
    ledger.model=model.str(); ledger.tolerance=real("tolerance");ledger.failure_bits=real("failure_bits");
    try {
      auto space=readPolicy(spec.getAs<DictionaryAttr>("policy"));space.requireRingAlpha(n,ledger.p.size());
      if(!boundSecurity(spec.getAs<DictionaryAttr>("security"),space,p,positive("cap_bits"),n) ||
         ledger.tolerance!=space.precisionTolerance() || ledger.failure_bits!=space.failure_budget_bits ||
         !llvm::all_of(qp,[&](auto z){return space.admitsConcretePrimeWidth(z);})) return m.emitError("artifact outside declared policy");
    } catch(const std::exception &e){return m.emitError()<<e.what();}
    ledger.schedule=schedule=="lazy"?encnoise::Schedule::Lazy:encnoise::Schedule::PerTerm;
  }
  llvm::DenseMap<Value, CipherState> states;
  for (unsigned i = 0; i < 2; ++i) {
    auto a = f.getArgument(i);
    auto attrs = dyn_cast<DictionaryAttr>(args[i]);
    if (!attrs || !only(attrs, {"snabf.key_domain", "snabf.freshness", "snabf.abs_bound", kExact}))
      return f.emitError("unrecognized argument contract");
    auto fresh = f.getArgAttrOfType<StringAttr>(i, "snabf.freshness");
    auto bound = f.getArgAttrOfType<FloatAttr>(i, "snabf.abs_bound");
    CipherState s{int(q.size()-1), p.getLogDefaultScale(), 2, 1u << i, {}};
    s.scale.twos = s.scale.meta.exponent = s.logScale;
    if (f.getFunctionType().getInput(i) != a.getType() ||
        !d.matches(i == 0 ? w.getElementType() : a.getType(), s) ||
        f.getArgAttr(i, "snabf.key_domain") != domain || !fresh || fresh.getValue() != "fresh-pk" ||
        !bound || !bound.getType().isF64() || !bound.getValue().isFinite() || bound.getValue().isNegative() ||
        (periodic && !attrs.get(kExact)) || !matchesWitness(attrs.get(kExact), s.scale)) return f.emitError("fresh public-key input contract mismatch");
    states.try_emplace(a, s);
    if(periodic && i==0) {ledger.abs_w=bound.getValueAsDouble();ledger.w_domain=domain.str();ledger.w_fresh=fresh.str();}
    if(periodic && i==1) {ledger.abs_x=bound.getValueAsDouble();ledger.x_domain=domain.str();ledger.x_fresh=fresh.str();
      ids[a]=0;ledger.edges.push_back({encnoise::Op::X,{},-1,1,s.level,rational(s.scale.meta)});}
  }

  Block &block = f.getBody().front();
  if (block.empty() || !isa<func::ReturnOp>(block.back())) return f.emitError("expected a scalar return");
  for (Operation &op : block) {
    if (isa<func::ReturnOp>(op)) {
      if (&op != &block.back() || op.getNumOperands() != 1 || !only(op.getDiscardableAttrs(), {}))
        return op.emitError("unexpected return");
      Value v = op.getOperand(0);
      if(periodic) {auto id=ids.find(v);if(id==ids.end())return op.emitError("unbound output");ledger.sink=id->second;}
      auto it = states.find(v);
      if (it == states.end() || it->second.sources != 3 || v.getType() != f.getFunctionType().getResult(0) ||
          (results && !matchesWitness(cast<DictionaryAttr>(results[0]).get(kExact), it->second.scale)))
        return op.emitError("expected one ciphertext depending on both public-key inputs, with its derived scale");
      continue;
    }
    if (op.getNumRegions() || op.getNumResults() != 1 || op.getResult(0).use_empty())
      return op.emitError("expected a used scalar SSA result");
    if (auto c = dyn_cast<arith::ConstantOp>(op)) {
      auto value = op.getAttrOfType<IntegerAttr>("value");
      if (!only(op.getDiscardableAttrs(), {}) || !c.getType().isIndex() || !value || !value.getType().isIndex())
        return c.emitError("only constant indices are supported");
      continue;
    }
    if (!only(op.getDiscardableAttrs(), {kExact})) return op.emitError("unknown ciphertext operation attribute");
    if (!op.getNumOperands()) return op.emitError("missing ciphertext operand");
    Value a = op.getOperand(0);
    auto it = states.find(a);
    if (it == states.end()) return op.emitError("expected a previously checked operand");
    CipherState s = it->second;
    encnoise::Op kind{};int offset=-1;
    if (auto e = dyn_cast<tensor::ExtractOp>(op)) {
      if (a != f.getArgument(0) || e.getIndices().size() != 1 || e.getResult().getType() != w.getElementType())
        return e.emitError("only direct read-only weight-slice loads are supported");
      auto c = e.getIndices()[0].getDefiningOp<arith::ConstantOp>();
      auto index = c ? c->getAttrOfType<IntegerAttr>("value") : IntegerAttr{};
      if (!index || !index.getType().isIndex() || index.getInt() < 0 || index.getInt() >= w.getDimSize(0))
        return e.emitError("weight index out of bounds");
      if(periodic){kind=encnoise::Op::W;offset=ledger.diagonals.at(index.getInt());}
    } else if (!isa<lwe::LWECiphertextType>(a.getType())) {
      return op.emitError("expected a scalar ciphertext operand");
    } else if (isa<ckks::AddOp, ckks::SubOp, ckks::MulOp>(op)) {
      if (op.getNumOperands() != 2) return op.emitError("expected two ciphertext operands");
      Value b = op.getOperand(1);
      auto rhs = states.find(b);
      if (!isa<lwe::LWECiphertextType>(b.getType()) || rhs == states.end() || s.level != rhs->second.level)
        return op.emitError("binary operation requires the same active Q level");
      const CipherState &t = rhs->second;
      s.sources |= t.sources;
      if (isa<ckks::MulOp>(op)) {
        kind=encnoise::Op::Mul;
        if (s.size != 2 || t.size != 2 || s.scale.twos + t.scale.twos >= kMaxScaleBits ||
            !mulOdd(s.scale.odd, t.scale.odd, s.scale.odd)) return op.emitError("unsupported degree or scale product");
        s.size = 3;
        s.logScale += t.logScale;
        s.scale.twos += t.scale.twos;
        const auto &l = s.scale.meta, &r = t.scale.meta;
        s.scale.meta = round128(l.mantissa.zext(256) * r.mantissa.zext(256), llvm::APInt(1, 1),
                                l.exponent + r.exponent - 254);
      } else {
        if(periodic && !isa<ckks::AddOp>(op)) return op.emitError("unexpected reduction operator");
        kind=encnoise::Op::Add;
        if (s.logScale != t.logScale || !(s.scale == t.scale)) return op.emitError("add/sub requires equal HEIR, physical and metadata scales");
        s.size = std::max(s.size, t.size);
      }
    } else if (auto rot = dyn_cast<ckks::RotateOp>(op)) {
      auto shift = rot.getStaticShiftAttr();
      if (op.getNumOperands() != 1 || s.size != 2 || !shift ||
          !(shift.getType().isIndex() || shift.getType().isSignlessInteger()) || shift.getValue().getBitWidth() > 64)
        return rot.emitError("expected degree-one ciphertext and static signed rotation");
      if(periodic) {
        int64_t shift64=shift.getInt();if(shift64<=0 || shift64>=ledger.period) return rot.emitError("rotation outside period");
        kind=encnoise::Op::Rotate;offset=int(shift64);rotations.push_back(offset);
        uint64_t g=1,base=5;for(unsigned e=offset;e;e>>=1,base=base*base%(2*n)) if(e&1)g=g*base%(2*n);
        keys.push_back(g);
      }
    } else if (isa<ckks::RelinearizeOp>(op)) {
      const int32_t from[] = {0, 1, 2}, to[] = {0, 1};
      auto inputBasis = op.getAttrOfType<DenseI32ArrayAttr>("from_basis");
      auto outputBasis = op.getAttrOfType<DenseI32ArrayAttr>("to_basis");
      if (op.getNumOperands() != 1 || s.size != 3 || !inputBasis || !outputBasis ||
          inputBasis.asArrayRef() != ArrayRef<int32_t>(from) || outputBasis.asArrayRef() != ArrayRef<int32_t>(to))
        return op.emitError("expected canonical 3-to-2 relinearization using evaluator keys");
      s.size = 2;
      kind=encnoise::Op::Relin;
    } else if (auto rs = dyn_cast<ckks::RescaleOp>(op)) {
      auto out = dyn_cast<lwe::LWECiphertextType>(op.getResult(0).getType());
      if (op.getNumOperands() != 1 || s.level <= 0 || !out || out.getCiphertextSpace().getRing() != rs.getToRing())
        return rs.emitError("expected an available prime and the declared destination ring");
      const llvm::APInt last(64, q[s.level]);
      auto enc = cast<lwe::LWECiphertextType>(a.getType()).getEncoding();
      // The pinned HEIR implementation subtracts round(log2(last)), not
      // bit_length(last) nor logDefaultScale; -1/0 are not certified scales.
      s.logScale = cast<lwe::InverseCanonicalEncodingAttr>(lwe::inferModulusSwitchOrRescaleOpEncoding(enc, last)).getScalingFactor();
      if (s.logScale <= 0 || !mulOdd(s.scale.odd, last, s.scale.odd)) return rs.emitError("unsupported rescale precision");
      s.scale.meta = round128(s.scale.meta.mantissa, last, s.scale.meta.exponent - 127);
      --s.level;
      kind=encnoise::Op::Rescale;
    } else return op.emitError("operation outside the read-only CKKS server subset");
    if (!d.matches(op.getResult(0).getType(), s) || (periodic && !op.getAttr(kExact)) || !matchesWitness(op.getAttr(kExact), s.scale))
      return op.emitError("derived level, ordered prime prefix, physical ring, degree or scale disagrees");
    states.try_emplace(op.getResult(0), s);
    if(periodic) {
      encnoise::Edge edge{kind,{},offset,int(s.size)-1,s.level,rational(s.scale.meta)};
      if(kind!=encnoise::Op::W) for(auto v:op.getOperands()) {auto id=ids.find(v);if(id==ids.end()) return op.emitError("unbound arithmetic operand");edge.inputs.push_back(id->second);}
      ids[op.getResult(0)]=int(ledger.edges.size());ledger.edges.push_back(std::move(edge));
    }
  }
  if(periodic) {
    auto rot=spec.getAs<DenseI64ArrayAttr>("rotations"),gal=spec.getAs<DenseI64ArrayAttr>("galois_keys");
    if(!rot || !gal || rot.asArrayRef()!=ArrayRef<int64_t>(rotations) || gal.asArrayRef()!=ArrayRef<int64_t>(keys))
      return m.emitError("actual rotation SSA differs from rotation or Galois key inventory");
    auto proof=encnoise::verify(ledger); if(proof.verdict!=encnoise::Verdict::Accept) return m.emitError()<<"periodic SSA proof: "<<proof.diagnostic;
    if(reconstructed)*reconstructed=std::move(ledger);
  } else if(reconstructed) return m.emitError("periodic contract required");
  return success();
}

} // namespace snabf::ckksartifact
