#include "ArtifactPolicy.h"
#include <stdexcept>

namespace snabf::ckksartifact {
using namespace mlir;
DictionaryAttr defaultPolicy(Builder &b) {
  NamedAttrList d;
  // Ordinary periodic clients support the standard rings logN 10..16.
  // Enumerate the capability, not a previously successful cryptographic tuple.
  SmallVector<int64_t> rings;for(unsigned logN=10;logN<=16;++logN)rings.push_back(1LL<<logN);
  d.set("candidate_rings",b.getDenseI64ArrayAttr(rings));
  d.set("alpha_min",b.getI64IntegerAttr(1));d.set("alpha_max",b.getI64IntegerAttr(1));
  d.set("max_gadget_trunc_k",b.getI64IntegerAttr(0));d.set("prime_bits_min",b.getF64FloatAttr(24));
  d.set("prime_bits_max",b.getF64FloatAttr(59));d.set("target_precision_bits",b.getF64FloatAttr(12));
  d.set("security_target_bits",b.getF64FloatAttr(128));d.set("failure_budget_bits",b.getF64FloatAttr(40));
  d.set("fresh_error_sigma",b.getF64FloatAttr(3.2));d.set("attack_model",b.getStringAttr("ClassicalRough"));
  d.set("secret_dist",b.getDictionaryAttr({b.getNamedAttr("kind",b.getStringAttr("UniformTernary")),
        b.getNamedAttr("gaussian_sigma",b.getF64FloatAttr(0)),b.getNamedAttr("hamming_weight",b.getI64IntegerAttr(0))}));
  return d.getDictionary(b.getContext());
}
ir::CryptoParameterSpace readPolicy(DictionaryAttr a) {
  auto need=[](bool ok){if(!ok)throw std::invalid_argument("incomplete or unsupported typed crypto parameter space");};
  auto u=[&](DictionaryAttr d,StringRef k){auto v=d.getAs<IntegerAttr>(k);need(v && v.getType().isSignlessInteger(64) && v.getInt()>=0 && v.getInt()<=UINT32_MAX);return uint32_t(v.getInt());};
  auto f=[&](DictionaryAttr d,StringRef k){auto v=d.getAs<FloatAttr>(k);need(v && v.getType().isF64() && v.getValue().isFinite());return v.getValueAsDouble();};
  need(a && a.size()==12);auto rings=a.getAs<DenseI64ArrayAttr>("candidate_rings");need(bool(rings));
  ir::CryptoParameterSpace s; for(int64_t n:rings.asArrayRef()){need(n>=16 && n<=1<<20);s.candidate_rings.push_back(n);}
  s.alpha_min=u(a,"alpha_min");s.alpha_max=u(a,"alpha_max");s.max_gadget_trunc_k=u(a,"max_gadget_trunc_k");
  s.prime_bits_min=f(a,"prime_bits_min");s.prime_bits_max=f(a,"prime_bits_max");s.target_precision_bits=f(a,"target_precision_bits");
  s.security_target_bits=f(a,"security_target_bits");s.failure_budget_bits=f(a,"failure_budget_bits");s.fresh_error_sigma=f(a,"fresh_error_sigma");
  auto sd=a.getAs<DictionaryAttr>("secret_dist");need(sd && sd.size()==3 && sd.getAs<StringAttr>("kind")=="UniformTernary" &&
    a.getAs<StringAttr>("attack_model")=="ClassicalRough");
  s.secret_dist.hamming_weight=u(sd,"hamming_weight");s.secret_dist.gaussian_sigma=f(sd,"gaussian_sigma");
  s.validate();s.requireCurrentEvidenceProfile();return s;
}
}
