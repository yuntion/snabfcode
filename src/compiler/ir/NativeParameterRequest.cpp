#include "NativeParameterRequest.h"
#include <bit>
#include <climits>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace snabf::native {
namespace {
using llvm::StringRef;
using Object = llvm::json::Object;
void need(bool ok, StringRef msg) { if (!ok) throw std::invalid_argument(msg.str()); }
uint32_t u32(const Object &o, StringRef field) {
  auto v=o.getInteger(field);
  need(v && *v>=0 && uint64_t(*v)<=UINT32_MAX,"invalid unsigned parameter coordinate: "+field.str());
  return static_cast<uint32_t>(*v);
}
double value(const Object &o, StringRef field) {
  // Wire floats are exact binary64 words. The public JSON accepts numbers;
  // this encoding avoids disagreement over locale and decimal renderers.
  auto v=o.getString(field); uint64_t bits=0;
  need(v && v->size()==16 && v->find_first_not_of("0123456789abcdef")==StringRef::npos &&
       !v->getAsInteger(16,bits),"invalid binary64 coordinate: "+field.str());
  double x=std::bit_cast<double>(bits);
  need(std::isfinite(x),"nonfinite binary64 coordinate: "+field.str()); return x;
}
} // namespace

NativeParameterRequest parseNativeParameterRequest(StringRef bytes) {
  auto v=llvm::json::parse(bytes);
  if (!v) throw std::invalid_argument(llvm::toString(v.takeError()));
  auto *o=v->getAsObject();
  need(o && o->size()==7 && o->getString("schema")=="snabf.native-parameters.v1" &&
       llvm::formatv("{0}",*v).str()==bytes,"invalid/noncanonical parameter carrier");
  auto *s=o->getObject("space");
  need(s && s->size()==12,"invalid parameter space keys");
  auto cfg=std::make_shared<ir::CryptoParameterSpace>();
  auto *rings=s->getArray("candidate_rings"); need(rings && !rings->empty(),"empty ring search");
  for(auto &x:*rings){auto n=x.getAsInteger();need(n && *n>0 && uint64_t(*n)<=UINT32_MAX,"invalid ring");cfg->candidate_rings.push_back(*n);}
  cfg->alpha_min=u32(*s,"alpha_min"); cfg->alpha_max=u32(*s,"alpha_max");
  cfg->max_gadget_trunc_k=u32(*s,"max_gadget_trunc_k");
  cfg->prime_bits_min=value(*s,"prime_bits_min"); cfg->prime_bits_max=value(*s,"prime_bits_max");
  cfg->fresh_error_sigma=value(*s,"fresh_error_sigma");
  cfg->target_precision_bits=value(*s,"target_precision_bits"); cfg->failure_budget_bits=value(*s,"failure_budget_bits");
  cfg->security_target_bits=value(*s,"security_target_bits");
  auto *sd=s->getObject("secret_dist");need(sd && sd->size()==3,"invalid secret distribution keys");
  auto sk=sd->getString("kind");auto model=s->getString("attack_model");
  if(sk=="UniformTernary") cfg->secret_dist.kind=ir::SecretKind::UniformTernary;
  else if(sk=="BalancedSparseTernary") cfg->secret_dist.kind=ir::SecretKind::BalancedSparseTernary;
  else if(sk=="SignedSparseTernary") cfg->secret_dist.kind=ir::SecretKind::SignedSparseTernary;
  else if(sk=="DiscreteGaussian") cfg->secret_dist.kind=ir::SecretKind::DiscreteGaussian;
  else throw std::invalid_argument("unknown secret kind");
  cfg->secret_dist.hamming_weight=u32(*sd,"hamming_weight");cfg->secret_dist.gaussian_sigma=value(*sd,"gaussian_sigma");
  if(model=="ClassicalRough")cfg->attack_model=ir::AttackModel::ClassicalRough;
  else if(model=="ClassicalMatzov")cfg->attack_model=ir::AttackModel::ClassicalMatzov;
  else if(model=="QuantumRough")cfg->attack_model=ir::AttackModel::QuantumRough;
  else throw std::invalid_argument("unknown attack model");
  cfg->validate();
  cfg->requireCurrentEvidenceProfile();
  NativeParameterRequest r;
  r.space=cfg;r.wire=bytes.str();r.slots=u32(*o,"slots");
  const auto qs=u32(*o,"q_count"), margin=u32(*o,"aux_margin_bits");
  need(qs && qs<=INT_MAX && margin<=INT_MAX && std::has_single_bit(r.slots),"invalid circuit packing constraint");
  r.qCount=int(qs);r.auxMargin=int(margin);auto mode=o->getString("scale_mode");
  need(mode=="wide" || mode=="narrow","unsupported scale mode");r.wide=mode=="wide";
  auto *caps=o->getObject("caps");need(caps && caps->size()==cfg->candidate_rings.size(),"missing ring envelope");
  for(auto n:cfg->candidate_rings){const auto c=u32(*caps,std::to_string(n));
    // Pinned Lattigo v6.2.0 rlwe.{MinLogN,MaxLogN}; this is a backend
    // capability bound, not a list of rings or graph-specific search policy.
    need(n>=16 && n<=1u<<20,"ring unsupported by the pinned backend");
    need(qs<=64 && cfg->prime_bits_max<=60,"unsupported native concrete basis");
    const unsigned maxGrid=16*std::max(n/512u,1u);
    need(c && c<=maxGrid,"invalid measured envelope width");r.cap.emplace(n,int(c));}
  return r;
}

void specializeParameterRequest(const NativeParameterRequest &r,StringRef bytes,StringRef ports,
                                pass3::Options &chosen,NativeArithmeticProgram &out,pass3::Solution &solution,size_t &attempts) {
  const auto &s=*r.space;
  // The current emitted Go uses exact binary64 input words and these concrete
  // prime/gadget kernels. A model outside their supported domain cannot emit.
  constexpr int mantissa=std::numeric_limits<double>::digits;
  need(s.prime_bits_min>=20 && s.prime_bits_min<s.prime_bits_max && s.prime_bits_max<=60 &&
       r.auxMargin>=2 && r.auxMargin<60 && r.qCount<=64,"SNABF_UNSUPPORTED_NATIVE_NUMERIC_DOMAIN");
  std::string last="no compatible ring, packing or auxiliary basis";
  for(auto n:s.candidate_rings){
    if(n>INT_MAX || r.slots>n/2)continue;
    for(uint32_t alpha=s.alpha_min;alpha<=std::min(s.alpha_max,2u);++alpha){
      s.requireRingAlpha(n,alpha);
      pass3::Options o;
      o.parameterSpace=r.space;o.parameterRequest=r.wire;
      // A maximum is not a requirement to truncate. Intersect [0, request]
      // with the current backend's {0}; retain the unsigned request verbatim.
      o.alpha=int(alpha);o.maxK=0;o.heterogeneous=r.wide;o.coSlotMagnitude=true;
      o.minBase=s.prime_bits_min;o.primeWidthMin=s.prime_bits_min;o.primeWidthMax=s.prime_bits_max;
      o.minScale=int(std::ceil(s.prime_bits_min));o.maxScale=int(std::min(double(mantissa-1),std::floor(s.prime_bits_max)));
      o.auxMarginBits=r.auxMargin;o.securityCap=r.cap.at(n);o.tolerance=s.precisionTolerance();
      if(o.minScale>o.maxScale)continue;
      ArithmeticOptions a;a.domain={unsigned(std::countr_zero(n)),r.slots};a.qCount=r.qCount;
      a.activationTolerance=o.tolerance;a.polynomial.degrees={3,5,7};a.polynomial.maxDepth=unsigned(r.qCount-1);
      // Template availability is independent of the activation kind. The
      // source, remaining levels and requested error bound filter the frontier.
      a.polynomial.composed=true;a.nativeRelu=true;
      std::string diag;llvm::raw_string_ostream log(diag);NativeArithmeticProgram p;pass3::Solution z;size_t tried=0;
      auto ok=specializeNativeArithmetic(bytes,"original.mlir",ports,a,o,32,p,z,tried,log);attempts+=tried;
      if(mlir::succeeded(ok)){out=std::move(p);solution=std::move(z);chosen=std::move(o);return;}
      last=diag;
    }
  }
  throw std::invalid_argument("SNABF_NATIVE_PARAMETER_SEARCH_EXHAUSTED: "+last);
}
} // namespace snabf::native
