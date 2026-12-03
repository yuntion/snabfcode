#include "NativeMatvec.h"
#include "HeirEmbedded/ArtifactContract.h"
#include "HeirEmbedded/ArtifactPolicy.h"
#include "pass3/EncMatvecBounds.h"
#include "lib/Dialect/CKKS/IR/CKKSDialect.h"
#include "lib/Dialect/CKKS/IR/CKKSOps.h"
#include "lib/Dialect/LWE/IR/LWETypes.h"
#include "lib/Dialect/ModArith/IR/ModArithTypes.h"
#include "lib/Dialect/RNS/IR/RNSTypes.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Verifier.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include <bit>
#include <cstdlib>
#include <gmpxx.h>

namespace snabf::native::matvec {
using namespace mlir;
using namespace mlir::heir;
namespace em=pass3::encmatvec;
namespace {
void need(bool ok,const char *why) { if(!ok) throw std::invalid_argument(why); }
std::string estimator() {
  auto dir=std::getenv("LATTICE_ESTIMATOR");need(dir && *dir=='/',"set LATTICE_ESTIMATOR to the pinned local checkout");return dir;
}
DictionaryAttr securityAttr(Builder &b,const em::Security &s) {
  auto estimate=[&](const em::Estimate &v){NamedAttrList e,attacks;
    for(auto &[k,z]:v.attacks)attacks.set(k,b.getF64FloatAttr(z));
    e.set("attacks",attacks.getDictionary(b.getContext()));e.set("modulus",b.getStringAttr(v.modulus));
    e.set("n",b.getI64IntegerAttr(v.n));return e.getDictionary(b.getContext());};
  NamedAttrList d;d.set("pin",b.getStringAttr(s.pin));d.set("model",b.getStringAttr(s.model));
  d.set("secret",b.getStringAttr(s.secret));d.set("error",b.getStringAttr(s.error));d.set("samples",b.getStringAttr(s.samples));
  d.set("target",b.getF64FloatAttr(s.targetBits));d.set("ordered_q",b.getDenseI64ArrayAttr(s.orderedQ));d.set("ordered_p",b.getDenseI64ArrayAttr(s.orderedP));
  d.set("envelope",estimate(s.envelope));d.set("q",estimate(s.q));d.set("qp",estimate(s.qp));return d.getDictionary(b.getContext());
}
template<class Range> llvm::json::Array array(const Range &r) { llvm::json::Array a;for(auto v:r)a.push_back(int64_t(v));return a; }
void writeClient(StringRef file,const em::Plan &plan,const Source &source,ArrayRef<int64_t> rot,ArrayRef<int64_t> keys) {
  if(file.empty())return;
  const auto &c=plan.candidate;auto &r=c.request;
  llvm::json::Object abi{{"schema","snabf.native-periodic-client.v1"},{"domain",source.domain.str()},
    {"freshness","fresh-pk"},{"model",encnoise::modelV1},{"rows",r.M},{"columns",r.K},{"period",c.period},
    {"N",c.graph.n},{"slots",c.graph.n/2},{"abs_w",r.absW},{"abs_x",r.absX},{"q",array(c.solution.q)},
    {"p",array(c.solution.p)},{"log_scale",c.solution.scale},{"diagonals",array(c.diagonals)},
    {"rotations",array(rot)},{"galois_keys",array(keys)},{"relin",true},{"rotate","left"},
    {"packing","repeat-zero-padded-period"},{"weight_slot","W[i,(i+d)%period] or zero"},
    {"schedule",c.schedule==em::Schedule::Lazy?"lazy":"per-term"},{"tolerance",r.space.precisionTolerance()},
    {"min_classical_bits",plan.security.minimum()}};
  std::error_code ec;llvm::raw_fd_ostream out(file,ec,llvm::sys::fs::OF_None);need(!ec,"cannot open client ABI");
  out<<llvm::formatv("{0:2}\n",llvm::json::Value(std::move(abi)));out.flush();need(!out.has_error(),"cannot write client ABI");
}

// The schedule and ordered operands come from the unified planner. Types,
// ring prefixes and both scale interpretations are materialized from its integers.
LogicalResult materialize(ModuleOp m,const Source &src,DictionaryAttr policy,const em::Plan &plan,StringRef client) {
  const auto &c=plan.candidate;const auto &z=c.solution;const int N=c.graph.n;
  auto *ctx=m.getContext();OpBuilder b(ctx);auto loc=m.getLoc();
  SmallVector<int64_t> qp(z.q.begin(),z.q.end());llvm::append_range(qp,z.p);
  auto all=lwe::getRlweRNSRing(ctx,qp,N);if(failed(all))return m.emitError("cannot construct ordered QP ring");
  auto basis=cast<rns::RNSType>(all->getCoefficientType());
  SmallVector<IntegerAttr> chain;
  for(Type t:basis.getBasisTypes().take_front(z.q.size()))chain.push_back(cast<mod_arith::ModArithType>(t).getModulus());
  auto scheme=ckks::SchemeParamAttr::get(ctx,std::countr_zero(unsigned(N)),b.getDenseI64ArrayAttr(z.q),
    b.getDenseI64ArrayAttr(z.p),z.scale,ckks::CKKSEncryptionType::pk,ckks::CKKSEncryptionTechnique::extended,nullptr);
  auto type=[&](int level,int size,int scale) {
    auto ring=lwe::getRlweRNSRingWithLevel(*all,level);
    auto enc=lwe::InverseCanonicalEncodingAttr::get(ctx,scale);
    return lwe::LWECiphertextType::get(ctx,enc,lwe::CiphertextSpaceAttr::get(ctx,ring,lwe::LweEncryptionType::mix,size),
          lwe::KeyAttr::get(ctx,0),lwe::ModulusChainAttr::get(ctx,chain,level));};
  auto square=lwe::InverseCanonicalEncodingAttr::get(ctx,2*z.scale);
  int dropped=cast<lwe::InverseCanonicalEncodingAttr>(lwe::inferModulusSwitchOrRescaleOpEncoding(square,chain[1].getValue())).getScalingFactor();
  need(dropped>0,"nonpositive HEIR rescale exponent");
  auto in=type(1,2,z.scale),out=type(0,2,dropped);
  auto weights=RankedTensorType::get({int64_t(c.diagonals.size())},in,b.getStringAttr(ckksartifact::layout));
  auto pow2=[&](int k){return b.getStringAttr(mpz_class(mpz_class(1)<<k).get_str());};
  auto inputScale=pow2(z.scale),sqScale=pow2(2*z.scale);
  auto quotient=b.getStringAttr(sqScale.str()+"/"+std::to_string(z.q[1]));
  m.getBody()->clear();m->setAttr("scheme.ckks",b.getUnitAttr());m->setAttr("snabf.ks_rns",TypeAttr::get(basis));
  m->setAttr("snabf.key_domain",src.domain);m->setAttr("ckks.schemeParam",scheme);
  b.setInsertionPointToEnd(m.getBody());auto f=func::FuncOp::create(b,loc,"eval",b.getFunctionType({weights,in},{out}));
  for(unsigned i=0;i<2;++i){f.setArgAttr(i,"snabf.abs_bound",i?src.absX:src.absW);f.setArgAttr(i,"snabf.key_domain",src.domain);
    f.setArgAttr(i,"snabf.freshness",b.getStringAttr("fresh-pk"));f.setArgAttr(i,ckksartifact::kExact,inputScale);}
  f.setResultAttr(0,ckksartifact::kExact,quotient);auto block=f.addEntryBlock();b.setInsertionPointToEnd(block);
  std::vector<Value> values;SmallVector<int64_t> rot,keys,offsets(c.diagonals.begin(),c.diagonals.end());
  for(auto [i,e]:llvm::enumerate(c.graph.edges)) {
    int level=e.level,deg=c.degree.at(i);Value result;StringAttr exact;
    auto arg=[&values,&inputs=e.inputs](size_t k) {return values.at(inputs.at(k));};
    using O=pass3::Op;
    switch(e.op) {
    case O::Source:
      if(i==0){values.push_back(block->getArgument(1));continue;}
      result=tensor::ExtractOp::create(b,loc,block->getArgument(0),ValueRange{arith::ConstantIndexOp::create(b,loc,i-1)});
      exact=inputScale;break;
    case O::Baby: {
      result=ckks::RotateOp::create(b,loc,in,arg(0),Value{},b.getI64IntegerAttr(e.shift));exact=inputScale;rot.push_back(e.shift);
      uint64_t g=1,a=5;for(unsigned v=e.shift;v;v>>=1,a=a*a%(2*N)) if(v&1)g=g*a%(2*N);keys.push_back(g);break;}
    case O::Multiply: result=ckks::MulOp::create(b,loc,type(level,1+deg,2*z.scale),arg(0),arg(1));exact=sqScale;break;
    case O::Add: result=ckks::AddOp::create(b,loc,arg(0).getType(),arg(0),arg(1));exact=level?sqScale:quotient;break;
    case O::Relin: result=ckks::RelinearizeOp::create(b,loc,type(level,1+deg,2*z.scale),arg(0),ArrayRef<int32_t>{0,1,2},ArrayRef<int32_t>{0,1},Value{});exact=sqScale;break;
    case O::Rescale: result=ckks::RescaleOp::create(b,loc,out,arg(0),out.getCiphertextSpace().getRing());exact=quotient;break;
    default:return m.emitError("unsupported unified schedule operation");}
    result.getDefiningOp()->setAttr(ckksartifact::kExact,exact);values.push_back(result);
  }
  func::ReturnOp::create(b,loc,values.at(c.graph.sink));NamedAttrList spec;
  spec.set("rows",b.getI64IntegerAttr(src.rows));spec.set("columns",b.getI64IntegerAttr(src.columns));
  spec.set("period",b.getI64IntegerAttr(c.period));spec.set("diagonals",b.getDenseI64ArrayAttr(offsets));
  spec.set("rotations",b.getDenseI64ArrayAttr(rot));spec.set("galois_keys",b.getDenseI64ArrayAttr(keys));spec.set("relin",b.getBoolAttr(true));
  spec.set("schedule",b.getStringAttr(c.schedule==em::Schedule::Lazy?"lazy":"per-term"));spec.set("model",b.getStringAttr(encnoise::modelV1));
  spec.set("policy",policy);spec.set("tolerance",b.getF64FloatAttr(c.request.space.precisionTolerance()));
  spec.set("failure_bits",b.getF64FloatAttr(c.request.space.failure_budget_bits));spec.set("cap_bits",b.getI64IntegerAttr(c.capBits));
  spec.set("security",securityAttr(b,plan.security));m->setAttr(ckksartifact::contract,spec.getDictionary(ctx));
  if(failed(ckksartifact::checkInput(m,scheme)) || failed(verify(m)))return failure();
  writeClient(client,plan,src,rot,keys);return success();
}
}

LogicalResult plan(ModuleOp m,StringRef spaceFile,StringRef client) {
  try {
    auto src=readSource(m);if(failed(src))return failure();Builder b(m.getContext());auto policy=ckksartifact::defaultPolicy(b);
    if(!spaceFile.empty()){auto bytes=llvm::MemoryBuffer::getFile(spaceFile);need(bool(bytes),"cannot read typed parameter request");
      auto wire=dyn_cast_or_null<DictionaryAttr>(parseAttribute((*bytes)->getBuffer().trim(),m.getContext()));
      need(bool(wire),"expected typed parameter dictionary");
      if(!wire.get("candidate_rings")) {NamedAttrList inherit(wire);inherit.set("candidate_rings",policy.get("candidate_rings"));
        wire=inherit.getDictionary(m.getContext());}
      policy=wire;}
    auto space=ckksartifact::readPolicy(policy);auto domain=src->domain.str();
    em::PinnedEstimator oracle(estimator());em::Ports ports{domain,domain,domain,"fresh-pk","fresh-pk",encnoise::modelV1};
    auto plan=em::selectProved({space,src->rows,src->columns,src->absW.getValueAsDouble(),src->absX.getValueAsDouble()},oracle,ports);
    return materialize(m,*src,policy,plan,client);
  } catch(const std::exception &e){return m.emitError()<<"native matvec: "<<e.what();}
}

static void writeAudit(StringRef file,const encnoise::Request &r) {
  auto proof=encnoise::verify(r);need(proof.verdict==encnoise::Verdict::Accept,"cannot export an incomplete proof");
  const char *names[]={"x","w","rotate","mul","add","relin","rescale"};llvm::json::Array ops,rows;
  for(const auto &e:r.edges)ops.push_back(llvm::json::Array{names[int(e.op)],e.diagonal,e.degree,e.level,e.scale,array(e.inputs)});
  for(const auto &z:proof.rows)rows.push_back(llvm::json::Array{z.index,z.degree,z.level,z.modulus,z.scale,z.ideal,z.error,
    z.coeff,z.raw_coeff,z.inverse_coeff,z.fresh_pk,z.encoding,z.switch_error,z.rounding,z.left,z.right,z.cross,z.drift});
  llvm::json::Object req{{"header",llvm::json::Array{r.n,r.rows,r.columns,r.period,r.log_scale,r.abs_w,r.abs_x,r.tolerance,
    r.failure_bits,r.domain,r.w_domain,r.x_domain,r.w_fresh,r.x_fresh,r.model,int(r.schedule),r.sink}},
    {"q",array(r.q)},{"p",array(r.p)},{"ds",array(r.diagonals)},{"edges",std::move(ops)}};
  llvm::json::Object audit{{"schema","snabf.checked-periodic-audit.v1"},{"actual",std::move(req)},
    {"rows",std::move(rows)},{"normalized_error",proof.normalized_error},{"diagnostic",proof.diagnostic}};
  std::error_code ec;llvm::raw_fd_ostream out(file,ec,llvm::sys::fs::OF_None);need(!ec,"cannot open audit output");
  out<<llvm::formatv("{0:2}\n",llvm::json::Value(std::move(audit)));out.flush();need(!out.has_error(),"cannot write audit");
}

LogicalResult check(ModuleOp m,StringRef auditFile) {
  try {
    auto p=m->getAttrOfType<ckks::SchemeParamAttr>("ckks.schemeParam");encnoise::Request r;
    if(failed(ckksartifact::checkInput(m,p,&r)))return failure();
    auto d=m->getAttrOfType<DictionaryAttr>(ckksartifact::contract);
    auto space=ckksartifact::readPolicy(d.getAs<DictionaryAttr>("policy"));em::Request req{space,uint32_t(r.rows),uint32_t(r.columns),r.abs_w,r.abs_x};
    auto c=em::skeleton(req,r.n,r.schedule==encnoise::Schedule::Lazy?em::Schedule::Lazy:em::Schedule::PerTerm);
    c.solution.q.assign(r.q.begin(),r.q.end());c.solution.p.assign(r.p.begin(),r.p.end());c.solution.scale=r.log_scale;
    c.capBits=int(d.getAs<IntegerAttr>("cap_bits").getInt());em::PinnedEstimator oracle(estimator());Builder b(m.getContext());
    auto actual=em::checkSecurity(c,oracle);if(securityAttr(b,actual)!=d.get("security"))return m.emitError("concrete security evidence mismatch");
    if(!auditFile.empty())writeAudit(auditFile,r);
    return success();
  }catch(const std::exception &e){return m.emitError()<<"native matvec checker: "<<e.what();}
}
}
