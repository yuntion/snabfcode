#include "pass3/EncMatvecBounds.h"
#include <algorithm>
#include <cmath>
#include <gmpxx.h>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace snabf;
namespace a = pass3::encmatvec;
namespace b = encnoise;
using O = pass3::Op;
namespace {
void must(bool ok,const std::string &s) { if (!ok) throw std::runtime_error(s); }
template<class F> void rejects(const char *test,const char *expected,F f) {
  try { f(); }
  catch(const std::exception &e) {
    must(std::string(e.what()).find(expected)!=std::string::npos,std::string(test)+": unexpected: "+e.what());
    std::cout<<"REJECT "<<test<<": "<<e.what()<<'\n'; return;
  }
  throw std::runtime_error(std::string("incorrectly accepted: ")+test);
}
a::Request request() {
  ir::CryptoParameterSpace s; s.candidate_rings={8192};
  return {s,3,5,1.,0.5};
}
const a::Ports ports{"same-pk","same-pk","same-pk","fresh-pk","fresh-pk",b::modelV1};
void unit() {
  auto r=request();
  for (auto sched:{a::Schedule::Lazy,a::Schedule::PerTerm}) {
    auto c=a::skeleton(r,8192,sched);
    must(c.period==8 && c.diagonals==std::vector<unsigned>({0,1,2,3,4,6,7}),"nonempty diagonals");
    unsigned mul=0,add=0,rot=0,red=0,rs=0;
    for(size_t i=0;i<c.graph.edges.size();++i) {
      auto &e=c.graph.edges[i];
      if(e.op==O::Multiply) { ++mul; must(e.gains==std::vector<double>({r.absX,r.absW}) && c.degree[i]==2,"wrong multiplication gains/degree"); }
      if(e.op==O::Add) { ++add; must(e.gains==std::vector<double>({1,1}) && e.level==(sched==a::Schedule::Lazy) && c.degree[i]==1+int(sched==a::Schedule::Lazy),"wrong prefix"); }
      if(e.op==O::Baby) {++rot;must(e.inputs==std::vector<int>({0}),"wrong x rotation source");}
      red+=e.op==O::Relin; rs+=e.op==O::Rescale;
    }
    must(mul==7 && add==6 && rot==6 && red==rs && red==(sched==a::Schedule::Lazy?1u:7u),"incorrect SSA counts");
  }
  for(unsigned m=1;m<=20;++m) for(unsigned k=1;k<=20;++k) {
    auto s=r; s.M=m; s.K=k; auto c=a::skeleton(s,8192,a::Schedule::Lazy);
    std::vector<unsigned> expected;
    for(unsigned d=0;d<c.period;++d) for(unsigned row=0;row<m;++row)
      if ((row+d)%c.period<k) {expected.push_back(d);break;}
    must(c.diagonals==expected,"offset/shape disagrees with independent row oracle");
  }
  auto bad=r; bad.absX=std::numeric_limits<double>::quiet_NaN();
  rejects("nonfinite X bound","W/x",[&]{a::skeleton(bad,8192,a::Schedule::Lazy);});
  bad=r;bad.space.secret_dist.kind=ir::SecretKind::SignedSparseTernary;bad.space.secret_dist.hamming_weight=64;
  rejects("unmodelled secret","secret law",[&]{a::skeleton(bad,8192,a::Schedule::Lazy);});
  bad=r;bad.space.fresh_error_sigma=2.5;
  rejects("unmodelled error","error profile",[&]{a::skeleton(bad,8192,a::Schedule::Lazy);});
  bad=r;bad.space.attack_model=ir::AttackModel::QuantumRough;
  rejects("unmodelled attack","attack model",[&]{a::skeleton(bad,8192,a::Schedule::Lazy);});
  rejects("absent estimator","estimator unavailable",[]{a::PinnedEstimator est("/nonexistent-snabf-estimator");});
  rejects("relative estimator","absolute estimator",[]{a::PinnedEstimator est("estimator");});
  rejects("missing attack","missing rough attacks",[]{a::Estimate{8192,"2",{{"usvp",170}}}.minimum();});
  rejects("nonfinite attack","nonfinite",[]{a::Estimate{8192,"2",{{"usvp",170},{"dual_hybrid",INFINITY}}}.minimum();});
  std::cout<<"PASS SSA shapes=400 lazy/per-term topology and fail-closed profiles\n";
}
void receipt(const char *label,const a::Plan &plan) {
  const auto &c=plan.candidate; const auto &s=plan.security;
  auto br=a::boundRequest(c,ports);auto proof=a::checkBounds(c,ports);
  must(proof.verdict==b::Verdict::Accept && proof.rows.size()==br.edges.size(),"missing deterministic bound rows");
  must(mpq_class(proof.normalized_error)<=mpq_class(c.request.space.precisionTolerance()),"actual proof exceeds target");
  must(s.pin==a::estimatorPin && s.orderedQ==c.solution.q && s.orderedP==c.solution.p && s.targetBits==c.request.space.security_target_bits,
       "incorrectly bound estimator inputs");
  mpz_class Q=1,P=1;for(auto x:s.orderedQ) Q*=mpz_class(std::to_string(x));for(auto x:s.orderedP) P*=mpz_class(std::to_string(x));
  must(s.envelope.modulus==mpz_class(mpz_class(1)<<c.capBits).get_str() && s.q.modulus==Q.get_str() && s.qp.modulus==mpz_class(Q*P).get_str(),"wrong exact instances");
  std::cout<<std::setprecision(17)<<"PLAN "<<label<<" N="<<c.graph.n<<" d="<<c.solution.scale<<" cap="<<c.capBits
           <<" precision="<<c.request.space.target_precision_bits<<" security="<<s.targetBits<<" failure="<<c.request.space.failure_budget_bits
           <<" lazy="<<(c.schedule==a::Schedule::Lazy)<<" Q[0,1]="<<s.orderedQ[0]<<','<<s.orderedQ[1]<<" P="<<s.orderedP.at(0)
           <<" proven="<<mpq_class(proof.normalized_error).get_d()<<" normalized_exact="<<proof.normalized_error
           <<" tol="<<c.request.space.precisionTolerance()<<" rows="<<proof.rows.size()<<" fallback='"<<plan.fallbackReason<<"'\n";
  for(auto [role,v]:{std::pair{"envelope",&s.envelope},{"Q",&s.q},{"QP",&s.qp}}) {
    must(v->minimum()>=s.targetBits && v->n==unsigned(c.graph.n),"insufficient security instance");
    std::cout<<"SEC "<<label<<' '<<role<<" modulus="<<v->modulus;
    for(auto &[attack,cost]:v->attacks) std::cout<<' '<<attack<<'='<<cost;
    std::cout<<'\n';
  }
  unsigned mul=0,add=0,rot=0,rel=0,rs=0;
  for(size_t i=0;i<proof.rows.size();++i) {
    const auto &e=br.edges[i];const auto &v=proof.rows[i];mpq_class err(v.error);
    must(2*mpq_class(v.coeff)<mpq_class(v.modulus),"centered prefix margin");
    if(e.op==b::Op::X || e.op==b::Op::W) must(mpq_class(v.fresh_pk)>0,"fresh PK missing");
    if(e.op==b::Op::Mul) {++mul;must(mpq_class(v.left)>0 && mpq_class(v.right)>0 && mpq_class(v.cross)>0 &&
      err==mpq_class(v.left)+mpq_class(v.right)+mpq_class(v.cross),"fresh cross or linear errors missing");}
    if(e.op==b::Op::Add) {++add; must(err==mpq_class(proof.rows[e.inputs[0]].error)+mpq_class(proof.rows[e.inputs[1]].error),"discounted sum");}
    if(e.op==b::Op::Rotate || e.op==b::Op::Relin) {
      rot+=e.op==b::Op::Rotate; rel+=e.op==b::Op::Relin;
      must(mpq_class(v.switch_error)>0 && err==mpq_class(proof.rows[e.inputs[0]].error)+mpq_class(v.switch_error),"lost KS error");
    }
    if(e.op==b::Op::Rescale) {++rs;must(mpq_class(v.rounding)>0 && err==mpq_class(proof.rows[e.inputs[0]].error)/mpq_class(std::to_string(br.q[1]))+
      mpq_class(v.rounding)+mpq_class(v.drift),"lost rescale injection");}
    std::cout<<"ROW "<<label<<' '<<i<<' '<<c.graph.edges[i].id<<" degree="<<v.degree<<" L="<<v.level<<" scale="<<v.scale
             <<" coeff="<<v.coeff<<" activeQ="<<v.modulus<<" error="<<v.error<<'\n';
  }
  must(mul==7 && add==6 && rot==6 && rs==rel && rel==(c.schedule==a::Schedule::Lazy?1u:7u),"unexpected real operation counts");
  std::cout<<"COUNT "<<label<<" mul="<<mul<<" add="<<add<<" rot="<<rot<<" relin="<<rel<<" rescale="<<rs<<'\n';
}
void live(const std::string &root) {
  a::PinnedEstimator est(root);
  auto r=request();auto p=a::selectProved(r,est,ports);receipt("default",p);
  auto strict=r;strict.space.target_precision_bits=15;strict.space.security_target_bits=144;strict.space.failure_budget_bits=57;
  auto p2=a::selectProved(strict,est,ports);receipt("custom",p2);
  must(p.candidate.solution.q!=p2.candidate.solution.q || p.candidate.solution.p!=p2.candidate.solution.p,"expected distinct concrete bases");
  auto c=p.candidate;auto z=a::checkSecurity(c,est);
  c.request.space.security_target_bits=std::nextafter(z.minimum(),INFINITY);
  rejects("actual target one ULP above weakest estimate","below requested target",[&]{a::checkSecurity(c,est);});
  c=p.candidate;c.solution.q[0]=1+2LL*c.graph.n*4;
  rejects("tampered modulus","NTT prime",[&]{a::checkSecurity(c,est);});
  c=p.candidate;c.solution.p[0]=c.solution.q[1];
  rejects("duplicated P","NTT prime",[&]{a::checkSecurity(c,est);});
  c=p.candidate;c.capBits=7;
  rejects("unmeasured cap","policy grid",[&]{a::checkSecurity(c,est);});
  auto badports=ports;badports.wFresh="fresh-sk";
  must(a::checkBounds(p.candidate,badports).verdict==b::Verdict::Unsupported,"fresh-sk W incorrectly admitted");
  badports=ports;badports.xDomain="different";
  must(a::checkBounds(p.candidate,badports).verdict==b::Verdict::Unsupported,"other PK x incorrectly admitted");
  c=p.candidate;auto it=std::find_if(c.graph.edges.begin(),c.graph.edges.end(),[](const auto &e){return e.op==O::Add;});
  it->inputs[0]=it->inputs[1];
  must(a::checkBounds(c,ports).verdict==b::Verdict::Unsupported,"missing first product at prefix admitted");
  c=p.candidate;c.schedule=a::Schedule::PerTerm;
  must(a::checkBounds(c,ports).verdict==b::Verdict::Unsupported,"false per-term schedule admitted");
  auto projected=a::boundRequest(p.candidate,ports);
  projected.edges.back().scale="1";
  must(b::verify(projected).verdict==b::Verdict::Unsupported,"wrong final exact scale admitted");
  auto noSingle=r;noSingle.space.alpha_min=2;
  rejects("multi-P only lacks B proof","single P",[&]{a::selectProved(noSingle,est,ports);});
  auto foreign=ports;foreign.model="untested-client";
  rejects("unknown public-key model","model contract",[&]{a::selectProved(r,est,foreign);});
  rejects("missing checker","missing per-SSA",[&]{a::select(r,est,{});});
  int attempts=0;
  rejects("unsupported proof has no fallback","unsupported/missing",[&]{a::select(r,est,[&](const auto &,std::string &s){++attempts;s="test missing evidence";return a::Verdict::Unsupported;});});
  must(attempts==1,"an unsupported proof enabled fallback");
  auto impossible=r;impossible.space.security_target_bits=4096;
  rejects("unattainable measured envelope","no directly measured envelope",[&]{a::selectProved(impossible,est,ports);});
  // Exercise the fallback control flow without claiming that our real lazy
  // fixture failed. Per-term MUST solve a different graph and pass the real B
  // verifier at all its centers, with both actual and envelope estimates.
  auto fallback=a::select(r,est,[&](const a::Candidate &alt,std::string &why) {
    if(alt.schedule==a::Schedule::Lazy) {why="test-only forced lazy budget refusal";return a::Verdict::Budget;}
    auto actual=a::checkBounds(alt,ports);why=actual.diagnostic;
    if(actual.verdict==b::Verdict::Accept) return a::Verdict::Accept;
    return actual.verdict==b::Verdict::Budget ? a::Verdict::Budget : a::Verdict::Unsupported;
  },[](unsigned, unsigned alpha){return alpha==1;});
  must(fallback.candidate.schedule==a::Schedule::PerTerm && fallback.fallbackReason.find("test-only")!=std::string::npos,
       "fallback did not preserve its reason");
  receipt("test-forced-per-term",fallback);
  std::cout<<"PASS real estimator/default+custom, exact words, each prefix, unsupported inputs and targets\n";
}
} // namespace
int main(int argc,char **argv) {
  try {
    if (argc==1) unit();
    else if (argc==3 && std::string(argv[1])=="--estimator") live(argv[2]);
    else if (argc==3 && std::string(argv[1])=="--reject-saturated") {
      // Both pinned rough attacks return +Infinity on this exact Q instance.
      // Do not accept DBL_MAX after downward rounding as a finite measurement.
      a::PinnedEstimator est(argv[2]);
      rejects("no finite raw attack", "estimator unavailable",[&]{est.measure(16384,"3096059026880734904246566913");});
    } else if (argc==3 && std::string(argv[1])=="--reject-estimator") {
      rejects("wrong/dirty estimator checkout","estimator unavailable",[&]{a::PinnedEstimator bad(argv[2]);});
    } else throw std::invalid_argument("usage: EncMatvecPlannerTest [--estimator ROOT | --reject-estimator ROOT | --reject-saturated ROOT]");
    return 0;
  } catch(const std::exception &e) {std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
}
