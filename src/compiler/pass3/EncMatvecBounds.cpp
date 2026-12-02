#include "EncMatvecBounds.h"
#include <algorithm>
#include <boost/multiprecision/cpp_int.hpp>
#include <charconv>
#include <stdexcept>

namespace snabf::pass3::encmatvec {
namespace {
void need(bool ok,const char *msg) {
  if (!ok) throw std::invalid_argument(msg);
}
} // namespace
encnoise::Request boundRequest(const Candidate &c, const Ports &ports) {
  c.request.space.requireCurrentEvidenceProfile();
  const auto &z=c.solution;
  need(z.scale>=1 && z.scale<=52 && z.q.size()==2 && !z.p.empty(),"invalid candidate shape/scale");
  c.request.space.requireRingAlpha(c.graph.n,z.p.size());
  need(c.degree.size()==c.graph.edges.size() && z.k.size()==c.degree.size() &&
       std::all_of(z.k.begin(),z.k.end(),[](int k){return k==0;}),"missing SSA degree or unsupported truncation");
  encnoise::Request r;
  r.n=c.graph.n; r.rows=c.request.M; r.columns=c.request.K; r.period=c.period; r.log_scale=z.scale;
  for(auto p:z.q) {need(p>1,"invalid Q word");r.q.push_back(p);}
  for(auto p:z.p) {need(p>1,"invalid P word");r.p.push_back(p);}
  r.abs_w=c.request.absW; r.abs_x=c.request.absX;
  r.tolerance=c.request.space.precisionTolerance(); r.failure_bits=c.request.space.failure_budget_bits;
  r.domain=ports.domain; r.w_domain=ports.wDomain; r.x_domain=ports.xDomain;
  r.w_fresh=ports.wFresh; r.x_fresh=ports.xFresh; r.model=ports.model;
  need(c.schedule==Schedule::Lazy || c.schedule==Schedule::PerTerm,"unknown candidate schedule");
  r.schedule=c.schedule==Schedule::Lazy ? encnoise::Schedule::Lazy : encnoise::Schedule::PerTerm;
  r.diagonals.assign(c.diagonals.begin(),c.diagonals.end()); r.sink=c.graph.sink;
  const auto F=(boost::multiprecision::cpp_int(1)<<z.scale).str();
  const auto F2=(boost::multiprecision::cpp_int(1)<<(2*z.scale)).str();
  const auto out=encnoise::rescaleMetadata(z.scale,r.q[1]);
  using B=encnoise::Op;
  for(size_t i=0;i<c.graph.edges.size();++i) {
    const auto &e=c.graph.edges[i];
    need(e.ring==0 || e.ring==r.n,"unsupported ring change");
    need(e.op==Op::Baby || e.shift==0,"unexpected shift on non-rotation");
    for(auto v:e.inputs) need(v>=0 && size_t(v)<i,"not a prior SSA operand");
    auto parent=[&](size_t j)->const std::string &{return r.edges.at(e.inputs.at(j)).scale;};
    encnoise::Edge b{}; b.inputs=e.inputs; b.degree=c.degree[i]; b.level=e.level; b.diagonal=-1;
    switch(e.op) {
    case Op::Source:
      b.scale=F;
      if(e.id=="x") { b.op=B::X; break; }
      need(e.id.starts_with("w."),"unrecognized fresh source");
      { auto begin=e.id.data()+2, end=e.id.data()+e.id.size();
        auto [at,ec]=std::from_chars(begin,end,b.diagonal);
        need(ec==std::errc{} && at==end && b.diagonal>=0 && "w."+std::to_string(b.diagonal)==e.id,
             "noncanonical encrypted diagonal ID"); }
      b.op=B::W; break;
    case Op::Baby: b.op=B::Rotate; b.diagonal=e.shift; b.scale=parent(0); break;
    case Op::Multiply:
      need(parent(0)==F && parent(1)==F,"unexpected multiply scales");
      b.op=B::Mul; b.scale=F2; break;
    case Op::Add:
      need(parent(0)==parent(1),"unaligned accumulation scales");
      b.op=B::Add; b.scale=parent(0); break;
    case Op::Relin: b.op=B::Relin; b.scale=parent(0); break;
    case Op::Rescale:
      need(parent(0)==F2 && e.level==0,"unexpected rescale level or scale");
      b.op=B::Rescale; b.scale=out; break;
    default: throw std::invalid_argument("unsupported encmatvec SSA instruction");
    }
    r.edges.push_back(std::move(b));
  }
  return r;
}
encnoise::Result checkBounds(const Candidate &c, const Ports &p) {
  auto result=encnoise::verify(boundRequest(c,p));
  if(result.verdict==encnoise::Verdict::Accept) {
    need(result.rows.size()==c.graph.edges.size() && !result.normalized_error.empty(),"incomplete per-SSA proof");
    for(size_t i=0;i<result.rows.size();++i) {
      const auto &row=result.rows[i];
      need(row.index==int(i) && row.degree==c.degree[i] && row.level==c.graph.edges[i].level &&
           !row.coeff.empty() && !row.modulus.empty(),"missing/mismatched coefficient witness");
    }
  }
  return result;
}
Plan selectProved(const Request &r, PinnedEstimator &est, const Ports &p) {
  r.space.requireCurrentEvidenceProfile();
  need(p.model==encnoise::modelV1 && !p.domain.empty() && p.domain==p.wDomain && p.domain==p.xDomain &&
       p.wFresh=="fresh-pk" && p.xFresh=="fresh-pk","unsupported fresh-PK/model contract");
  // B's current certificate covers only this subset. Do not rewrite the
  // request (or remove alpha from the envelope/receipt) to simulate support.
  need(r.M>0 && r.K>0 && r.M<=64 && r.K<=64 && r.space.alpha_min==1 &&
       std::any_of(r.space.candidate_rings.begin(),r.space.candidate_rings.end(),
                   [](unsigned n){return n>=1024 && n<=65536;}),"no supported B-v1 (shape, ring, single P) in request");
  return select(r,est,[&](const Candidate &c,std::string &why) {
    auto b=checkBounds(c,p); why=b.diagnostic;
    switch(b.verdict) {
    case encnoise::Verdict::Accept: return Verdict::Accept;
    case encnoise::Verdict::Budget: return Verdict::Budget;
    default: return Verdict::Unsupported;
    }
  },[](unsigned n,unsigned alpha){return n>=1024 && n<=65536 && alpha==1;});
}
} // namespace snabf::pass3::encmatvec
