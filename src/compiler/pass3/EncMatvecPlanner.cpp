#include "EncMatvecPlanner.h"
#include "ParameterMILP.h"
#include "PrimeInstantiator.h"
#include <algorithm>
#include <bit>
#include <boost/multiprecision/cpp_int.hpp>
#include <cmath>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>

namespace snabf::pass3::encmatvec {
namespace {
using boost::multiprecision::cpp_int;
void require(bool ok, const char *why) {
  if (!ok) throw std::invalid_argument(why);
}
void checkRequest(const Request &r) {
  r.space.requireCurrentEvidenceProfile();
  require(r.M && r.K && std::max(r.M, r.K) <= (1u << 19), "invalid/unsupported matvec extent");
  require(std::isfinite(r.absW) && std::isfinite(r.absX) && r.absW >= 0 && r.absX >= 0,
          "invalid public W/x bound");
  require(r.space.prime_bits_min >= 20 && r.space.prime_bits_max <= 60 &&
          r.space.prime_bits_min < r.space.prime_bits_max, "unsupported concrete prime interval");
}
double upperProduct(double a, double b) {
  if (a == 0 || b == 0) return 0;
  if (a == 1 || b == 1) return a * b;
  double result = std::nextafter(a * b, std::numeric_limits<double>::infinity());
  require(std::isfinite(result), "unrepresentable public magnitude");
  return result;
}
int ceiling(const ir::CryptoParameterSpace &s, unsigned n) {
  // Two Qs, at most four physically supported Ps. No seed profile or estimates by interpolation.
  return std::min<int>(16 * std::max(1u, n / 512),
                       std::ceil((2u + std::min(4u, s.alpha_max)) * s.prime_bits_max));
}
std::optional<int> envelope(const ir::CryptoParameterSpace &s, unsigned n, PinnedEstimator &est) {
  const int step = std::max(1u, n / 512), top = ceiling(s,n);
  auto passed = [&](int cap) { return est.measure(n, (cpp_int(1) << cap).str()).minimum() >= s.security_target_bits; };
  if (passed(top)) return top;
  int lo = (std::min(4 * step, top) + step - 1) / step, hi = (top - 1) / step;
  std::optional<int> selected;
  while (lo <= hi) {
    int m = lo + (hi - lo) / 2;
    if (passed(m * step)) { selected = m * step; lo = m + 1; }
    else hi = m - 1;
  }
  return selected;
}
Security screen(const Candidate &c, PinnedEstimator &est) {
  checkRequest(c.request);
  const auto &s = c.request.space;
  const auto n = c.graph.n;
  const auto &q = c.solution.q, &p = c.solution.p;
  require(n >= 16 && n <= 1<<20 && q.size() == 2 && p.size() >= 1 && p.size() <= 4,
          "unsupported concrete basis shape");
  s.requireRingAlpha(n, p.size());
  const int top = ceiling(s,n), step = std::max(n/512,1);
  require(c.capBits == top || (c.capBits >= 4*step && c.capBits < top && c.capBits % step == 0),
          "envelope outside measured policy grid");
  cpp_int Q = 1, P = 1;
  std::set<int64_t> seen;
  for (auto *v : {&q, &p}) for (auto word : *v) {
    require(word >= 3 && word < (INT64_C(1)<<60) && word % (2LL*n) == 1 &&
            seen.insert(word).second && prime(word) && s.admitsConcretePrimeWidth(word),
            "invalid, duplicate or out-of-space NTT prime");
    (v == &q ? Q : P) *= word;
  }
  for (size_t first=0; first<q.size(); first+=p.size()) {
    cpp_int block = 1;
    for (size_t j=first; j<std::min(q.size(),first+p.size()); ++j) block *= q[j];
    require(P >= (block<<2), "insufficient concrete P block margin");
  }
  cpp_int QP = Q*P, cap = cpp_int(1)<<c.capBits;
  require(QP < cap, "exact QP outside measured envelope");
  return {estimatorPin,"LWE.estimate.rough/classical ADPS16; GSA uSVP, dual_hybrid",
          "iid uniform ternary", "discrete Gaussian sigma=3.2 (estimator model for bounded sampler)",
          "unbounded",q,p,s.security_target_bits,est.measure(n,cap.str()),est.measure(n,Q.str()),est.measure(n,QP.str())};
}
} // namespace

Candidate skeleton(const Request &r, std::uint32_t n, Schedule schedule) {
  checkRequest(r);
  const auto &rings=r.space.candidate_rings;
  require(std::find(rings.begin(),rings.end(),n)!=rings.end() && n>=16 && n<=1u<<20,
          "ring outside request/backend");
  require(schedule==Schedule::Lazy || schedule==Schedule::PerTerm,"unknown reduction schedule");
  const auto S=std::bit_ceil(std::max(r.M,r.K));
  require(n/2 % S == 0,"period does not tile the physical ring");
  Candidate c{r,S,{},schedule,{}, {}, {}, 0};
  c.graph.n=n; c.graph.levels=2;
  // Differences of [0,K) and [0,M) give both intervals, modulo S. O(S), not O(M*K).
  for (unsigned j=0; j<S; ++j) if (j<r.K || j>S-r.M) c.diagonals.push_back(j);
  // Pass 3 builds a sparse MILP and recursively traverses scale classes on add chains.
  // Fail closed on large ledgers instead of exhausting the compiler stack or memory.
  require(c.diagonals.size()<=1024,"unsupported encrypted diagonal count (>1024)");
  auto emit=[&](std::string id, Op op, int level, std::vector<int> inputs, std::vector<double> gains,
                double mag, int deg, int shift=0) {
    Edge e{std::move(id),op,level,std::move(inputs),std::move(gains),mag}; e.shift=shift;
    int value=int(c.graph.edges.size()); c.graph.edges.push_back(std::move(e)); c.degree.push_back(deg);
    return value;
  };
  const int x=emit("x",Op::Source,1,{},{},r.absX,1);
  for (auto d:c.diagonals) emit("w."+std::to_string(d),Op::Source,1,{},{},r.absW,1);
  const double term=upperProduct(r.absW,r.absX);
  auto reduce=[&](int val, const std::string &id, double mag) {
    int rel=emit("relin."+id,Op::Relin,1,{val},{1},mag,1);
    return emit("rescale."+id,Op::Rescale,0,{rel},{1},mag,1);
  };
  const bool lazy=schedule==Schedule::Lazy;
  int acc=-1; double prefix=0;
  for (unsigned j=0; j<c.diagonals.size(); ++j) {
    auto d=c.diagonals[j]; auto id=std::to_string(d);
    int rot=d ? emit("rot."+id,Op::Baby,1,{x},{1},r.absX,1,d) : x;
    int val=emit("mul."+id,Op::Multiply,1,{int(1+j),rot},{r.absX,r.absW},term,2);
    if (!lazy) val=reduce(val,id,term);
    // For each output row at most K distinct nonpadding x positions contribute.
    prefix=upperProduct(term,std::min(j+1,r.K));
    acc=acc<0 ? val : emit("add."+id,Op::Add,lazy?1:0,{acc,val},{1,1},prefix,lazy?2:1);
  }
  c.graph.sink=lazy ? reduce(acc,"sum",prefix) : acc;
  return c;
}

double Security::minimum() const { return std::min({envelope.minimum(),q.minimum(),qp.minimum()}); }
Security checkSecurity(const Candidate &c, PinnedEstimator &est) {
  auto sec=screen(c,est);
  require(sec.minimum()>=sec.targetBits,"concrete security estimate below requested target");
  return sec;
}
Plan select(const Request &r, PinnedEstimator &est, const BoundsCheck &bounds, const Supports &supports) {
  checkRequest(r);
  require(bool(bounds),"missing per-SSA coefficient/precision checker");
  auto space=std::make_shared<const ir::CryptoParameterSpace>(r.space);
  const auto &rings=space->candidate_rings;
  std::map<unsigned,std::optional<int>> caps;
  std::map<std::pair<unsigned,unsigned>,std::string> lazyBudget;
  std::string last="no supported ring, scale or alpha";
  for (auto schedule:{Schedule::Lazy,Schedule::PerTerm}) for (auto n:rings) {
    if (n<16 || n>1u<<20 || n/2 % std::bit_ceil(std::max(r.M,r.K))) continue;
    Candidate c=skeleton(r,n,schedule);
    for (unsigned alpha=space->alpha_min; alpha<=std::min(4u,space->alpha_max); ++alpha) {
      if (supports && !supports(n,alpha)) continue;
      const auto key=std::make_pair(n,alpha);
      if (schedule==Schedule::PerTerm && !lazyBudget.count(key)) continue;
      if (!caps.count(n)) caps[n]=envelope(*space,n,est);
      if (!caps[n]) { last="no directly measured envelope meets requested security"; continue; }
      c.capBits=*caps[n];
      Options o; o.parameterSpace=space; o.alpha=alpha; o.maxK=0;
      o.heterogeneous=true; o.heirScaleAnchor=true; o.securityCap=c.capBits;
      o.minBase=o.primeWidthMin=space->prime_bits_min; o.primeWidthMax=space->prime_bits_max;
      o.minScale=int(std::ceil(o.primeWidthMin)); o.maxScale=int(std::min(52.,std::floor(o.primeWidthMax)));
      o.tolerance=space->precisionTolerance();
      if (o.minScale>o.maxScale) continue;
      std::optional<Security> checked;
      last="unified Pass 3 found no admitted concrete basis";
      auto sol=firstAdmitted(c.graph,o,[&](const Solution &z) {
        c.solution=z;
        std::string why;
        switch (bounds(c,why)) {
        case Verdict::Unsupported: throw std::invalid_argument("unsupported/missing SSA proof: "+why);
        case Verdict::Budget:
          require(!why.empty(),"missing SSA budget witness");
          last="N="+std::to_string(n)+" alpha="+std::to_string(alpha)+" d="+std::to_string(z.scale)+": "+why;
          if (schedule==Schedule::Lazy) lazyBudget.try_emplace(key,last);
          return false;
        case Verdict::Accept: break;
        default: throw std::invalid_argument("unknown SSA proof verdict");
        }
        auto sec=screen(c,est);
        if (sec.minimum()<sec.targetBits) {last="concrete estimator below requested target"; return false;}
        checked=std::move(sec); return true;
      });
      if (sol) return {std::move(c),std::move(*checked),schedule==Schedule::PerTerm?lazyBudget.at(key):""};
    }
  }
  throw std::runtime_error("encmatvec finite search exhausted: "+last);
}
} // namespace snabf::pass3::encmatvec
