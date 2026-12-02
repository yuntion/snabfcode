#include "EncMatvecNoise.h"
#include "EncMatvecCenter.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <numeric>
#include <set>
#include <stdexcept>

namespace snabf::encnoise {
namespace {
using R = mpq_class;
using Z = mpz_class;
R word(uint64_t u) { return R(std::to_string(u)); }
R two(int d) { return d<0 ? R(1,Z(1)<<-d) : R(Z(1)<<d); }
Z floorQ(const R &a) { return a.get_num()/a.get_den(); }  // all support envelopes are nonnegative
void need(bool ok,const std::string &why) { if (!ok) throw std::invalid_argument(why); }
bool prime(uint64_t v) {
  if (v<3 || !(v&1)) return false;
  // Deterministic Miller-Rabin for the complete uint64 range; GMP keeps the
  // standalone consumer independent of Pass 3 and of native integer width.
  Z n(std::to_string(v)), ex=n-1, x, a;
  unsigned s=mpz_scan1(ex.get_mpz_t(),0); ex>>=s;
  for (unsigned long w: {2ul,325ul,9375ul,28178ul,450775ul,9780504ul,1795265022ul}) {
    a=w; if (a%n==0) continue;
    mpz_powm(x.get_mpz_t(),a.get_mpz_t(),ex.get_mpz_t(),n.get_mpz_t());
    if (x==1 || x==n-1) continue;
    unsigned i=1; for (;i<s;++i) { x=(x*x)%n; if (x==n-1) break; }
    if (i==s) return false;
  }
  return true;
}
R rn128(const R &r) {
  int e=int(mpz_sizeinbase(r.get_num_mpz_t(),2))-int(mpz_sizeinbase(r.get_den_mpz_t(),2));
  if (r<two(e)) --e;
  const R ulp=two(e-127), norm=r/ulp;
  Z z=floorQ(norm);const R rem=norm-z;
  if (rem>R(1,2) || (rem==R(1,2) && mpz_odd_p(z.get_mpz_t()))) ++z;
  return R(z)*ulp;
}
struct State { std::vector<R> tile; R err, coeff, scale; };
R peak(const std::vector<R> &v) { return *std::max_element(v.begin(),v.end()); }

void checkShape(const Request &r) {
  need(r.model==modelV1,"unsupported or absent sampler/encoder model");
  need(!r.domain.empty() && r.w_domain==r.domain && r.x_domain==r.domain &&
       r.w_fresh=="fresh-pk" && r.x_fresh=="fresh-pk","both inputs require the same fresh public-key domain");
  need(r.n>=1024 && r.n<=65536 && std::has_single_bit(unsigned(r.n)),"unsupported standard ring degree");
  need(r.rows>0 && r.columns>0 && r.rows<=64 && r.columns<=64 &&
       r.period==int(std::bit_ceil(unsigned(std::max(r.rows,r.columns)))) && (r.n/2)%r.period==0,"unsupported periodic packing");
  need(std::isfinite(r.abs_w) && r.abs_w>=0 && std::isfinite(r.abs_x) && r.abs_x>=0 &&
       std::isfinite(r.tolerance) && r.tolerance>0 && std::isfinite(r.failure_bits) && r.failure_bits>0,"missing input/precision/failure domain");
  need(r.q.size()==2 && r.p.size()==1 && r.log_scale>=1 && r.log_scale<=53,"unsupported Q/P or Float64 encoder branch");
  std::set<uint64_t> seen;
  for (uint64_t p:{r.q[0],r.q[1],r.p[0]})
    need(p<(uint64_t(1)<<61) && p%(2*r.n)==1 && seen.insert(p).second && prime(p),"invalid ordered NTT basis");
  need(r.schedule==Schedule::Lazy || r.schedule==Schedule::PerTerm,"unknown schedule");
  std::vector<int> wanted;
  for (int d=0;d<r.period;++d) for (int i=0;i<r.rows;++i) if ((i+d)%r.period<r.columns) {wanted.push_back(d);break;}
  need(r.diagonals==wanted,"shape/offset disagreement");
}

// Validate the complete physical word before considering any budget failure:
// an invalid later instruction must not be misreported as a recoverable budget.
void checkEdges(const Request &r,const R &s,const R &out) {
  size_t at=0;const std::string one=s.get_str(), sq=R(s*s).get_str(), rs=out.get_str();
  auto take=[&](Op op,std::vector<int> args,int d,int degree,int level,const std::string &scale) {
    const auto err="SSA op/parents/offset/degree/level/scale at edge "+std::to_string(at);
    need(at<r.edges.size(),err);
    const auto &e=r.edges[at];need(e.op==op && e.inputs==args && e.diagonal==d && e.degree==degree &&
      e.level==level && e.scale==scale,err);return int(at++);
  };
  const int x=take(Op::X,{},-1,1,1,one);
  std::vector<int> w;for(int d:r.diagonals) w.push_back(take(Op::W,{},d,1,1,one));
  auto reduce=[&](int i){int j=take(Op::Relin,{i},-1,1,1,sq);return take(Op::Rescale,{j},-1,1,0,rs);};
  int acc=-1;const bool lazy=r.schedule==Schedule::Lazy;
  for(size_t j=0;j<w.size();++j) {
    int d=r.diagonals[j], b=d?take(Op::Rotate,{x},d,1,1,one):x;
    int z=take(Op::Mul,{w[j],b},-1,2,1,sq);if(!lazy) z=reduce(z);
    acc=acc<0?z:take(Op::Add,{acc,z},-1,lazy?2:1,lazy?1:0,lazy?sq:rs);
  }
  if(lazy) acc=reduce(acc);
  need(at==r.edges.size() && r.sink==acc,"extra, missing or wrong returned SSA value");
}
} // namespace

std::string rescaleMetadata(int d,uint64_t q) {
  need(d>=1 && d<=53 && q>1,"invalid scale division");return rn128(two(2*d)/word(q)).get_str();
}

Result verify(const Request &r) {
  Result res;
  try {
    checkShape(r);
    const R n=r.n,S=r.period,F=two(r.log_scale),p=word(r.p[0]),q0=word(r.q[0]),q1=word(r.q[1]);
    const R out=rn128(F*F/q1), qFull=q0*q1, kap(46341,65536);
    checkEdges(r,F,out);
    // Singleton P correction: float(y)/float(P) can round up to one only
    // within 4 ulps (relative) of P. No such correction for P below 2^50.
    R hp=(p-1)/2; if (p>=two(50)) hp+=floorQ(p/two(50))+1;
    const R pk=floorQ((19*(2*n+1)+(n+1)*hp)/p);
    const R sw=floorQ((19*n*(q0+q1)+(n+1)*hp)/p);
    const unsigned logN=std::countr_zero(unsigned(r.n));
    need(q1+(3+2*logN)*q0<two(64),"unsupported rescale NTT word envelope");
    std::vector<State> states;states.reserve(r.edges.size());
    for(size_t j=0;j<r.edges.size();++j) {
      const Edge &e=r.edges[j];const R Q=e.level?qFull:q0;
      State v{std::vector<R>(r.period),0,0,R(e.scale)};
      R raw=0,source=0,enc=0,switching=0,round=0,left=0,right=0,cross=0,drift=0;
      if(e.op==Op::W || e.op==Op::X) {
        const bool w=e.op==Op::W;const R b(w?r.abs_w:r.abs_x);
        for(int i=0;i<r.period;++i) if(w?(i<r.rows && (i+e.diagonal)%r.period<r.columns):i<r.columns) v.tile[i]=b;
        // Guard actual Float64 DIF roots. An envelope >=2^-300 also covers
        // subnormal input tails. Multiplication by F is an exact binary shift.
        const R h=b==0?R(0):R(std::max(b,two(-300))*std::countr_zero(unsigned(r.period))/two(44));
        const R t=F*(b+h);need(t<two(60),"unsupported fixed-point range");
        const R u=b==0?R(0):R(1+(t+1)/two(51));
        const R plaintext=floorQ(t+u);
        for(const R &q:{q0,q1}) need(std::max(q,plaintext)+2*q*logN<two(64),"unsupported encoding NTT word range");
        enc=2*S*(F*h+u);source=kap*n*pk;raw=plaintext+pk;v.err=enc+source;
      } else {
        const State &a=states[e.inputs[0]];v.tile=a.tile;
        switch(e.op) {
        case Op::Rotate: case Op::Relin:
          if(e.op==Op::Rotate) std::rotate(v.tile.begin(),v.tile.begin()+e.diagonal,v.tile.end());
          switching=kap*n*sw;v.err=a.err+switching;raw=a.coeff+sw;break;
        case Op::Mul: {
          const State &b=states[e.inputs[1]];
          left=a.scale*peak(a.tile)*b.err;right=b.scale*peak(b.tile)*a.err;cross=a.err*b.err;
          for(int i=0;i<r.period;++i)v.tile[i]*=b.tile[i];
          v.err=left+right+cross;raw=n*a.coeff*b.coeff;break;
        }
        case Op::Add: {
          const State &b=states[e.inputs[1]];
          for(int i=0;i<r.period;++i)v.tile[i]+=b.tile[i];
          v.err=a.err+b.err;raw=a.coeff+b.coeff;break;
        }
        case Op::Rescale: {
          const R h=(q1-1)/2;round=(kap*n+n*n/2)*h/q1;
          drift=abs(a.scale/q1-v.scale)*peak(a.tile);
          v.err=a.err/q1+round+drift;raw=(a.coeff+(n+1)*h)/q1;break;
        }
        default:throw std::invalid_argument("unsupported arithmetic");
        }
      }
      // Inverse DFT on ALL N conjugate embeddings of the unreduced candidate:
      // each coefficient's absolute ideal contribution <= Delta * mean(tile).
      const R inverse=v.scale*std::accumulate(v.tile.begin(),v.tile.end(),R(0))/S+v.err;
      const R bound=std::min(raw,inverse);v.coeff=floorQ(bound);
      res.rows.push_back({int(j),e.degree,e.level,Q.get_str(),v.scale.get_str(),peak(v.tile).get_str(),v.err.get_str(),
        v.coeff.get_str(),raw.get_str(),inverse.get_str(),source.get_str(),enc.get_str(),switching.get_str(),
        round.get_str(),left.get_str(),right.get_str(),cross.get_str(),drift.get_str()});
      if(!detail::strictCentered(bound,Q)) {res.verdict=Verdict::Budget;res.diagnostic="centered coefficient budget at edge "+std::to_string(j);return res;}
      states.push_back(std::move(v));
    }
    const R normalized=states.back().err/out;res.normalized_error=normalized.get_str();
    if(normalized>R(r.tolerance)) {res.verdict=Verdict::Budget;res.diagnostic="canonical precision budget at sink "+std::to_string(r.sink);return res;}
    res.verdict=Verdict::Accept;res.diagnostic="complete deterministic guarded canonical support";
  } catch(const std::exception &e) {res.verdict=Verdict::Unsupported;res.diagnostic=e.what();}
  return res;
}
} // namespace snabf::encnoise
