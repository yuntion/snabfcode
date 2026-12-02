// Test transport only: never linked into search, checker or code generation.
#include "ir/EncMatvecNoise.h"
#include "ir/EncMatvecCenter.h"
#include <iostream>
#include <map>
using namespace snabf::encnoise;
int main(int argc,char**argv) {
  if(argc==2 && std::string(argv[1])=="--boundary") {
    for(mpq_class q: {mpq_class(17),mpq_class("562949952847873"),mpq_class("19807040610162881127007760385")}) {
      mpq_class half=(q-1)/2;
      if(!detail::strictCentered(half-1,q) || detail::strictCentered(half,q) || detail::strictCentered(q/2,q) ||
         detail::strictCentered(half+1,q) || detail::strictCentered(-1,q)) return 1;
    }
    std::cout<<"strict-half: positive interior, exporter endpoint, exact equality, outside, negative verified\n";return 0;
  }
  Request a;int schedule,nd,ne,nq,np;
  if(!(std::cin>>a.n>>a.rows>>a.columns>>a.period>>a.log_scale>>a.abs_w>>a.abs_x>>a.tolerance>>a.failure_bits
    >>a.domain>>a.w_domain>>a.x_domain>>a.w_fresh>>a.x_fresh>>a.model>>schedule>>a.sink>>nq)) return 2;
  a.schedule=static_cast<Schedule>(schedule);
  auto read=[&](auto &v,int n) {if(n<0||n>500) return false;v.resize(n);for(auto &i:v) if(!(std::cin>>i))return false;return true;};
  if(!read(a.q,nq)||!(std::cin>>np)||!read(a.p,np)||!(std::cin>>nd)||!read(a.diagonals,nd)||!(std::cin>>ne)||ne<1||ne>500)return 2;
  static const std::map<std::string,Op> ops={{"x",Op::X},{"w",Op::W},{"rotate",Op::Rotate},{"mul",Op::Mul},{"add",Op::Add},{"relin",Op::Relin},{"rescale",Op::Rescale}};
  for(int i=0;i<ne;++i) {Edge e{};std::string op;int arity;
    if(!(std::cin>>op>>e.diagonal>>e.degree>>e.level>>e.scale>>arity)||!read(e.inputs,arity)||!ops.count(op))return 2;
    e.op=ops.at(op);a.edges.push_back(e);
  }
  std::string extra;if(std::cin>>extra)return 2;
  auto r=verify(a);
  for(const auto &z:r.rows) {std::cout<<z.index<<'\t'<<z.degree<<'\t'<<z.level;
    for(const auto *s:{&z.modulus,&z.scale,&z.ideal,&z.error,&z.coeff,&z.raw_coeff,&z.inverse_coeff,&z.fresh_pk,&z.encoding,&z.switch_error,&z.rounding,&z.left,&z.right,&z.cross,&z.drift})std::cout<<'\t'<<*s;
    std::cout<<'\n';}
  std::cout<<"RESULT\t"<<(r.verdict==Verdict::Accept?"accept":r.verdict==Verdict::Budget?"budget":"unsupported")<<'\t'<<r.normalized_error<<'\t'<<r.diagnostic<<'\n';return 0;
}
