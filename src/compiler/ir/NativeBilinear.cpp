#include "NativeBilinear.h"
#include "pass2/AffineErrorForm.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace snabf::native {
BilinearValue lowerBilinear(NativeArithmeticProgram &p,ir::affine::AffineIntervalAnalyzer &af,
    const std::string &id,BilinearValue left,BilinearValue right) {
  using O=pass3::Op; using Q=mpq_class;
  auto &edges=p.graph.edges;
  const int level=std::min(edges.at(left.e).level,edges.at(right.e).level);
  if(level<1) throw std::invalid_argument("[SNABF_BILINEAR] no active rescale level");
  auto align=[&](int e,const char *side){
    if(edges.at(e).level==level) return e;
    double mag=edges.at(e).magnitude;
    edges.push_back({id+side,O::Drop,level,{e},{1},mag}); return int(edges.size())-1;
  };
  int a=align(left.e,".lhs"), b=align(right.e,".rhs");
  const auto &l=af.slots(left.value), &r=af.slots(right.value);
  if(l.size()!=r.size() || l.empty()) throw std::invalid_argument("[SNABF_BILINEAR] different physical layouts");
  std::vector<ir::affine::Interval> slot; Q inherited=0;
  Q ex(left.approximation),ey(right.approximation);
  for(size_t i=0;i<l.size();++i){
    auto x=l[i].enclosure,y=r[i].enclosure;
    Q xl(x.lo),xh(x.hi),yl(y.lo),yh(y.hi);
    std::array<Q,4> corners{xl*yl,xh*yl,xl*yh,xh*yh};
    auto [lo,hi]=std::minmax_element(corners.begin(),corners.end());
    // Independent interval hull: no false cancellation on reconvergent SSA.
    slot.push_back({pass2::lowerDouble(*lo),pass2::upperDouble(*hi)});
    Q cross=std::max(Q(-xl),xh)*ey+std::max(Q(-yl),yh)*ex+ex*ey;
    inherited=std::max(inherited,cross);
  }
  auto result=af.source(slot);auto box=af.domain(result);double mag=std::max(-box.lo,box.hi);
  // Ordered operands stay ordered, even though the ideal product commutes.
  int mul=edges.size();edges.push_back({id+".mul",O::Multiply,level,{a,b},{edges[b].magnitude,edges[a].magnitude},mag});
  int rel=edges.size();edges.push_back({id+".relin",O::Relin,level,{mul},{1},mag});
  int rs=edges.size();edges.push_back({id,O::Rescale,level-1,{rel},{1},mag});
  return {rs,result,pass2::upperDouble(inherited)};
}
} // namespace snabf::native
