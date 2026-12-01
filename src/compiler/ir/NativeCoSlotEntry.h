#pragma once
#include "pass3/ParameterMILP.h"
#include <algorithm>
#include <cmath>
#include <gmpxx.h>
#include <map>
#include <stdexcept>
#include <vector>

namespace snabf::native::entry {
using R = mpq_class;
using Lanes = std::vector<R>;
inline void require(bool b, const char *why) { if (!b) throw std::invalid_argument(why); }

// Only the single entry's inherited error has a proved lane alignment. The
// fresh uniform envelope follows every operation, including every partial sum.
struct Split { int origin=-1; Lanes lanes; R fresh=0; };
template<class Wire> Split from(const Wire &w, const Wire &origin, int index, size_t width) {
  if (w.id==origin.id) return {index,Lanes(width,w.err),0};
  require(w.split.origin==index && w.split.lanes.size()==width,"mixed or missing co-slot route entry");
  return w.split;
}
template<class Wire> void bind(Wire &w, Split s, int origin, size_t width) {
  require(s.origin==origin && width && s.lanes.size()==width && s.fresh>=0,"invalid co-slot envelope");
  R peak=*std::max_element(s.lanes.begin(),s.lanes.end())+s.fresh;
  require(peak>=0 && peak<=w.err,"co-slot upper exceeds scalar recurrence");
  w.err=peak; w.split=std::move(s);
}
inline Split join(Split a,const Split &b,const R &ga,const R &gb,const R &bias) {
  require(a.origin==b.origin && a.lanes.size()==b.lanes.size() && ga>=0 && gb>=0 && bias>=0,"invalid co-slot addition");
  for(size_t i=0;i<a.lanes.size();++i) a.lanes[i]=ga*a.lanes[i]+gb*b.lanes[i];
  a.fresh=ga*a.fresh+gb*b.fresh+bias; return a;
}
inline Split mask(Split a,const std::vector<double> &v,const R &gain,const R &weight,const R &encoding) {
  require(a.lanes.size()==v.size() && gain>=0 && encoding>=0,"invalid co-slot mask");
  for(size_t i=0;i<v.size();++i) { R m(std::abs(v[i]));require(m<=weight,"co-slot mask exceeds scalar gain");a.lanes[i]*=gain*m; }
  a.fresh=gain*weight*a.fresh+encoding; return a;
}
inline Split rotate(Split a,int shift,const R &injected) {
  require(!a.lanes.empty() && shift>=0 && injected>=0,"invalid co-slot rotation");
  std::rotate(a.lanes.begin(),a.lanes.begin()+size_t(shift)%a.lanes.size(),a.lanes.end());a.fresh+=injected;return a;
}
inline Split rescale(Split a,const R &gain,const R &rounding) {
  require(gain>0 && rounding>=0,"invalid co-slot rescale");
  for(auto &v:a.lanes) v*=gain;
  a.fresh=gain*a.fresh+rounding;return a;
}
template<class Program> void tag(Program &p,int origin,int first,int last,const Lanes &sourceRows, size_t site) {
  using O=pass3::Op;const size_t w=sourceRows.size();
  require(w && p.source.domain.encodedSlots%w==0,"non-periodic co-slot entry");
  std::map<int,Lanes> gain{{origin,Lanes(w,1)}};
  for(int k=first;k<=last;++k) {
    auto &e=p.graph.edges.at(k);Lanes v(w);
    for(size_t j=0;j<w;++j) switch(e.op) {
      case O::Baby:case O::Giant: require(e.inputs.size()==1 && e.shift>=0,"invalid routed rotation");
        v[j]=gain.at(e.inputs[0]).at((j+size_t(e.shift))%w);break;
      case O::Mask:require(e.inputs.size()==1 && p.publicOperands.at(k).size()==w,"invalid routed mask");
        v[j]=gain.at(e.inputs[0])[j]*R(std::abs(p.publicOperands.at(k)[j]));break;
      case O::Add:for(int a:e.inputs)v[j]+=gain.at(a)[j];break;
      case O::Rescale:require(e.inputs.size()==1,"invalid routed rescale");v[j]=gain.at(e.inputs[0])[j];break;
      default:throw std::invalid_argument("unexpected operation in co-slot route");
    }
    const R peak=*std::max_element(v.begin(),v.end());double up=peak.get_d();
    if(std::isfinite(up) && R(up)<peak)up=std::nextafter(up,INFINITY);
    require(std::isfinite(up) && R(up)>=peak,"invalid co-slot upper conversion");
    if (e.op == O::Baby || e.op == O::Giant)
      require(e.routeSite >= 0 && size_t(e.routeSite) == site, "rotation bound to another linear site");
    e.linearEntry=origin;e.entryGain=up;gain.emplace(k,std::move(v));
  }
  require(sourceRows==gain.at(last),"routed gains disagree with original source row sums");
}
} // namespace snabf::native::entry
