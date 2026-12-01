#include "NativeLinearRouteNoise.h"
#include "GeneralLinalgImport.h"
#include "NativeCoSlotEntry.h"
#include <bit>
#include <climits>
#include <set>

namespace snabf::native {
namespace {
using Op = pass3::Op;
void check(bool ok) { if (!ok) throw std::invalid_argument("linear site replay mismatch"); }
double unpack(uint64_t word, unsigned bits) {
  return bits == 64 ? std::bit_cast<double>(word) : double(std::bit_cast<float>(uint32_t(word)));
}
bool same(double a, double b) { return std::bit_cast<uint64_t>(a) == std::bit_cast<uint64_t>(b); }
void lowerGain(const pass3::Edge &e, double minimum) {
  check(e.gains.size()==e.inputs.size());
  for (double g:e.gains) check(std::isfinite(g) && g>=minimum);
}

struct Replay {
  const NativeLinearProgram &source;
  const std::map<int,std::vector<double>> &publicOperands;
  pass3::Graph graph;
};

void replaySite(const NativeArithmeticProgram &p, Replay &copy, size_t site, std::set<int> &owned) {
  const auto &m=p.source.matvecs.at(site);
  const auto &schedule=m.candidates.at(p.routeIndices.at(site));
  auto bound=bindLinearRoute(p.source,site,p.routeIndices[site]); check(bool(bound));
  const unsigned w=p.source.width, slots=p.source.domain.encodedSlots, group=1u<<(p.source.domain.logN-1);
  const auto &edges=p.graph.edges;
  const int origin=p.sourceValues.at(m.inputID), output=p.sourceValues.at(m.resultID);
  check(origin>=0 && origin<output && size_t(output)<edges.size());
  auto parent = [&](int i) { const auto &args=edges.at(i).inputs; check(args.size()==1 && args[0]>=origin && args[0]<i);return args[0]; };
  const bool hasBias=std::any_of(m.initialAccumulator.begin(),m.initialAccumulator.end(),[](double b){return b!=0;});
  int rescaled=output;
  if (hasBias) {
    check(edges[output].op==Op::AddPlain); rescaled=parent(output);lowerGain(edges[output],1);
    const auto &v=p.publicOperands.at(output);check(v.size()==w);
    for (unsigned j=0;j<w;++j) check(same(v[j],m.initialAccumulator[j]));
  }
  check(edges.at(rescaled).op==Op::Rescale);lowerGain(edges[rescaled],1);
  std::set<int> region{rescaled};
  std::map<int,unsigned> masks;
  std::vector<std::pair<int,unsigned>> pending{{parent(rescaled),0}};
  while (!pending.empty()) {
    auto [i,giant]=pending.back();pending.pop_back();
    check(i>origin && i<rescaled && region.insert(i).second);
    const auto &e=edges[i];
    switch (e.op) {
    case Op::Mask: masks.emplace(i,giant); break;
    case Op::Giant:
      lowerGain(e,1);
      check(e.routeSite>=0 && size_t(e.routeSite)==site && e.shift>=0 && unsigned(e.shift)<group);
      pending.emplace_back(parent(i),(giant+e.shift)%group);break;
    case Op::Add:
      check(!e.inputs.empty());lowerGain(e,1);
      for (int a:e.inputs) {check(a>origin && a<i);pending.emplace_back(a,giant);}
      break;
    default: check(false);
    }
  }
  const bool zero=schedule.terms.empty();
  check(masks.size()==(zero?1u:schedule.terms.size()));
  std::vector<uint64_t> words(slots,0); size_t term=0;
  for (auto [i,giant]:masks) {
    unsigned baby=0;
    if (!zero) {
      const auto &t=schedule.terms.at(term);check(t.giant==giant);baby=t.baby;
      check(mlir::succeeded(bound->materializeMask(term,words)));
    } else check(giant==0);
    int from=parent(i);
    if (baby) {
      const auto &rotation=edges.at(from);
      check(rotation.op==Op::Baby && parent(from)==origin && rotation.routeSite>=0 &&
            size_t(rotation.routeSite)==site && rotation.shift>=0 && unsigned(rotation.shift)==baby);
      lowerGain(rotation,1);
      region.insert(from); // One rotated value can feed multiple masks.
    } else check(from==origin);
    const auto &v=p.publicOperands.at(i);
    check(v.size()==w || v.size()==slots);
    double maskNorm=0;
    for (size_t j=0;j<v.size();++j) {
      check(same(v[j],unpack(words[j],m.elementBits)));
      maskNorm=std::max(maskNorm,std::abs(v[j]));
    }
    lowerGain(edges[i],maskNorm);
    ++term;
  }
  const int first=*region.begin();check(region.size()==size_t(rescaled-first+1));
  entry::Lanes sourceRows(w,0);
  for (const auto &[_,d]:m.diagonals) for (unsigned j=0;j<w;++j)
    sourceRows[j]+=entry::R(std::abs(unpack(d.rowBits[j],m.elementBits)));
  entry::tag(copy,origin,first,rescaled,sourceRows,site);
  for (int i:region) {
    check(owned.insert(i).second && edges[i].linearEntry==origin &&
          same(edges[i].entryGain,copy.graph.edges[i].entryGain));
  }
}
} // namespace

mlir::FailureOr<pass3::Graph> linearPass3NoiseView(const NativeArithmeticProgram &p,
                                                  const pass3::Options &consumer) {
  if (mlir::failed(verifyLinearSourceBindings(p.source)) || p.routeIndices.size()!=p.source.matvecs.size() ||
      p.graph.edges.size()>INT_MAX) return mlir::failure();
  try {
    Replay copy{p.source,p.publicOperands,p.graph}; std::set<int> owned;
    for (size_t i=0;i<p.source.matvecs.size();++i) replaySite(p,copy,i,owned);
    for (size_t i=0;i<copy.graph.edges.size();++i) {
      auto &e=copy.graph.edges[i];
      if (e.linearEntry<0) continue;
      check(owned.count(int(i)));
      if (!consumer.coSlotMagnitude) { e.linearEntry=-1; e.entryGain=0; }
    }
    return std::move(copy.graph);
  } catch (const std::invalid_argument &) { return mlir::failure(); }
    catch (const std::out_of_range &) { return mlir::failure(); }
}
} // namespace snabf::native
