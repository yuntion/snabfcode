#include "GeneralLinalgImport.h"
#include "NativeArithmetic.h"
#include "NativePhysical.h"
#include "NativeLinearRouteNoise.h"
#include "NativeCoSlotEntry.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>

using namespace snabf::native;
using V = std::vector<int>;
using M = std::vector<V>;
namespace {
void check(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
const char *spec = R"({"schema":"snabf.native-input-spec.v1","inputs":[{"func_symbol":"probe","arg_index":0,"source_id":"input","classification":"secret","domain":[-2,2]}]})";

std::string vector(const V &v, bool fp) {
  std::string r; for (int x:v) { if (!r.empty()) r+=", "; r+=std::to_string(x); if (fp) r+=".0"; } return r;
}
std::string matrix(const M &m) {
  std::string r; for (const auto &row:m) { if (!r.empty()) r+=", "; r+="["+vector(row,true)+"]"; } return "["+r+"]";
}
enum class Form { Matvec, Rectangle };
std::string fixture(Form f, const V &in, const V &out, const M &m, const V &bias, bool second=false) {
  const auto vt="tensor<"+std::to_string(bias.size())+"xf64>";
  const auto mt="tensor<"+std::to_string(out.size())+"x"+std::to_string(in.size())+"xf64>";
  std::ostringstream s; s << "module { func.func @probe(%x: " << vt << ") -> " << vt << " {\n";
  s << "%b = arith.constant dense<[" << vector(bias,true) << "]> : " << vt << "\n";
  if (f==Form::Matvec) {
    s << "%k = arith.constant dense<" << matrix(m) << "> : " << mt << "\n";
    s << "%y = linalg.matvec ins(%k, %x : " << mt << ", " << vt << ") outs(%b : " << vt << ") -> " << vt << "\n";
  } else {
    const auto emit = [&](const char *lhs,const char *data) {
      s << lhs << " = \"snabf.rect_matvec\"(" << data << ", %b) {weights = dense<" << matrix(m) << "> : " << mt
        << ", in_slots = array<i64: " << vector(in,false) << ">, out_slots = array<i64: " << vector(out,false)
        << ">} : (" << vt << ", " << vt << ") -> " << vt << "\n";
    };
    emit("%y","%x"); if (second) emit("%z","%y");
  }
  s << "return " << (second?"%z":"%y") << " : " << vt << "\n} }\n"; return s.str();
}
NativeLinearProgram derive(const std::string &src) {
  NativeLinearProgram p; std::string why; llvm::raw_string_ostream os(why);
  if (mlir::failed(deriveNativeLinear(src,"generated.mlir",spec,{7,32},p,os))) throw std::runtime_error("derive: "+why);
  return p;
}
bool rejected(const std::string &src) {
  NativeLinearProgram p; std::string why; llvm::raw_string_ostream os(why);
  return mlir::failed(deriveNativeLinear(src,"generated.mlir",spec,{7,32},p,os));
}

// Independent oracle: no diagonal extraction, folding or route enumeration.
void replay(const NativeLinearProgram &p, const M &matrix, const V &src, const V &dst, const V &bias) {
  const auto &m=p.matvecs.at(0); const auto slots=p.domain.encodedSlots;
  check(m.sourceOutsBits.size()==bias.size() && m.initialAccumulator.size()==bias.size(),"outs width");
  check(m.inputSlots==std::vector<unsigned>(src.begin(),src.end()) &&
        m.outputSlots==std::vector<unsigned>(dst.begin(),dst.end()),"coordinate maps");
  for (size_t i=0;i<bias.size();++i)
    check(m.sourceOutsBits[i]==std::bit_cast<uint64_t>(double(bias[i])) && m.initialAccumulator[i]==bias[i],"outs bits");
  std::vector<double> x(slots), want(bias.begin(),bias.end());
  for (unsigned i=0;i<slots;++i) x[i]=double(int(i%p.width)*3-13);
  for (size_t r=0;r<dst.size();++r) for (size_t c=0;c<src.size();++c) want[dst[r]]+=matrix[r][c]*x[src[c]];
  for (size_t k=0;k<m.candidates.size();++k) {
    auto bound=bindLinearRoute(p,0,k);check(bound.has_value(),"cannot bind verified route");
    const auto &route=m.candidates[k]; std::vector<double> got(slots); std::vector<uint64_t> bits(slots);
    for (size_t t=0;t<route.terms.size();++t) {
      check(mlir::succeeded(bound->materializeMask(t,bits)),"candidate mask"); auto [d,b,g]=route.terms[t];
      for (unsigned r=0;r<slots;++r) got[r]+=std::bit_cast<double>(bits[(r+g)%slots])*x[(r+g+b)%slots];
    }
    for (unsigned r=0;r<slots;++r) check(got[r]+m.initialAccumulator[r%p.width]==want[r%p.width],"lane oracle");
  }
}

template<class F> void tamper(const std::string &src, F f) {
  auto p=derive(src); f(p.matvecs[0]); std::vector<uint64_t> bits(p.domain.encodedSlots,99);
  check(mlir::failed(verifyLinearSite(p,0)) && !bindLinearRoute(p,0,0),"forged site bound");
  check(mlir::failed(p.materializeMask(0,0,0,bits)) && bits.front()==99,"forged site emitted mask");
  check(mlir::failed(takeNativeLinearContractReceipt(std::move(p))),"forged site receipted");
}

void contracts() {
  V id(8), zero(8);std::iota(id.begin(),id.end(),0); M signedRows(8,V(8));
  for (int r=0;r<8;++r) { signedRows[r][r]=2; signedRows[r][(r+1)%8]=-2; signedRows[r][(r+4)%8]=1; }
  const auto dense=fixture(Form::Matvec,id,id,signedRows,zero),rect=fixture(Form::Rectangle,id,id,signedRows,zero);
  auto a=derive(dense),b=derive(rect);replay(a,signedRows,id,id,zero);replay(b,signedRows,id,id,zero);
  check(a.matvecs[0].operatorSHA256()==b.matvecs[0].operatorSHA256(),"equivalent operators disagree");
  auto filled=dense; const auto begin=filled.find("%b = "),end=filled.find('\n',begin);
  filled.replace(begin,end-begin,"%c = arith.constant 0.0 : f64\n%e = tensor.empty() : tensor<8xf64>\n%b = linalg.fill ins(%c : f64) outs(%e : tensor<8xf64>) -> tensor<8xf64>");
  auto sameZero=derive(filled);replay(sameZero,signedRows,id,id,zero);
  check(sameZero.matvecs[0].outsKind!=a.matvecs[0].outsKind && sameZero.matvecs[0].operatorSHA256()==a.matvecs[0].operatorSHA256(),"zero fill was not an equivalent accumulator");
  check(a.matvecs[0].weightSHA256!=b.matvecs[0].weightSHA256,"operator and source identity conflated");
  V in{11,2,8,0,13},out{7,14,3},bias(16);bias[7]=3;bias[14]=-4;bias[3]=1;
  const M m{{2,-1,0,3,1},{-1,0,2,-3,0},{0,1,-1,0,2}};
  const auto sparse=fixture(Form::Rectangle,in,out,m,bias);auto p=derive(sparse);replay(p,m,in,out,bias);
  auto v2=takeNativeLinearContractReceipt(std::move(p));check(mlir::succeeded(v2),"v2 receipt rejected");
  auto *c=v2->getArray("matvecs")->front().getAsObject()->getObject("operator_contract");
  check(c && c->getArray("source_outs_bits")->size()==16 && c->getArray("initial_accumulator_f64_bits")->size()==16,"v2 outs receipt");
  M allZero(3,V(5));auto zp=derive(fixture(Form::Rectangle,in,out,allZero,bias));replay(zp,allZero,in,out,bias);
  check(zp.matvecs[0].diagonals.empty(),"zero linear map has a spurious term");
  tamper(sparse,[](auto &s){s.diagonals.begin()->second.rowBits[0]^=1;});
  tamper(sparse,[](auto &s){s.initialAccumulator[7]+=1;});
  tamper(sparse,[](auto &s){s.sourceOutsBits[7]^=1;});
  tamper(sparse,[](auto &s){std::swap(s.inputSlots[0],s.inputSlots[1]);});
  tamper(sparse,[](auto &s){std::swap(s.outputSlots[0],s.outputSlots[1]);});
  tamper(sparse,[](auto &s){s.weightRoundingL1=0.5;});
  tamper(sparse,[](auto &s){s.biasRounding=0.25;});
  tamper(sparse,[](auto &s){s.candidates[0].terms[0].giant^=1;});
  tamper(sparse,[](auto &s){s.candidates[0].galoisKeys.push_back(99);});
  tamper(sparse,[](auto &s){s.inputID+=".forged";});
  auto snap=derive(sparse);auto bound=bindLinearRoute(snap,0,0);std::vector<uint64_t> before(32),after(32);
  check(bound && mlir::succeeded(bound->materializeMask(0,before)),"snapshot bind");
  snap.matvecs[0].diagonals.clear();check(!bindLinearRoute(snap,0,0),"mutated program rebound");
  check(mlir::succeeded(bound->materializeMask(0,after)) && after==before,"bound mask changed after tamper");
  auto chain=derive(fixture(Form::Rectangle,id,id,signedRows,zero,true));check(chain.matvecs.size()==2,"chain sites");
  std::swap(chain.matvecs[0],chain.matvecs[1]);
  check(mlir::succeeded(verifyLinearSourceBindings(chain)) && findLinearSite(chain,chain.matvecs[1].resultID)==1,"positional binding");
  chain.inspection["source_sha256"]="forged";check(mlir::failed(verifyLinearSourceBindings(chain)),"forged inspection");
  auto bad=bias;bad[0]=1;check(rejected(fixture(Form::Rectangle,in,out,m,bad)),"inactive outs accepted");
  auto alias=in;alias[1]=alias[0];check(rejected(fixture(Form::Rectangle,alias,out,m,bias)),"aliased layout accepted");
  zero[0]=1;check(rejected(fixture(Form::Matvec,id,id,signedRows,zero)),"unsupported named matvec nonzero outs accepted");
}
} // namespace

namespace {
NativeArithmeticProgram arithmetic(const std::string &src) {
  NativeArithmeticProgram p; ArithmeticOptions options; options.domain={7,32};
  std::string why; llvm::raw_string_ostream os(why);
  if (mlir::failed(deriveNativeArithmetic(src,"generated.mlir",spec,options,p,os))) throw std::runtime_error("arithmetic: "+why);
  return p;
}
void graphContracts() {
  using O=snabf::pass3::Op;
  V id(8),z(8);std::iota(id.begin(),id.end(),0);M rows(8,V(8));
  for (unsigned i=0;i<8;++i) {rows[i][i]=2; rows[i][(i+1)%8]=-2; rows[i][(i+4)%8]=1;}
  snabf::pass3::Options scalar,co;co.coSlotMagnitude=true;
  const auto dense=arithmetic(fixture(Form::Matvec,id,id,rows,z));
  const auto rect=arithmetic(fixture(Form::Rectangle,id,id,rows,z));
  auto vd=linearPass3NoiseView(dense,co),vr=linearPass3NoiseView(rect,co),vs=linearPass3NoiseView(dense,scalar);
  check(mlir::succeeded(vd) && mlir::succeeded(vr) && mlir::succeeded(vs),"graph view refused");
  snabf::pass3::validate(*vd,co);snabf::pass3::validate(*vs,scalar);
  check(vd->edges.size()==vr->edges.size() && vd->edges.size()==vs->edges.size(),"graph sizes");
  int tagged=0;
  for (size_t i=0;i<vd->edges.size();++i) {
    const auto &a=vd->edges[i],&b=vr->edges[i],&s=vs->edges[i];
    check(a.op==b.op && a.linearEntry==b.linearEntry && a.entryGain==b.entryGain && a.magnitude==b.magnitude,"source-dependent graph gains");
    check(a.op==s.op && a.level==s.level && a.inputs==s.inputs && a.gains==s.gains && a.magnitude==s.magnitude && a.shift==s.shift && a.maskLevel==s.maskLevel && a.routeSite==s.routeSite,"scalar view changed a transfer");
    if (a.linearEntry>=0) { ++tagged;check(s.linearEntry<0 && s.entryGain==0 && dense.graph.edges[i].linearEntry==a.linearEntry,"view mutated source"); }
  }
  check(tagged>0 && vd->edges[vd->sink].entryGain==5,"signed coefficients cancelled without proof");
  for (const auto &opts : {scalar,co}) {
    auto solution=searchNativeParameters(dense,opts);
    check(!solution.bits.empty() && !solution.errors.empty(),"optimizer did not consume verified view");
    snabf::pass3::Solution verified;
    (void)lowerNativePhysical(dense,solution,opts,snabf::ExactRational(1)/(mpz_class(1)<<40),nullptr,&verified);
    check(solution.q==verified.q && solution.p==verified.p && solution.errors==verified.errors,"consumer replay differs from solver");
  }
  // A previously projected scalar view is not a substitute for source evidence.
  auto stripped=dense;stripped.graph=*vs;
  bool rejected=false;
  try { (void)searchNativeParameters(stripped,scalar); }
  catch (const std::invalid_argument &e) {rejected=std::string(e.what())=="invalid source-derived linear route evidence";}
  check(rejected,"stripped route evidence was accepted");
  V in{11,2,8,0,13},out{7,14,3},bias(16);bias[7]=3;bias[14]=-4;bias[3]=1;
  M m{{2,-1,0,3,1},{-1,0,2,-3,0},{0,1,-1,0,2}};
  auto p=arithmetic(fixture(Form::Rectangle,in,out,m,bias));
  check(mlir::succeeded(linearPass3NoiseView(p,co)),"asymmetric graph view");
  auto &output=p.graph.edges.at(p.graph.sink);check(output.op==O::AddPlain,"nonzero outs not executed");
  check(p.publicOperands.at(p.graph.sink)[7]==3 && p.publicOperands.at(p.graph.sink)[14]==-4,"wrong AddPlain payload");
  auto both=[&] {return mlir::failed(linearPass3NoiseView(p,co)) && mlir::failed(linearPass3NoiseView(p,scalar));};
  p.publicOperands.at(p.graph.sink)[7]+=1;check(both(),"forged graph outs accepted");p.publicOperands.at(p.graph.sink)[7]-=1;
  int root=output.inputs.front();auto &gain=p.graph.edges[root].entryGain;const double saved=gain;
  gain=0;check(both(),"forged graph gain accepted");gain=saved;
  auto &scalarGain=p.graph.edges[root].gains.at(0);const auto oldScalarGain=scalarGain;
  scalarGain=0;check(both(),"scalar input gain weakened");scalarGain=oldScalarGain;
  for (size_t i=0;i<p.graph.edges.size();++i) if (p.graph.edges[i].op==O::Mask) {
    auto &v=p.publicOperands.at(int(i));auto it=std::find_if(v.begin(),v.end(),[](double x){return x!=0;});
    if (it!=v.end()) {*it=-*it;check(both(),"forged mask sign accepted");*it=-*it;break;}
  }
  auto chain=arithmetic(fixture(Form::Rectangle,id,id,rows,z,true));
  check(mlir::succeeded(linearPass3NoiseView(chain,co)),"two-site graph view");
  auto forkSource=fixture(Form::Rectangle,id,id,rows,z,true);
  const auto operand=forkSource.find("(%y, %b)");check(operand!=std::string::npos,"fork fixture");forkSource[operand+2]='x';
  forkSource.replace(forkSource.find("return %z"),9,"%sum = arith.addf %y, %z : tensor<8xf64>\nreturn %sum");
  auto fork=arithmetic(forkSource);
  check(fork.source.matvecs[0].inputID==fork.source.matvecs[1].inputID && mlir::succeeded(linearPass3NoiseView(fork,co)),"shared-entry sites conflated");
  auto second=std::find_if(fork.graph.edges.begin(),fork.graph.edges.end(),[](const auto &e){return e.routeSite==1;});
  check(second!=fork.graph.edges.end(),"missing second route");second->routeSite=0;
  check(mlir::failed(linearPass3NoiseView(fork,co)),"rotation rebound to sibling site");
  auto zero=arithmetic(fixture(Form::Rectangle,in,out,M(3,V(5)),bias));
  check(mlir::succeeded(linearPass3NoiseView(zero,co)),"zero map graph view");
}
void foldingAndFresh() {
  namespace fs=std::filesystem;
  const auto dir=fs::path(__FILE__).parent_path()/"spatial";
  auto read=[&](const char *name) {std::ifstream in(dir/name);check(bool(in),"missing spatial fixture");return std::string(std::istreambuf_iterator<char>(in),{});};
  auto source=read("conv_pool.mlir"),ports=read("ports.json");NativeArithmeticProgram p;
  ArithmeticOptions o;o.domain={15,8192};std::string why;llvm::raw_string_ostream os(why);
  if (mlir::failed(deriveNativeArithmetic(source,"conv_pool.mlir",ports,o,p,os))) throw std::runtime_error("folding: "+why);
  snabf::pass3::Options flags;flags.coSlotMagnitude=true;
  check(mlir::succeeded(linearPass3NoiseView(p,flags)),"folded spatial graph replay");
  check(p.source.matvecs.size()==2 && p.source.matvecs[1].weightRoundingL1>0,"average rounding lost");
  const auto &bias=p.source.matvecs[0].initialAccumulator;
  check(std::any_of(bias.begin(),bias.end(),[](double b){return b!=0;}),"folded spatial accumulator lost");
  p.source.matvecs[1].weightRoundingL1=0;
  check(mlir::failed(linearPass3NoiseView(p,flags)),"forged average rounding accepted");
  entry::Split original; original.lanes={1,2}; original.fresh=3;
  auto switched=entry::rotate(original,1,5);check(switched.fresh>=8,"switch fresh noise lost");
  auto down=entry::rescale(switched,1,7);check(down.fresh>=15,"rounding fresh noise lost");
  auto mask=entry::mask(down,{1,-1},1,1,2);check(mask.fresh>=down.fresh,"mask erased fresh noise");
  auto joined=entry::join(mask,mask,1,1,2);check(joined.fresh>=2*mask.fresh+2,"join cancelled fresh noise");
}
}

int main() {
  try { contracts(); graphContracts(); foldingAndFresh(); std::cout << "PASS native linear operator contracts and Pass 3 graph views\n"; return 0; }
  catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
