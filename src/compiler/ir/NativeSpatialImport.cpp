#include "NativeSpatialImport.h"
#include "NativeLinalgImportInternal.h"
#include "NativeLinearRoute.h"
#include "NativeArithmetic.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/SHA256.h"
#include <gmpxx.h>
#include <mpfr.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <stdexcept>

using namespace mlir;
namespace snabf::native {
namespace {
// Private source context only. Unknown operations are never executable: Graph
// dispatches by an exhaustive name list, and inspectSpatial checks the schema.
class SpatialDialect final : public Dialect {
public:
  explicit SpatialDialect(MLIRContext *ctx) : Dialect(getDialectNamespace(), ctx, TypeID::get<SpatialDialect>()) {
    allowUnknownOperations();
  }
  static StringRef getDialectNamespace() { return "snabf"; }
};
using Q = mpq_class;
using Indices = std::vector<int>;
struct Range { Q lo, hi; };
void require(bool ok, const char *why) { if (!ok) throw std::invalid_argument(why); }
template<class T> json::Array numbers(const T &xs) {
  json::Array a; for (auto x : xs) a.push_back(x); return a;
}
Indices list(Operation *op, StringRef key, int limit, bool allowZero, int size = -1) {
  auto attr = op->getAttrOfType<DenseI64ArrayAttr>(key);
  require(attr && !attr.empty() && attr.size() <= 1024 && (size < 0 || attr.size() == size), "missing or malformed shape/layout");
  Indices v;
  for (int64_t i : attr.asArrayRef()) {
    require(i >= (allowZero ? 0 : 1) && i <= limit, "coordinate out of range"); v.push_back(i);
  }
  return v;
}
Indices layout(Operation *op, StringRef key, int w, int size) {
  auto a = list(op,key,w-1,true,size);
  require(std::set<int>(a.begin(),a.end()).size()==a.size(), "slot layout is not injective");
  return a;
}
int volume(const Indices &dims, int limit) {
  int n=1; for (int d : dims) { require(d>=1 && n<=limit/d,"shape exceeds packed period"); n*=d; } return n;
}
std::vector<Q> payload(DenseFPElementsAttr a, Type element, ArrayRef<int64_t> shape) {
  require(a && a.getElementType()==element && a.getType().getShape()==shape,"wrong public tensor type or shape");
  std::vector<Q> v;
  for (auto f : a.getValues<llvm::APFloat>()) {
    require(f.isFinite(),"nonfinite public literal"); v.emplace_back(f.convertToDouble());
  }
  return v;
}
Q absolute(const Q &q) { return q < 0 ? -q : q; }
double nearest(const Q &q) {
  // GMP truncates toward zero. Select the nearest binary64 using an exact
  // rational midpoint comparison, including ties-to-even and subnormals.
  double a=q.get_d(); require(std::isfinite(a),"folded coefficient overflows f64");
  if (Q(a)==q) return a;
  double b=std::nextafter(a,q<0 ? -INFINITY : INFINITY);
  require(std::isfinite(b),"folded coefficient exceeds finite f64 range");
  Q da=absolute(q-Q(a)), db=absolute(q-Q(b));
  return da<db || (da==db && !(std::bit_cast<uint64_t>(a)&1)) ? a : b;
}
double upper(const Q &q) {
  require(q>=0,"negative error radius"); double x=q.get_d();
  require(std::isfinite(x),"error radius overflows f64");
  return Q(x)<q ? std::nextafter(x,INFINITY) : x;
}
Range times(Range a, const Q &v) { Q x=a.lo*v, y=a.hi*v; return {std::min(x,y),std::max(x,y)}; }
std::pair<double,Q> rounded(Range a) {
  double v=nearest(a.lo); require(nearest(a.hi)==v,"BN interval does not identify a unique binary64 payload");
  return {v,std::max(absolute(Q(v)-a.lo),absolute(Q(v)-a.hi))};
}
Range inverseRoot(const Q &v) {
  require(v>0,"nonpositive BN variance + epsilon");
  mpfr_t l,h; mpfr_inits2(192,l,h,(mpfr_ptr)nullptr);
  mpfr_set_q(l,v.get_mpq_t(),MPFR_RNDD); mpfr_set_q(h,v.get_mpq_t(),MPFR_RNDU);
  mpfr_sqrt(l,l,MPFR_RNDD); mpfr_sqrt(h,h,MPFR_RNDU);
  mpfr_ui_div(l,1,l,MPFR_RNDU); mpfr_ui_div(h,1,h,MPFR_RNDD);
  Range r; mpfr_get_q(r.lo.get_mpq_t(),h); mpfr_get_q(r.hi.get_mpq_t(),l);
  mpfr_clears(h,l,(mpfr_ptr)nullptr); return r;
}
struct Channel { Range gain{1,1}; Q mean=0, beta=0; };
std::vector<Channel> folding(Operation *op, int nc, Type elt, json::Object &audit) {
  std::vector<Channel> result(nc);
  if (!op->hasAttr("bn")) return result;
  auto d=op->getAttrOfType<DictionaryAttr>("bn"); require(d && d.size()==5,"expected inference BN dictionary");
  auto channel=[&](StringRef k){return payload(d.getAs<DenseFPElementsAttr>(k),elt,{nc});};
  auto mean=channel("mean"), beta=channel("beta"), gamma=channel("gamma"), var=channel("variance");
  auto e=d.getAs<FloatAttr>("epsilon"); require(e && e.getType()==elt && e.getValue().isFinite(),"invalid BN epsilon");
  Q eps(e.getValueAsDouble()); require(eps>0,"BN epsilon must be positive");
  json::Array channels;
  for(int c=0;c<nc;++c) {
    require(var[c]>=0,"negative BN variance"); Range g=times(inverseRoot(var[c]+eps),gamma[c]);
    result[c]={g,mean[c],beta[c]};
    channels.push_back(json::Object{{"mean",mean[c].get_str()},{"beta",beta[c].get_str()},
      {"gamma",gamma[c].get_str()},{"variance",var[c].get_str()},
      {"gain_interval",json::Array{g.lo.get_str(),g.hi.get_str()}}});
  }
  audit["bn"]=json::Object{{"epsilon",eps.get_str()},{"sqrt_precision",192},{"channels",std::move(channels)}};
  return result;
}
struct Map {
  int period; NativeMatvec &m; json::Object &audit;
  std::map<int,Indices> mask; json::Array rows, divisors;
  Q maxW=0,maxB=0;
  void row(int dst, const std::vector<std::pair<int,Q>> &reads, const Q &bias, const Channel &ch, int divisor) {
    Indices sources; Q werr=0;
    for (const auto &[src,w] : reads) {
      sources.push_back(src); int r=(src+period-dst)%period; int d=2*r>=period?r-period:r;
      mask[d].push_back(dst);
      auto [val,err]=rounded(times(ch.gain,w)); werr+=err;
      if (!val) continue;
      auto [it,fresh]=m.diagonals.try_emplace(r,NativeDiagonal{d,{}});
      if(fresh) it->second.rowBits.resize(period);
      it->second.rowBits[dst]=std::bit_cast<uint64_t>(val);
    }
    auto b=times(ch.gain,bias-ch.mean); b.lo+=ch.beta; b.hi+=ch.beta;
    auto [value,err]=rounded(b); m.spatialBias[dst]=value;
    maxW=std::max(maxW,werr); maxB=std::max(maxB,err);
    rows.push_back(numbers(sources)); divisors.push_back(divisor);
  }
  void finish() {
    json::Array masks; for (const auto &[d,ds]:mask)
      masks.push_back(json::Object{{"offset",d},{"destinations",numbers(ds)}});
    audit["valid_read_rows"]=std::move(rows); audit["row_masks"]=std::move(masks);
    audit["divisors"]=std::move(divisors); audit["weight_rounding_l1"]=maxW.get_str(); audit["bias_rounding"]=maxB.get_str();
    m.weightRoundingL1=upper(maxW); m.biasRounding=upper(maxB);
  }
};
} // namespace

void registerSpatialSource(DialectRegistry &r) { r.insert<SpatialDialect>(); }
bool isSpatialSource(Operation *op) {
  auto k=op->getName().getStringRef();
  return k=="snabf.conv2d" || k=="snabf.avg_pool2d" || k=="snabf.reduce_sum" || k=="snabf.rect_matvec";
}
double publicMagnitude(const std::vector<double> &v) {
  double a=0; for(double x:v) a=std::max(a,std::abs(x)); return a;
}

LogicalResult inspectSpatial(const Source &s,Operation *op,unsigned period,StringRef input,StringRef outs,
                             StringRef site,json::Object &node,CheckedSpatial visit) {
  try {
    require(op->getNumRegions()==0 && op->getNumSuccessors()==0 && !op->getPropertiesAsAttribute(),"unexpected regions/successors/properties");
    const int w=period;
    auto elt=cast<RankedTensorType>(op->getResult(0).getType()).getElementType();
    auto init=op->getOperand(1).getDefiningOp<arith::ConstantOp>(); require(bool(init),"expected dense public outs SSA");
    auto bias=payload(dyn_cast<DenseFPElementsAttr>(init.getValue()),elt,{w});
    auto kind=op->getName().getStringRef(); bool rect=kind=="snabf.rect_matvec", conv=kind=="snabf.conv2d", avg=kind=="snabf.avg_pool2d";
    SmallVector<StringRef> allowed={"in_slots","out_slots"};
    if(rect) allowed.push_back("weights");
    else {
      allowed.append({"shape","stride","padding"});
      if(conv) allowed.append({"kernel","groups","bn"}); else allowed.push_back("window");
    }
    if(failed(s.attrs(op,allowed))) return failure();
    NativeMatvec m; m.resultID=site.str(); m.inputID=input.str(); m.outsID=outs.str(); m.outsKind="public-dense";
    m.weightID=m.resultID+".source-map"; m.elementBits=64; m.spatialBias.resize(w);
    json::Object audit{{"op",kind.str()},{"site",site.str()},{"data",input.str()},{"outs",outs.str()},{"period",w}};
    Map map{w,m,audit}; Indices src,dst;
    if(rect) {
      auto a=op->getAttrOfType<DenseFPElementsAttr>("weights"); require(a && a.getType().getRank()==2,"expected rectangular dense weights");
      auto dims=a.getType().getShape(); require(dims[0]>0 && dims[0]<=w && dims[1]>0 && dims[1]<=w,"rectangle exceeds packed period");
      src=layout(op,"in_slots",w,dims[1]); dst=layout(op,"out_slots",w,dims[0]);
      auto weights=payload(a,elt,dims);
      for(size_t r=0;r<dst.size();++r) {
        std::vector<std::pair<int,Q>> reads;
        for(size_t c=0;c<src.size();++c) reads.emplace_back(src[c],weights[r*src.size()+c]);
        map.row(dst[r],reads,bias[dst[r]],{},1);
      }
    } else {
      auto dims=list(op,"shape",w,false,3), stride=list(op,"stride",w,false,2), pad=list(op,"padding",w,true,4);
      int ic=dims[0], h=dims[1], cols=dims[2], oc=ic, groups=ic, kh,kw;
      src=layout(op,"in_slots",w,volume(dims,w));
      std::vector<Q> kernel;
      if(conv) {
        auto a=op->getAttrOfType<DenseFPElementsAttr>("kernel"); auto g=op->getAttrOfType<IntegerAttr>("groups");
        require(a && a.getType().getRank()==4 && g && g.getType().isSignlessInteger(64) && g.getInt()>0 && g.getInt()<=ic,"invalid grouped convolution");
        auto k=a.getType().getShape(); for(auto d:k) require(d>=1 && d<=w,"invalid kernel dimension");
        oc=k[0]; groups=g.getInt(); kh=k[2]; kw=k[3];
        require(ic%groups==0 && oc%groups==0 && k[1]==ic/groups && a.getNumElements() <= (1<<21),"kernel channels/groups mismatch or too large");
        kernel=payload(a,elt,k);
      } else { auto window=list(op,"window",w,false,2); kh=window[0]; kw=window[1]; }
      int nh=h+pad[0]+pad[2]-kh, nw=cols+pad[1]+pad[3]-kw; require(nh>=0 && nw>=0,"kernel does not fit padded input");
      int oh=nh/stride[0]+1, ow=nw/stride[1]+1;
      dst=layout(op,"out_slots",w,volume({oc,oh,ow},w));
      require(int64_t(dst.size())*(ic/groups)*kh*kw <= (1<<21),"spatial stencil exceeds supported size");
      audit["input_shape"]=numbers(dims); audit["output_shape"]=numbers(Indices{oc,oh,ow});
      audit["stride"]=numbers(stride); audit["padding"]=numbers(pad); audit["window"]=numbers(Indices{kh,kw}); audit["groups"]=groups;
      auto fold=folding(op,oc,elt,audit);
      for(int c=0;c<oc;++c) for(int i=0;i<oh;++i) for(int j=0;j<ow;++j) {
        int r=dst[(c*oh+i)*ow+j], block=ic/groups;
        std::vector<std::pair<int,Q>> reads;
        for(int z=0;z<block;++z) for(int u=0;u<kh;++u) for(int v=0;v<kw;++v) {
          int y=i*stride[0]+u-pad[0], x=j*stride[1]+v-pad[1];
          if(y<0 || y>=h || x<0 || x>=cols) continue;
          int channel=c/(oc/groups)*block+z;
          reads.emplace_back(src[(channel*h+y)*cols+x],conv?kernel[((c*block+z)*kh+u)*kw+v]:Q(1));
        }
        require(!avg || !reads.empty(),"average has no valid divisor");
        int divisor=avg?int(reads.size()):1; if(avg) for(auto &p:reads) p.second/=divisor;
        map.row(r,reads,bias[r],fold[c],divisor);
      }
    }
    std::set<int> valid(dst.begin(),dst.end());
    for(int i=0;i<w;++i) require(valid.count(i) || bias[i]==0,"nonzero outs in inactive physical slot");
    map.finish(); audit["in_slots"]=numbers(src); audit["out_slots"]=numbers(dst);
    llvm::SHA256 hash;
    auto put=[&](uint64_t u){
      uint8_t bytes[8]; for(int k=0;k<8;++k) bytes[7-k]=uint8_t(u>>(8*k));
      hash.update(ArrayRef<uint8_t>(bytes));
    };
    for(const auto &[r,d]:m.diagonals) { put(r); for(auto v:d.rowBits) put(v); }
    audit["linear_payload_sha256"]=llvm::toHex(hash.final(),true);
    // These are the actual values after folding; AddPlain's separate receipt
    // records the concrete level, scale, complete encoded words and digest.
    audit["folded_outs"]=numbers(m.spatialBias);
    std::string canonical=llvm::formatv("{0}",json::Value(json::Object(audit))).str();
    m.weightSHA256=llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(canonical)),true);
    node["spatial"]=std::move(audit);
    return visit ? visit(std::move(m)) : success();
  } catch(const std::exception &e) { return s.reject(op,llvm::Twine("[SNABF_SPATIAL_SOURCE] ")+e.what()); }
}

LogicalResult routeSpatial(NativeLinearProgram &p,NativeMatvec &&m) {
  unsigned w=m.spatialBias.size(), group=1u<<(p.domain.logN-1);
  if(!w || p.domain.encodedSlots%w || (p.width && p.width!=w)) return failure();
  p.width=w; std::map<unsigned,NativeDiagonal> physical; std::vector<int64_t> offsets;
  for(auto &[_,diag]:m.diagonals) {
    auto d=diag.signedOffset; offsets.push_back(d);
    physical.emplace((d+group)%group,std::move(diag));
  }
  m.diagonals=std::move(physical); m.candidates=executableRoutes(p.domain.logN,offsets);
  p.matvecs.push_back(std::move(m)); return success();
}
// Inspect the re-imported source, never a seal's optional fields or an optimizer flag.
bool hasSpatialSource(const NativeLinearProgram &p) {
  const auto *nodes=p.inspection.getArray("nodes");
  if(!nodes) throw std::invalid_argument("source graph has no inspected nodes");
  bool found=false;
  for(const auto &item:*nodes) {
    const auto *node=item.getAsObject();
    if(!node) throw std::invalid_argument("invalid inspected source node");
    const bool spatial=node->getString("kind")=="spatial_linear";
    if(spatial!=(node->getObject("spatial")!=nullptr))
      throw std::invalid_argument("spatial source kind and witness disagree");
    found|=spatial;
  }
  return found;
}
void bindSpatialWitness(const NativeLinearProgram &p,json::Object &plan) {
  json::Array sites; for(const auto &j:*p.inspection.getArray("nodes"))
    if(auto *s=j.getAsObject()->getObject("spatial")) sites.push_back(json::Object(*s));
  if(!sites.empty()) plan["spatial"]=json::Object{{"schema","snabf.spatial-map.v1"},{"sites",std::move(sites)}};
}
// Propagate the infinity-norm contribution from ONE shared entrance through
// the actual chosen inverse-giant-adjusted masks. Only this inherited term
// uses a row sum; fresh switching/rounding errors retain their separate gains.
void annotateSpatialGains(NativeArithmeticProgram &p,int entrance,size_t first,int last) {
  using O=pass3::Op;
  const auto w=p.source.width;
  std::map<int,std::vector<Q>> rows;
  rows[entrance].assign(w,1);
  for(int i=int(first);i<=last;++i) {
    auto &e=p.graph.edges.at(i);
    auto &v=rows[i]; v.resize(w);
    for(size_t j=0;j<w;++j) {
      const auto &a=rows.at(e.inputs.at(0));
      switch(e.op) {
      case O::Baby: case O::Giant: v[j]=a[(j+e.shift)%w]; break;
      case O::Mask: v[j]=absolute(Q(p.publicOperands.at(i).at(j)))*a[j]; break;
      case O::Add: for(auto k:e.inputs) v[j]+=rows.at(k)[j]; break;
      case O::Rescale: v[j]=a[j]; break;
      default: throw std::logic_error("foreign operation in spatial route");
      }
    }
    e.linearEntry=entrance; e.entryGain=upper(*std::max_element(v.begin(),v.end()));
  }
}
pass3::Options spatialOptions(const NativeArithmeticProgram &p,pass3::Options options) {
  if(hasSpatialSource(p.source))
    options.coSlotMagnitude=true;
  return options;
}
} // namespace snabf::native
