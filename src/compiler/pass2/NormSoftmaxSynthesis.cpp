#include "NormSoftmaxSynthesis.h"

namespace snabf::pass2::normalization {
namespace J=relu_jacobian;
namespace B=relu_bernstein;
namespace {
Q mag(const Q &q){return q<0?-q:q;}
struct Builder {
  J::Circuit &c; Q rho; unsigned serial=0;
  J::Id constant(const Q &v){return c.literal(v);}
  J::Id inject(J::Id v){
    auto n=c.literal(0,rho,"arith."+std::to_string(serial++));return c.add(v,n);
  }
  J::Id add(J::Id a,J::Id b){return inject(c.add(a,b));}
  J::Id mul(J::Id a,J::Id b){return inject(c.mul(a,b));}
  J::Id horner(J::Id x,const B::Row &coeff){
    auto y=constant(coeff.back());
    for(size_t k=coeff.size()-1;k>0;--k)y=add(mul(y,x),constant(coeff[k-1]));
    return y;
  }
};
} // namespace
Proof synthesize(Kernel kind,const Q &lo,const Q &hi,const Q &entrance,const Q &local,unsigned steps,unsigned cells,const Q &budget){
  if(lo>hi || entrance<0 || local<0 || budget<=0 || budget>=1 || !cells || cells>256)
    throw std::invalid_argument("[SNABF_NORM_DOMAIN] invalid interval, radii, budget or partition");
  bool exp=kind==Kernel::ShiftedExp, inv=kind==Kernel::InvSqrt;
  if((!inv && !exp && kind!=Kernel::Reciprocal) || (exp ? (lo<Q(-1,4)||hi>0||steps!=0) :
       (lo<Q(3,4)||hi>Q(5,4)||lo<=entrance||steps<1||steps>2)))
    throw std::invalid_argument("[SNABF_NORM_DOMAIN] kernel guard, pole clearance or iteration count");
  Proof p; Builder b{p.circuit,local}; auto x=p.circuit.input(entrance,"shared.input");
  B::Row coef;
  if(exp){
    // Actual binary64 coefficients, with their exact difference to Taylor.
    int fac=1; Q power=1,coeffError=0,span=mag(lo);
    for(int k=0;k<=6;++k){if(k)fac*=k;coef.emplace_back(1./fac);coeffError+=mag(coef.back()-Q(1,fac))*power;power*=span;}
    p.approximation=coeffError+power/5040;
    b.horner(x,coef);
    B::Row deriv;for(size_t k=1;k<coef.size();++k)deriv.push_back(coef[k]*int(k));
    auto d=B::stage(deriv,{lo,hi}); auto y=B::stage(coef,{lo,hi});
    if(d.lo<=0 || y.lo<=0 || y.hi>1)throw std::invalid_argument("[SNABF_NORM_EXP_RANGE] no positive bounded exponent");
    p.lowerValue=J::enclose(y.lo,y.lo).lo;p.upperValue=J::enclose(y.hi,y.hi).hi;
  }else{
    auto t=b.add(x,b.constant(-1));
    coef=inv?B::Row{1,Q(-1,2),Q(3,8)}:B::Row{1,-1,1};
    auto y=b.horner(t,coef);
    // Residual of the seed in t=x-1: e=1-(1+t)*seed^(1 or 2).
    B::Row base=coef;
    if(inv){base.assign(5,0);for(size_t j=0;j<3;++j)for(size_t k=0;k<3;++k)base[j+k]+=coef[j]*coef[k];}
    B::Row residual(base.size()+1,0);residual[0]=1;
    for(size_t j=0;j<base.size();++j){residual[j]-=base[j];residual[j+1]-=base[j];}
    auto rr=B::stage(residual,{lo-1,hi-1});Q e=std::max(mag(rr.lo),mag(rr.hi));
    if(e>=1 || B::stage(coef,{lo-1,hi-1}).lo<=0)throw std::invalid_argument("[SNABF_NORM_SEED] no positive contraction");
    for(unsigned i=0;i<steps;++i){
      if(i) y=p.circuit.anchor(y); // Same shared input and noise IDs across the iteration boundary.
      auto z=inv?b.mul(x,b.mul(y,y)):b.mul(x,y);
      auto factor=b.add(b.constant(inv?Q(3,2):Q(2)),b.mul(b.constant(inv?Q(-1,2):Q(-1)),z));
      y=b.mul(y,factor);
      if(inv) e=e*e*(3+e)/4; else e=e*e;
    }
    // For invsqrt, |y-1/sqrt(x)|=|1-x*y*y|/(sqrt(x)*(1+sqrt(x)*y)).
    // min(1,lo) is a rational lower bound on sqrt(lo) throughout this guard.
    p.approximation=e/(inv?std::min(Q(1),lo):lo);
    auto v=J::enclose(lo,hi);J::MP a(v),u; if(inv)mpfi_sqrt(a.x,a.x);mpfi_inv(u.x,a.x);
    auto box=u.get();p.lowerValue=J::enclose(Q(box.lo)-p.approximation,Q(box.lo)-p.approximation).lo;
    p.upperValue=J::enclose(Q(box.hi)+p.approximation,Q(box.hi)+p.approximation).hi;
  }
  for(unsigned i=0;i<cells;++i){
    Q a=lo+(hi-lo)*i/cells,z=lo+(hi-lo)*(i+1)/cells;
    auto path=J::cell(p.circuit,J::enclose(a,z));
    p.jointPerturbation=std::max(p.jointPerturbation,path.back().value.r);++p.cells;
  }
  for(auto &node:p.circuit.nodes) p.errorCoordinates+=node.radius!=0;
  if(p.approximation+Q(p.jointPerturbation)>=budget || Q(p.lowerValue)<=Q(p.jointPerturbation))
    throw std::invalid_argument("[SNABF_NORM_BUDGET] positive range or strict joint error budget exhausted");
  return p;
}
} // namespace snabf::pass2::normalization
