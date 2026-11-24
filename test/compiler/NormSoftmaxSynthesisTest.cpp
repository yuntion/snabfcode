#include "pass2/NormSoftmaxSynthesis.h"
#include <cmath>
#include <iomanip>
#include <iostream>

using namespace snabf::pass2::normalization;
namespace J=snabf::pass2::relu_jacobian;
int main(){
  Q rho(mpz_class(1),mpz_class(1)<<40),budget(1,4096);
  for(auto k:{Kernel::InvSqrt,Kernel::Reciprocal,Kernel::ShiftedExp}){
    bool exp=k==Kernel::ShiftedExp;Q a=exp?Q(-1,4):Q(3,4),z=exp?Q(0):Q(5,4);
    auto p=synthesize(k,a,z,16*rho,rho,exp?0:2,8,budget);
    if(!p.errorCoordinates || !p.jointPerturbation || p.cells!=8 || p.approximation<=0) return 1;
    for(int i=0;i<=256;++i){
      Q t=a+(z-a)*i/256;long double x=t.get_d();std::vector<long double> v;
      for(auto &n:p.circuit.nodes){
        if(n.op==J::Op::Input)v.push_back(x);else if(n.op==J::Op::Literal)v.push_back(n.value.get_d());
        else if(n.op==J::Op::Anchor)v.push_back(v[n.a]);else v.push_back(n.op==J::Op::Mul?v[n.a]*v[n.b]:v[n.a]+v[n.b]);
      }
      long double ideal=exp?std::exp(x):k==Kernel::InvSqrt?1/std::sqrt(x):1/x;
      if(std::abs(v.back()-ideal)>p.approximation.get_d()+1e-17L || v.back()<p.lowerValue || v.back()>p.upperValue) return 2;
      if(!(i%64))for(int sign:{-1,1}){
        auto w=J::pointWitness(p.circuit,t,sign);
        if(std::max(std::abs(w.diff.lo),std::abs(w.diff.hi))>p.jointPerturbation)return 3;
      }
    }
    std::cout<<std::setprecision(17)<<"kernel="<<int(k)<<" approx="<<p.approximation.get_d()<<" joint="<<p.jointPerturbation
             <<" range=["<<p.lowerValue<<","<<p.upperValue<<"] cells="<<p.cells<<" coordinates="<<p.errorCoordinates<<"\n";
  }
  for(int fault=0;fault<3;++fault){try{
    synthesize(Kernel::Reciprocal,fault==0?Q(0):Q(3,4),Q(5,4),rho,fault==1?Q(1,8):rho,2,8,fault==2?rho:budget);
    return 4;
  }catch(const std::invalid_argument &){}}
}
