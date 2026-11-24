#pragma once
#include "ReluJacobian.h"

namespace snabf::pass2::normalization {
using Q=mpq_class;
enum class Kernel { InvSqrt, Reciprocal, ShiftedExp };
// The input to either inverse is already positively scaled into [3/4,5/4].
// No claim about a LayerNorm variance or Softmax denominator is implicit.
struct Proof {
  relu_jacobian::Circuit circuit;
  Q approximation;
  double jointPerturbation=0, lowerValue=0, upperValue=0;
  unsigned cells=0, errorCoordinates=0;
};
Proof synthesize(Kernel,const Q &lo,const Q &hi,const Q &entranceRadius,
                 const Q &localRadius,unsigned steps,unsigned cells,const Q &budget);
} // namespace snabf::pass2::normalization
