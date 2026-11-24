#include "NativePhysical.h"
#include "pass3/ParameterMILP.h"

namespace snabf::native {
// Co-slot accounting prices the route; the stronger exact-scale physical
// replay still gates issuance. Try tighter subranges of the original scale
// window, without changing the security cap, target or verifier policy.
pass3::Solution searchSpatialPhysical(const NativeArithmeticProgram &p,const pass3::Options &o) {
  std::string last;
  // An oversized (but still 128-bit screened) auxiliary prime can reduce
  // exact switching noise on long rotation chains. Try it only if the whole
  // ordinary scale window failed. The original cap and Q/P order still bind.
  for(int extra:{0,2,4}) for(int d=o.minScale;d<=o.maxScale;++d) {
    auto trial=o; trial.minScale=d;trial.auxMarginBits+=extra;
    if(trial.auxMarginBits>59) continue;
    try {
      auto s=pass3::optimize(p.graph,trial);
      lowerNativePhysical(p,s,o,ExactRational(1)/(mpz_class(1)<<40));
      return s;
    } catch(const std::exception &e) {
      last=e.what();
      if(last!="exact-physical engineering allowance exceeded at sink" && last!="physical headroom exhausted" &&
         last!="Pass 3 infeasible under requested scale, precision and QP bounds" &&
         !llvm::StringRef(last).starts_with("unreplayable candidate:")) throw;
    }
  }
  throw std::invalid_argument("[SNABF_SPATIAL_PHYSICAL] no admitted candidate: "+last);
}
} // namespace snabf::native
