#pragma once
#include "EncMatvecPlanner.h"
#include "ir/EncMatvecNoise.h"

namespace snabf::pass3::encmatvec {
struct Ports {
  std::string domain, wDomain, xDomain, wFresh, xFresh, model;
};
// All port statements are supplied by the actual source contract. The
// independent artifact checker must project from its own SSA, not call this.
encnoise::Request boundRequest(const Candidate &, const Ports &);
encnoise::Result checkBounds(const Candidate &, const Ports &);
// Product compiler entry point: never substitutes a caller-supplied verdict.
Plan selectProved(const Request &, PinnedEstimator &, const Ports &);
} // namespace snabf::pass3::encmatvec
