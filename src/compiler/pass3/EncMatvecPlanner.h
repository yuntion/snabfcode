#pragma once

#include "GadgetNoiseContract.h"
#include "ir/CryptoParameterSpace.h"
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace snabf::pass3::encmatvec {

struct Request {
  ir::CryptoParameterSpace space;
  std::uint32_t M, K;
  double absW, absX;
};
enum class Schedule { Lazy, PerTerm };
struct Candidate {
  Request request;
  std::uint32_t period;
  std::vector<std::uint32_t> diagonals;
  Schedule schedule;
  Graph graph;
  std::vector<int> degree; // indexed by the same value IDs as graph.edges
  Solution solution;
  int capBits = 0;
};

inline constexpr char estimatorPin[] = "ae45d740ceb138af87a4f92edc592a0ab0d4f43f";
struct Estimate {
  std::uint32_t n;
  std::string modulus; // exact positive decimal integer, not log2(modulus)
  std::map<std::string, double> attacks; // lower-rounded log2(rop), all rough attacks
  double minimum() const;
};
struct Security {
  std::string pin, model, secret, error, samples;
  std::vector<std::int64_t> orderedQ, orderedP;
  double targetBits;
  Estimate envelope, q, qp;
  double minimum() const;
};
class PinnedEstimator final {
public:
  explicit PinnedEstimator(const std::string &absoluteEstimatorCheckout);
  ~PinnedEstimator();
  PinnedEstimator(const PinnedEstimator &) = delete;
  PinnedEstimator &operator=(const PinnedEstimator &) = delete;
  Estimate measure(std::uint32_t n, const std::string &exactModulus);
private:
  struct State;
  std::unique_ptr<State> state;
};

enum class Verdict { Accept, Budget, Unsupported };
using BoundsCheck = std::function<Verdict(const Candidate &, std::string &diagnostic)>;
// May only remove unsupported (ring, alpha) pairs; never provides evidence.
using Supports = std::function<bool(std::uint32_t, std::uint32_t)>;
struct Plan {
  Candidate candidate;
  Security security;
  std::string fallbackReason; // nonempty only for a proved, separately re-planned per-term schedule
};
Plan select(const Request &, PinnedEstimator &, const BoundsCheck &, const Supports & = {});

// Rebuild graph/degree/shape from public data, never from a supplied ledger.
Candidate skeleton(const Request &, std::uint32_t n, Schedule);
// Independently check the concrete basis, policy cap and all three instances.
// Throws on malformed evidence, missing estimates or failure to meet target.
Security checkSecurity(const Candidate &, PinnedEstimator &);

} // namespace snabf::pass3::encmatvec
