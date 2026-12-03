#include "ir/CryptoParameterSpace.h"
#include "ir/NativePhysical.h"
#include "ir/NativeLinearRouteNoise.h"
#include "pass3/ConcreteVerifier.h"
#include "pass3/ParameterMILP.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>

using namespace snabf;
using namespace snabf::native;
namespace {
void check(bool value, const char *why) {
  if (!value) throw std::runtime_error(why);
}
std::string read(const std::filesystem::path &path) {
  std::ifstream stream(path);
  check(bool(stream), "missing fixture");
  return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}
const char *linear = R"mlir(module {
  func.func @main(%x: tensor<4xf64>) -> tensor<4xf64> {
    %w = arith.constant dense<[[0.5, 0.0, 0.0, 0.0], [0.0, -0.5, 0.0, 0.0],
                              [0.0, 0.0, 0.25, 0.0], [0.0, 0.0, 0.0, 1.0]]> : tensor<4x4xf64>
    %z = arith.constant 0.0 : f64
    %t = tensor.empty() : tensor<4xf64>
    %b = linalg.fill ins(%z : f64) outs(%t : tensor<4xf64>) -> tensor<4xf64>
    %y = linalg.matvec ins(%w, %x : tensor<4x4xf64>, tensor<4xf64>) outs(%b : tensor<4xf64>) -> tensor<4xf64>
    return %y : tensor<4xf64>
  }
})mlir";
struct Run {
  NativeArithmeticProgram program;
  pass3::Solution solution;
};
Run solve(const std::string &text, const char *label, const std::string &spec,
          const ArithmeticOptions &a, const pass3::Options &o) {
  Run r;
  std::string diag;
  llvm::raw_string_ostream log(diag);
  size_t attempts = 0;
  if (mlir::failed(specializeNativeArithmetic(text, label, spec, a, o, 1,
                  r.program, r.solution, attempts, log))) throw std::runtime_error(diag);
  check(attempts == 1, "unexpected schedule count");
  return r;
}
bool same(const pass3::Solution &a, const pass3::Solution &b) {
  return a.scale == b.scale && a.q == b.q && a.p == b.p && a.k == b.k &&
         a.physical == b.physical && a.errors == b.errors;
}
void checkMaterializedOrder(const pass3::Graph &g, pass3::Options automatic) {
  auto space = std::make_shared<ir::CryptoParameterSpace>();
  space->candidate_rings = {static_cast<uint32_t>(g.n)};
  space->alpha_min = 2;
  space->alpha_max = std::numeric_limits<uint32_t>::max();
  automatic.parameterSpace = space;
  automatic.minScale = 41; automatic.maxScale = 43;
  auto pinned = automatic; pinned.alpha = 2;
  const auto incumbent = pass3::optimize(g, pinned);
  unsigned visits = 0;
  check(pass3::admitMaterialized(g, automatic, [&](const pass3::Solution &s) {
    ++visits;
    return s.p.size() == 2 && same(s, incumbent);
  }) && visits == 1, "auto with a 2P lower bound did not replay the scalar incumbent first");

  std::vector<pass3::Solution> others;
  pass3::firstAdmitted(g, pinned, [&](const pass3::Solution &s) {
    if (!same(s, incumbent)) others.push_back(s);
    return false;
  });
  check(!others.empty(), "fixture did not exercise alternate scalar candidates");
  visits = 0;
  check(pass3::admitMaterialized(g, automatic, [&](const pass3::Solution &s) {
    check(s.p.size() == 2, "out-of-domain alpha reached materialized admission");
    const unsigned index = visits++;
    if (index > others.size()) return true; // first fallback after all scalar refusals
    check(same(s, index == 0 ? incumbent : others[index-1]), "scalar replay order changed");
    return false;
  }) && visits == others.size() + 2, "did not reach the first fallback");

  for (int excluded : {1, 3}) { // respectively outside the request and outside native capability
    auto disjoint = automatic; disjoint.alpha = excluded;
    visits = 0;
    check(!pass3::admitMaterialized(g, disjoint, [&](const pass3::Solution &) {
      ++visits; return true;
    }) && visits == 0, "empty alpha intersection reached admission");
  }
}
const ExactRational budget = ExactRational(1) / (mpz_class(1) << 40);
}

int main(int argc, char **argv) try {
  check(argc == 2, "expected fixture directory");
  const auto root = std::filesystem::path(argv[1]);
  auto ports = llvm::json::parse(read(root / "native_import/c1.inputs.json"));
  check(bool(ports), "invalid input fixture");
  (*ports->getAsObject()->getArray("inputs")->front().getAsObject())["func_symbol"] = "main";
  const auto spec = llvm::formatv("{0}", *ports).str();
  ArithmeticOptions a;
  a.domain.logN = 14; a.domain.encodedSlots = 32; a.qCount = 4;
  a.nativeRelu = true;
  pass3::Options one;
  one.minScale = one.maxScale = 42; one.maxK = 0; one.alpha = -1;
  auto ordinary = solve(linear, "first.mlir", spec, a, one);
  check(ordinary.program.reluSpans.empty() && ordinary.solution.p.size() == 1,
        "capability forced a ReLU or changed legacy one-P");
  a.nativeRelu = false;
  check(same(ordinary.solution, solve(linear, "unrelated-name.mlir", spec, a, one).solution),
        "source name or unused capability affects physical solution");
  a.nativeRelu = true; a.requireReluWitness = true;
  std::string diag;
  llvm::raw_string_ostream log(diag);
  NativeArithmeticProgram unused;
  check(mlir::failed(deriveNativeArithmetic(linear, "audit", spec, a, unused, log)) &&
        diag.find("original ReLU witness") != std::string::npos,
        "explicit audit did not reject the same source for the missing witness");

  auto two = one; two.alpha = 2;
  auto autodetect = one; autodetect.alpha = 0;
  const auto &p = ordinary.program;
  const auto dual = searchNativeParameters(p, two);
  check(dual.p.size() == 2, "two-P request not respected");
  pass3::Solution independentlyVerified;
  lowerNativePhysical(p, dual, autodetect, budget, nullptr, &independentlyVerified);
  check(same(dual, independentlyVerified), "auto-P failed to replay the allowed two-P basis");
  lowerNativePhysical(p, ordinary.solution, autodetect, budget, nullptr, &independentlyVerified);
  check(same(ordinary.solution, independentlyVerified), "returned solution is not the physical replay");
  bool rejected = false;
  try { lowerNativePhysical(p, dual, one, budget); }
  catch (const std::invalid_argument &) { rejected = true; }
  check(rejected, "legacy one-P silently accepted the separately certified two-P candidate");

  // A real spatial witness is not a parameter request. Check the receipt as
  // well as the returned assignment, with both magnitude modes specified.
  a.requireReluWitness = false;
  const auto spatial = read(root / "spatial/conv_pool.mlir");
  const auto spatialPorts = read(root / "spatial/ports.json");
  for (bool split : {true, false}) {
    auto policy = one; policy.coSlotMagnitude = split;
    const auto r = solve(spatial, "different-label", spatialPorts, a, policy);
    check(r.solution.p.size() == 1 && r.solution.scale == policy.minScale,
          "spatial witness overrode a pinned basis or scale");
    const auto plan = lowerNativePhysical(r.program, r.solution, policy, budget);
    check(plan.getObject("spatial") != nullptr, "lost spatial source witness");
    const auto *request = plan.getObject("n2_search");
    check((request && request->getString("linear_entry_policy") == "co-slot-v1") == split,
          "magnitude policy in physical receipt differs from request");
    size_t tracked = 0;
    for (const auto &edge : *plan.getArray("edges"))
      tracked += edge.getAsObject()->getObject("co_slot") != nullptr;
    check((tracked != 0) == split, "physical edge provenance differs from requested mode");
  }

  // The scalar graph survives this fault intact. Native search must still
  // fail: there is no payload with which to materialize the certified mask.
  auto &broken = ordinary;
  check(!broken.program.publicOperands.empty(), "fixture has no materialized mask");
  auto scalarModel=linearPass3NoiseView(broken.program,one);
  check(mlir::succeeded(scalarModel), "could not construct scalar control");
  checkMaterializedOrder(*scalarModel, autodetect);
  broken.program.publicOperands.clear();
  auto scalar = broken.solution;
  check(pass3::replay(*scalarModel, one, scalar).reason.empty(), "control scalar replay failed");
  rejected = false;
  try { (void)searchNativeParameters(broken.program, one); }
  catch (const std::invalid_argument &e) { rejected = llvm::StringRef(e.what())=="invalid source-derived linear route evidence"; }
  check(rejected, "an abstract replay alone admitted missing physical payloads");
  rejected = false;
  try { (void)lowerNativePhysical(broken.program,broken.solution,one,budget); }
  catch (const std::invalid_argument &e) { rejected = llvm::StringRef(e.what())=="invalid source-derived linear route evidence"; }
  check(rejected, "lowering admitted the same missing payload");
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
