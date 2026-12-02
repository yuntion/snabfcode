#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace snabf::encnoise {
enum class Op { X, W, Rotate, Mul, Add, Relin, Rescale };
enum class Schedule { Lazy, PerTerm };
enum class Verdict { Accept, Budget, Unsupported };
inline constexpr char modelV1[] = "lattigo-v6.2.0-standard-fresh-pk-periodic-v1";
struct Edge {
  Op op;
  std::vector<int> inputs;
  int diagonal = -1; // W and Rotate: offset; otherwise -1
  int degree = 0, level = -1;
  std::string scale; // canonical integer or reduced a/b; actual RN128 metadata
};
struct Request {
  int n=0, rows=0, columns=0, period=0, log_scale=0;
  std::vector<uint64_t> q,p;
  double abs_w=-1, abs_x=-1, tolerance=0, failure_bits=0;
  std::string domain, w_domain, x_domain, w_fresh, x_fresh, model;
  Schedule schedule=Schedule::Lazy;
  std::vector<int> diagonals;
  std::vector<Edge> edges;
  int sink=-1;
};
struct Row {
  int index, degree, level;
  std::string modulus, scale, ideal, error, coeff, raw_coeff, inverse_coeff;
  std::string fresh_pk, encoding, switch_error, rounding, left, right, cross, drift;
};
struct Result {
  Verdict verdict=Verdict::Unsupported;
  std::string diagnostic, normalized_error;
  std::vector<Row> rows;
};
Result verify(const Request &);
std::string rescaleMetadata(int log_scale, uint64_t last_prime);
} // namespace snabf::encnoise
