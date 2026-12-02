# B integration ABI: encrypted diagonals times encrypted vector

Base ad1fbc000064bb3e7b1e4a483307aabc4dfa56f9. C++20, `ir/EncMatvecNoise.h`,
`snabf::encnoise::Result verify(const Request&)`. Compile `ir/EncMatvecNoise.cpp`;
link GMPXX/GMP only. No planner, estimator, JSON or MLIR dependency. See the
published header `B/src/src/compiler/ir/EncMatvecNoise.h` for the exact ABI.

- A: project the candidate physical SSA onto Request; use `space.precisionTolerance()`
  and `space.failure_budget_bits`. Validate `requireCurrentEvidenceProfile()` and
  concrete search/security separately. Map Verdict::{Accept,Budget,Unsupported} one to one.
- C: reconstruct from the actual registered artifact, not a planner receipt. Normalize
  boundary IDs: x first, then W extracts in ascending offset, then every actual arithmetic
  instruction in order. Edges carry operand IDs, degree (not size), level and exact
  metadata as a reduced integer/rational. Only W/Rotate have a `diagonal` offset (not
  a tensor index); others use -1. Do not synthesize missing operations. Exact 2^d inputs,
  2^(2d) products and final RN128(2^(2d)/q[1]). `rescaleMetadata(d,q1)` is for candidates;
  check actual artifact metadata in the verifier. The base embedded consumer's
  `snabf.scale_exact` is the *physical* rational F^2/q1, not RN128(F^2/q1).
  Check that witness against the actual SSA/prime, then project the independently
  reconstructed **RN128** value to `Edge.scale`. Do not change a physical witness
  into a rounded one in the emitted program, or silently repair a forged one.
  Degree, level, operands, offsets, port/domain semantics, typed active basis,
  operation/EVK inventory and exact witnesses must match the registered artifact;
  a prospective candidate alone cannot meet this condition. Sink is the final edge.
- Set the three domains from the actual module/ports. `w_fresh` and `x_fresh` must
  both equal `fresh-pk`. `modelV1` means v6.2.0 Standard CKKS, Xs ternary P=2/3,
  Xe 3.2 cutoff 19.2, both ports under ONE PK, native pure-RNS keys, full periodic
  packing and B's guarded client encoder. This is a client precondition, not an
  attestation of externally supplied bytes. Generated Eval never imports the client guard.
- `normalized_error` bounds canonical complex slot error divided by actual metadata.
  It does not certify an unverified Decode implementation. The physical decoder, oracle
  comparison and estimator are separate. B uses deterministic support on the common
  execution; repeated key or x uses get no independence discount.
- Two ordered Q, singleton P, one domain; lazy or explicitly planned per-term. No
  truncation or cross-epoch conversion. Missing/unsupported is never a budget success.

C's Go acceptance driver can use `epochs.NewEncMatvecClient(p, M, K, absW, absX)`
from `snabf.local/compiler/src/backend/ringswitch/epochs` (client only). Call
`cw,cx,err := client.Encrypt(weightTiles, xTile)` with either period-S slices or
bitwise repeated full-slot arrays. It checks the real root table, distribution,
shape, individual input bound and zero pad and owns the only PK encryptor.
Use `Eval(client.EvaluationKeys(),cw,cx)` and `client.Decode(result)`; release
only EVKs to the server. C owns packing from the original tensor/ABI. Public
frontend and formal checker dispatch are automatic per `ENTRY-CONTRACT.md`.
Neither the planner nor a verifier should accept an unrecognized model string.

Private compiler-side core and client are available from `B/src` on branch
`b/encmatvec-noise` (first buildable core `74fe998591b063d46888a6f2d530417bf53e8ea0`).
Use the final B-RESULT ref for the stricter runtime metadata guard and tests.
Build instructions and independent receipt format: `doc/encmatvec/B-PROOF.md`.
