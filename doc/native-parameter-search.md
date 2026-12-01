# Native single-ring parameter search

`--frontend native-linalg` sends supported source programs to the same C++ parameter search, whether an admitted linear site came from a matvec, a static spatial map or a reduction. `--frontend legacy-heir` remains the default. No graph name selects a search routine. Existing sealed legacy carriers remain readable; they are not automatically upgraded.

For example:

```sh
python3 src/tools/snabf_compile.py --frontend native-linalg --mode keep-source \
  --mlir source.mlir --input-spec ports.json --q-count 6 --min-slots 32 \
  --input-bound 1 --crypto-parameter-space space.json --emit-go --out-dir out
```

An example `space.json` (values are request coordinates, not hard-coded requirements):

```json
{
  "candidate_rings": [16384, 32768],
  "alpha_min": 1, "alpha_max": 2,
  "prime_bits_min": 24, "prime_bits_max": 59,
  "max_gadget_trunc_k": 8,
  "secret_dist": {"kind": "UniformTernary", "hamming_weight": 0, "gaussian_sigma": 0},
  "fresh_error_sigma": 3.2,
  "target_precision_bits": 12, "failure_budget_bits": 40,
  "security_target_bits": 128, "attack_model": "ClassicalRough"
}
```

The driver binds the request to the plan, including the exact binary64 bit patterns. A measured envelope for each candidate ring limits search; the emitted integer Q and QP must each pass a separate security check. `failure_budget_bits` is a requested parameter, not a claim that the compiled program has a failure certificate.

The truncation coordinate is an upper bound. This backend intersects `[0, max_gadget_trunc_k]` with its executable set `{0}`. If the bound is larger than zero, the search receipt records the requested upper bound and the effective `max_k=0`. Nonzero realized truncations remain unsupported.

For each imported linear site the compiler binds the source SSA identity, exact diagonal coefficient words, physical rotations, source/public initial accumulator and its projected output values, and the two slot layouts. The public planned/checked carrier exposes the site evidence; `program.json` binds each operator digest. The checker and lowering independently reconstruct the source-derived evidence before accepting either representation. Failing a binding is an error, not a reason to try another solver.

Inspect `planned.mlir` or `checked.mlir` for module `@__native_linear_sites`. Each private function there contains one registered `snabf.lintrans`, not a substitute implementation of the whole source function. Its argument and result are bound to the original source edges (including nonlinear producers). The table operand is the normalized constant matrix; the original outs storage and the effective logical bias are retained separately. Layouts encode the source-to-slot order. An empty diagonal list requires the explicit native zero-support marker and a verified, actually zero constant; it does not invent a rotation or erase a nonzero accumulator. Both public consumers reconstruct and compare the operation tree as well as the summary.

`NativeParameterSearch` calls the same Pass 3 optimizer on a source-verified graph. A prospective solution must survive exact physical replay. Scalar and co-slot views have identical fresh error injection; only the latter can use validated co-slot inherited gains. The first feasible supported ring/auxiliary-basis setting in search order is used; this is not a global latency optimum across all rings or parameter policies.

The abstract format can describe more than this backend can execute. The current evidence path supports the pinned uniform ternary secret, fresh-error sigma 3.2 and classical rough estimator; native materialization supports untruncated keys and one or two auxiliary primes. A mismatched security law, an unsupported-only basis range, or a missing positive security result must not produce keys. This interface does not imply arbitrary source import, multi-epoch lowering, an end-to-end probability certificate or support for the full Wave 2 operator set.
