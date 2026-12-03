# SN-ABF compiler

Security-Noise Coupled Algebraic Budget Flow on Google HEIR and Lattigo.

### Static compiler entry (phase 2)

`--frontend legacy-heir` remains the default. The explicit `--frontend native-linalg`
entry compiles the supported N1 subset without HEIR and does not fall back to
the legacy frontend. `test/compiler/product_native_n1.py` checks the four
reference programs through the public CLI and both MLIR entries. The separate
`test/compiler/product_native_relu.py` gate binds the original ReLU input SSA,
checks its reconstruction on a closed domain including zero, and accounts for
shared-input and internal perturbations together. This does not enable legacy
ReLU or issue a probabilistic precision certificate. Historical plans and
frozen helper bytes remain unchanged.

Release checks use both GCC and Clang 14. Do not capture structured binding
names in lambdas; use an explicit init-capture of the required member so the
same source builds on both toolchains. The isolated Go gate compares the full
`go list` result with the [controlled 29-package inventory](test/go-release.inventory)
before `go test -mod=readonly -count=1 ./...`. It includes the standalone
packing package and all twelve generated model packages. The generated models
and their data fixtures do not belong in Git.

For ordinary native single-ring compilation, `--frontend native-linalg`
accepts a single `--crypto-parameter-space <json>` with the original source
and input spec. Linear sites carry source-derived diagonals, layouts and
accumulators into a common Pass 3 optimizer. The driver has no separate
parameter search for spatial vs. deep circuits. See the
[parameter-space guide](doc/native-parameter-search.md) for the request
format, currently executable domain and failure semantics. Existing native
scalar flags are translated to the same request for this path. The
[full-slot Pass 4 gate](test/compiler/a2b_public.py) covers the bounded
neighbor/SiLU/diagonal graph at widths 8192 and 4097 (zero-padded). Its
adaptive comparison concerns key material, not latency. Neither path issues
a probabilistic precision certificate.

The [N0 inspection fixture](test/compiler/rfc004/contracts.mlir) shows the wire
format. `slot_map[i]` is the physical slot for logical row-major element `i`
within one period; a reduction group enumerates the actual contributing slots.
The optional third `lintrans` operand is the original destination initializer,
not an implicit zero. New rational scale fields use reduced decimal integers;
per-call `metadata` and `effective` refer to the actual M and E, not a proof
of the requested target. A fold's signed relative `residual` is
`realized/requested - 1`. No tag, hash or tolerance by itself is an execution
or certificate permit. On the configured SDK run
`ctest --test-dir build/native -R RFC004 --output-on-failure` for the contract
and four counterexample groups (Go and the pinned module cache are required).

On the configured Linux toolchain, build `snabf-opt` as for the native suite and point `SNABF_OPT` at that binary. The product entry accepts **one static packed f32 vector in/out**, constant matvecs, source-marked SiLU and residual addition. It does not consume a workload name, frozen corpus, hand-authored parameter file or an old plan. `--log-n`, `--q-count` and `--min-slots` specify the provisional HEIR typing capacity. Automatic deep bootstrapping is not in this subset. The source interval is a caller contract.

```bash
python3 src/tools/snabf_compile.py --mlir /path/to/model.mlir --input-bound 1 \
  --precision-bits 12 --security-bits 128 --mode keep-source --emit-go --out-dir /tmp/new-model
python3 test/compiler/phase2_static_smoke.py  # generates 3 matvecs, 2 SiLUs and a residual; encrypts and checks every slot
python3 test/compiler/test_phase2_entry.py -v
```

Use a **new** output directory. The compiler publishes `work/checked.mlir`, `compile.json` and, with `--emit-go`, `model.go` and `program.json` together after `go build` succeeds. Cache hits are owner-private local estimator measurements, not signed approvals. On a miss, `sage` and the pinned `LATTICE_ESTIMATOR` checkout (by default under `extern`) must be available. `adaptive` requires net benefit; `force-down` requires a verified, not necessarily profitable switch. Set `SNABF_PASS4_ESTIMATES` to the compiled `work/domains.json` for replay, or unset it for keep-source. `single-live-v1` (default) preserves the old crossing-residual rejection. Opt in to `--cut-profile dual-live-v1` for at most two live values on one periodic boundary with a terminal linear or residual-add suffix. This is not arbitrary multi-ciphertext repacking. No probabilistic certificate is issued. See [phase 2 decisions](doc/phase2-decisions.md).

For the three-arm encrypted regression, pass **only the source MLIR** (no checkpoint, cached plan or frozen truth). The runner derives a common corpus from the source, compiles each arm, checks all slots and writes `acceptance.json`, negative gate results, and `SHA256SUMS` in a new output directory:

```bash
python3 test/compiler/phase2_dual_live.py --source /path/to/cross_residual/source.mlir --out /tmp/dev2-new-run
```

The first full experiment is specified in [E01](doc/experiment-01.md).
The fixed-profile control and [native Pass 1](doc/pass1-revision/results.md) run end to end.
The primary compiler is now the native [SN-ABF dialect and C++ pass pipeline](doc/unified-ir-development.md).
Start with [SNABFDialect.td](src/compiler/ir/SNABFDialect.td), [the operations](src/compiler/ir/SNABFOps.td),
[Passes.td](src/compiler/ir/Passes.td), or [an actual selected module](doc/unified-ir-results/reuse64-joint.mlir).
The Pass 1 suite compares stock HEIR, independent routing and graph-wide key
reuse on three encrypted SiLU blocks. It also runs a separate end-to-end periodic-layout
ring-switched bootstrap, residual precision feedback and concrete Pass 3 specialization.
Run `bash src/tools/run_pass1.sh` for the C++/MLIR and ciphertext regressions.
Pass 1 has no Python optimizer or text-IR fallback.
This is not yet the four-pass E01 result.

The native [Pass 2 implementation and development report](doc/pass2-development.md)
extends that same planner with certified Remez stages, full activation DAGs,
and downstream feedback. [Encrypted results and decision records](doc/pass2-results/results.md)
cover the original models, a residual network and explicit composite-template coverage.
On the configured server run `bash /home/fhecompiler/src/tools/accept_pass2.sh`
for a fresh build, C++ tests, real encrypted acceptance and a new evidence archive.
The mathematical core requires the MPFI, MPFR and GMP development libraries.

The native [Pass 3 implementation](doc/pass3-development.md) selects concrete
RNS parameters and centered-prefix gadget sites, re-specializes HEIR, and
checks the actual Q/P before lowering. Its [encrypted comparison](doc/pass3-results/results.md)
includes independently optimized exact, joint, and same-ciphertext matched
exact runs on `reuse64` and `residual`. Entry point: `src/tools/run_pass3.sh`.

```text
doc/          Experiment protocol and measured integration results
extern/       Pinned HEIR, HiGHS, Go, Bazel and Lattigo source (extern/lattigo)
src/
  frontend/   SN-ABF extensions to the upstream HEIR frontend
  compiler/   ir/ and pass1/ through pass4/ implement native planning; Target/Lattigo/ is shared
  backend/    Lattigo kernels with explicit layout and level contracts
  tools/      Linux setup, compilation, and test entry points
test/         MLIR and profile fixtures, C++ regressions, encrypted Go tests
build/        Generated MLIR/Go, run manifests, and logs (not source)
```

On the Linux server, the dependencies are already under `extern`. On a clean
Linux x86-64 checkout, follow [the dependency instructions](extern/README.md).

The [Lattigo target](src/compiler/Target/Lattigo/README.md) documents which code
is emitted by upstream HEIR and which calls are bound to SN-ABF runtime kernels.

```bash
cd /home/fhecompiler
bash src/tools/bootstrap_mlir.sh  # first installation only, Ubuntu 22.04 x86-64
bash src/tools/run_pass1.sh       # current native suite; fresh build/pass1-revision/run.*
bash src/tools/run_reference.sh
```

The frontend calls `HeirOptBackend` and `HeirTranslateBackend` from
`extern/heir/frontend/heir/heir_cli`. It imports the project's MLIR, freezes the
reference `Q/P` through HEIR's parameter-file option, and writes `input.mlir`,
`lowered.mlir`, `model.go`, and `manifest.json` to `build/baseline/`.
The Go test executes that generated program on encrypted inputs and compares
the decoded outputs against an independent float64 SiLU reference. Results
are emitted as `SNABF_METRICS` JSON in `build/logs/reference-tests.log`.

## Frontend extension point

Keep local importers and model-specific annotations in `src/frontend`, without
editing `extern/heir/frontend`. `snabf_frontend.compile_reference` accepts an
`importer: Callable[[Path], str]`: return `linalg`/`secret` MLIR with the secret
arguments and activation domains annotated, and HEIR handles actual parsing,
verification, and lowering. The checked-in input is hand-authored in the
Torch-Linalg input form. A Torch/ONNX importer can use the same interface.

`HEIR_SOURCE_DIR` selects the upstream Python frontend and `HEIR_BIN_DIR`
selects the compiler binaries, so the project frontend can use a source-built
SN-ABF-enabled HEIR once the dialect is registered. The current reference arm
accepts plain HEIR IR and does not claim SN-ABF rewrites.

```bash
bash src/tools/test_heir_source.sh
```

This second command tries two targeted upstream Bazel tests. See
[server validation](doc/validation.md) for the results and fetch status.

## Pass 4: mixed-ring CKKS inference

`bash src/tools/run_pass4.sh` rebuilds the native passes, independently screens
concrete Q and QP instances with the pinned Sage estimator, and runs the
baseline, adaptive, and expensive-conversion arms on `reuse64` and `residual`.
It uses the archived Pass 3 inputs and float64 oracle, **not** their outputs
or timings. Each run creates its own `build/pass4/run.*` directory. The
multi-epoch C++ emitter lives in `src/compiler/Target/Lattigo`; Lattigo key
generation and encrypted execution live in `src/backend/ringswitch/epochs`.
The output ABI returns the checked sink in its actual key domain. A residual
that crosses the proposed boundary is evaluated in the retained source ring.
Full-packing split/repack and generic up-conversion are not
advertised as executable for this ABI.

`bash src/tools/run_pass4_ab.sh` compares the native C++ Go emitter to the
historical `go-bind` on the same four sets of ciphertexts and evaluation keys.
It separately tests a target-domain result, a residual crossing the last
linear layer, and a switching-key security rejection. The last two must run in
the source domain without a conversion key. The pinned HEIR translator emits
the shared ordinary CKKS functions; the online model calls them from straight-line
Go alongside the selected SN-ABF kernels. The reproduction does not edit that Go.

## Phase 2: multi-P search, exact GeLU and noise audit

The static source entry recognizes the supported linear, residual, SiLU and
exact erf-GeLU patterns before upstream lowering. It does not accept arbitrary
ONNX operators or replace erf-GeLU with tanh-GeLU. New run directories must
not already exist. On Linux with the pinned dependencies:

```bash
cd /home/fhecompiler
export SNABF_OPT="$PWD/build/native/ir/snabf-opt"
export LD_LIBRARY_PATH="$PWD/extern/mlir24/usr/lib/llvm-24/lib:$PWD/extern/mlir24/usr/lib/x86_64-linux-gnu:$PWD/extern/highs-install/lib:${LD_LIBRARY_PATH:-}"
run=$(mktemp -d)
python3 test/compiler/phase2_gelu_e2e.py --out "$run/gelu" --security-cache "$HOME/.cache/snabf/measure-v1"
python3 src/tools/verify_e2e_pass1_4.py "$run/gelu" --c1-gelu
python3 src/tools/replay_noise_audit.py "$run/gelu/mixed/model" --snabf-opt "$SNABF_OPT"
python3 test/compiler/phase2_multip_ablation.py --mlir /path/to/reuse64.mlir --out "$run/multip"
python3 test/compiler/phase2_multip_ablation.py --replay "$run/multip"
```

`--gadget-alpha 1..4` selects a fixed P count, `0` searches `{1,2}`; omitting
it (with no heterogeneous flag) preserves legacy single-P plans. Partly zero
CRT digits still require an external product. `--heterogeneous-scales` in the
source compiler enables the wider search **within the pinned HEIR integer
rescale bin**. The standalone native solver can search without this constraint;
such a result is not automatically HEIR-emittable. Inspect the actual non-base
Q spread, measured transforms and serialized bytes before interpreting a run.
The continuous bounds `--prime-bw-min`/`--prime-bw-max` default to 24/59;
q0 retains its own floor. `--aux-prime-margin-bits` defaults to two; larger
margins are checked against the products of the actual integer primes.
Only `joint` and `matched_exact` share a ciphertext, concrete basis and keys.

By default, `audits/noise_cert_audit.json` reports known and missing primitive
contracts; it is not a proof of the observed accuracy or a failure probability.
`--certify-failure-bits 40` requires a complete analytic certificate: without
one the compiler returns nonzero, retains a denial audit next to the requested
output, and publishes no model. Classical estimator screening remains separate.

### Public plaintext audit contract

`--snabf-check-plan="noise-audit=FILE b2i-local=true"` requires a sealed,
single-ring DirectGo v1 program. Its `snabf.b2i.local.v2` section is opt-in;
the default audit and v1 encoder receipts are unchanged. Replay with
`src/tools/replay_noise_audit.py` in `--b2i` mode with the original source
witness and ordered basis. A proposed audit is never an input to the bounds.

* The rounded DC coefficient `C` is derived only for bitwise-uniform public
  tiles of the supported binary64 branch (at least 16 slots), not from a
  mask's first element or ideal slot norm. All non-DC butterflies receive
  equal halves or zeros. The exact doubling and normalization recover the
  common value `w`; both permitted fixed-point roundings must agree.
* In Lattigo v6.2.0 `SingleFloat64ToFixedPointCRT` can write an unreduced
  positive word or the word `p` on a negative limb. For such a word `u`,
  the verifier checks `u + 2*p*log2(2*slots) < 2^64` before final reduction.
  This is an integer NTT guard, not a floating-point FFT error estimate.
  In `ring/ntt.go`, each forward butterfly optionally subtracts `4p` before
  adding at most `2p`. For a word `v` and a Montgomery twiddle `F < p`, the
  two high halves in `MRedLazy(v,F)` are each less than `p`, so the result
  lies in `[0,2p)` and is congruent to the modular product. The final
  `BRedAdd` uses `floor(2^64/p)`; for a single word its quotient underestimate
  is at most one. Sparse standard NTT replicates the reduced evaluations of
  the same DC polynomial. This applies to the actual non-Montgomery plaintext
  constructed by DirectGo, not to arbitrary caller-supplied NTT data.
* Multiplication carries the signed gain `C` on the parent error. The local
  encoding bias is `A * B * abs(C - E*w)` for parent metadata `A`, parent
  ideal magnitude bound `B` and actual encoder scale `E`; metadata drift is
  already charged separately. When the *whole* input decryption polynomial
  is known DC, integer CRT centering is exact: the correction is
  `center_Q(raw) - raw` and its absolute value is charged in output units.
  Otherwise a strict coefficient bound `2*bound < Q` is required. Proofs
  do not remove earlier missing obligations, even for multiplication by zero.

Nonuniform vectors, unsupported word ranges, unknown ciphertext wrap and
the joint validity law remain explicit obligations. No stochastic bound,
positive certificate or margin follows from these local identities.

### Replaying the 17-Q search refusal

`SNABF_PASS3_TRACE_REJECTIONS=1` records candidate rejections; it does not
relax a bound or enable emission. On Linux with the pinned toolchain:

```bash
run=$(mktemp -d)
SNABF_EXTERN=/home/fhecompiler/extern python3 test/compiler/phase2_17q_probe.py --out "$run/probe"
python3 test/compiler/phase2_17q_probe.py --replay "$run/probe"
```

For an independent native replay, append `--verify-native /path/to/snabf-opt`
to the second command. A successful diagnostic checks the original search
arms, their captured inputs and their refusals. It is **not** a successful
encrypted mid-depth run or an infeasibility proof for all parameterizations.
Keep the generated evidence outside the source repository.

For RFC-004 native source inspection, isolated Go package checks, and the
difference between these probes and encrypted N1 acceptance, see
[the native probe guide](doc/native-probes.md).

For the source-to-ciphertext single-ring engineering path (not the released
`--frontend native-linalg` CLI), see [the server gate](doc/native-single-engineering.md).

### Wave 1 B: local noise bounds, not a certificate

For the residual graph 55 of 59 obligations are proved locally; for single
GeLU the count is 58 of 62. Each still lacks four obligations and issues zero
probability certificates. The production `require-noise-cert=true` check must
deny both requests with exit code **1**; exit 0, a crash, or an unrelated
error is not a passing result. See the Wave 1 B note in the phase 2 decisions.
