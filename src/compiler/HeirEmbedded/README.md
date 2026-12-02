# Embedded CKKS artifact consumer (Step 1)

`snabf-ckks-codegen program.ckks.mlir` verifies one already-planned server
artifact and emits Go to standard output only on success. It does not plan a
layout, generate keys, read client packing metadata or invoke another compiler.
The input must define one supported, straight-line `func.func @eval` with a
static rank-one ciphertext tensor and a scalar ciphertext. The evaluator ABI
is `Eval(evk rlwe.EvaluationKeySet, w []*rlwe.Ciphertext, x *rlwe.Ciphertext)`.
The public parameters use the ordered integer Q/P arrays in the artifact, not
inferred prime bit sizes. Do not use compiler stdout as a file until the exit
status is zero if an existing output must be preserved.

The upstream HEIR pin, per-file original/adapted SHA-256s and license are in
`UPSTREAM.json` and `LICENSE`. `SourceLists.cmake` lists compilation and
TableGen inputs explicitly. The pin calls its Go translation unit
`lib/Target/Lattigo/LattigoEmitter.cpp` and its host sources `lib/Tablegen/`.
The server subset keeps the upstream arithmetic verifiers and lowering
patterns; it omits other cryptosystems, parameter solvers, resource loaders
and client key generation. `secret` supplies its upstream type, not secret
transforms. The native product build does not reference an external HEIR tree.
The optional historical build (`SNABF_NATIVE_ONLY=OFF`) remains separate.

Configure the existing `src/compiler` project using `SNABF_MLIR_ROOT` and its
normal prerequisites, then build target `snabf-ckks-codegen`. The SDK needs
its MLIR headers, `mlir-tblgen`, TableGen archives, component libraries and
LLVM shared library; sanitized builds also use the matching MLIR shared
library. Neither Bazel nor an HEIR command is a build or runtime tool here.
In the sanitized build the SDK is still the prebuilt SDK, while all in-tree
backend code is instrumented. `EmbeddedCKKSSingleFileContract` is an ordinary
CTest. The stronger chroot and Lattigo Go acceptance test runs separately on
Linux. The non-suffixed `.go` sources of a built program are never committed.
