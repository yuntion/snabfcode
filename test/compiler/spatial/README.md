# Native packed spatial sources

The opt-in `native-linalg` frontend accepts a static power-of-two physical
period. `in_slots` and `out_slots` are injective logical-to-physical maps,
not executable mask recipes. All four spatial ops take `(data, public_outs)`;
`outs` is a dense literal in the packed result layout, zero outside it.
Unknown attributes, properties, regions, layouts and channel mismatches fail
closed. Existing N1 `linalg.matvec` keeps its positive-zero outs contract.

* `snabf.conv2d`: logical CHW, OIHW cross-correlation weights, grouped
  channels, 2-D stride and explicit top/left/bottom/right zero padding.
  Optional inference `bn` applies to `weights * data + outs`. Folding uses
  directed MPFR-192 root endpoints, exact rational propagation and a uniquely
  rounded binary64 payload. The receipt carries gain intervals and row/bias
  rounding radii; a nonzero folded bias is a real encoded `AddPlain`.
* `snabf.avg_pool2d` and `snabf.reduce_sum`: same coordinate rules, per-channel
  rectangular window; averages divide by the number of **valid** source
  elements. A zero divisor is rejected. Reductions use the selected Pass 1
  subgroup route (not a promise of a logarithmic reduction tree).
* `snabf.rect_matvec`: arbitrary rectangular dense public weights. Input and
  output maps can differ. The fixed Hadamard and butterfly benchmarks supply
  actual signed coefficients rather than workload names to the compiler.
* `snabf.bilinear`: ordered product of two live encrypted SSA vectors in one
  ring. It does not introduce two independently encrypted external ports.

The physical plan binds source geometry, row isolation, divisors, BSGS mask
words, encoding scales and co-slot entrance gains. Check and lowering rebuild
all of them from the original bytes; a matching hash is insufficient. The
concrete Q, QP and search envelope require finite pinned security estimates.
This path has an engineering bound, not a probabilistic precision certificate.

Run the registered `NativeSpatialDualEntries`, `NativeSpatialSourceGuards`,
`NativeBilinearOrderedEntries` and `NormSoftmaxSynthesis` CTests with the
pinned native SDK. `SNABF_SPATIAL_CACHE` may select an owner-private estimator
cache. `cases.py` builds and encrypts 64 distinct inputs in a new directory;
`pack_replay.py` and `replay.py` separate raw observations from independent
verification. The latter consumes no compiler plan, Linux target or key.
`rebind.py` rechecks and byte-compares the three emitted files, not ciphertexts.

The DFT cases cover one 8-point radix-2 forward or inverse-direction linear
stage in real/imaginary lanes. They are not complete CKKS coefficient/slot
conversion or bootstrapping. Norm/Softmax tests certify scalar subkernels;
they do not implement a complete public encrypted LayerNorm or Softmax graph.
