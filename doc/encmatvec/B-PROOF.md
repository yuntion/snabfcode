# Same-domain encrypted matvec: B's support contract

## Scope and trust boundary

This checks an ordered physical program, not a graph name, plaintext matrix or
security estimate. It is conditional on C binding the exact registered module
and on both ports coming from the guarded v6.2.0 client in the same key domain.
The client owns a single SK/PK and native full-level uncompressed base-two-zero
keys; its inputs are real tiles, not supplied ciphertexts. It checks ternary
`P=2/3` and the actual Gaussian `Sigma=3.2, Bound=19.2`. Uniformity here means
over every supported draw, **not** independence of the PK, its encrypted W
diagonals, the reused x, the secret, key-switch digits, or rounding residues.
An unknown sampler, missing fresh-PK contract, invalid SSA, or unsupported
word model is not a budget fallback. Eval is not an attestation mechanism.

Supported: Standard CKKS, N a power of two in [1024,65536], physical slots N/2,
S=bitceil(max(M,K))<=64 dividing N/2, two ordered distinct Q primes and one
distinct P prime, each 1 mod 2N and below 2^61. Source metadata is **exactly**
F=2^d for 1<=d<=53, real binary64 encoder, metadata precision 128, one prime
per rescale. Precision and finite public domains are interpreted as exact values
of the caller's binary64 numbers. No statistical error allocation is needed
for the local support theorem; it does not sign a generic 2^-40 certificate.

## The coefficient witness

For every SSA value construct an integral polynomial lifting its decryption in
Z[X]/(X^N+1), *before* returning to the active CRT interval. Let m be that
value's actual metadata, `tile[i]` the absolute envelope of its ideal (real)
slot i, and E a bound on the complex error `sigma(v)-m*ideal` on **all N**
conjugate embeddings. For any coefficient j, inverse evaluation at the N odd
roots gives `v[j]=(1/N) sum_k sigma_k(v)*root_k^(-j)`. Every physical slot
has one conjugate, and the ideal tile repeats across all N/2 slots. Therefore
`|v[j]| <= m*sum(tile)/S + E`. This is an integer-polynomial bound, not a
substitution of a sink slot magnitude for a coefficient. Independently compute
a raw coefficient bound below. For each actual value let U=min(raw,inverse),
B=floor(U). Require `2*U < Q_active` **and** `2*B < Q_active-1` before
propagating B. `PolyToBigintCentered` subtracts Q even at +floor(Q/2): the
extra one-integer exclusion is deliberate. Public ciphertext components need
not and generally do not have small coefficients.

For a real coefficient vector bounded by T, the modulus at any odd root is at
most `lambda*N*T`, lambda=1/sqrt(2): take the projection along the argument
of the sum and apply Cauchy-Schwarz to cosines. Their squared sum is N/2
because the double-angle root sum is zero. Use `k=46341/65536 > lambda` for
one factor, and the exact `lambda^2=1/2` for two. No random signs are assumed.

## Sources, including the shared public key

- The guarded encoder checks actual special FFT root entries as described
  in `src/compiler/ir/B2iDiagonal.md`. The initial equal halves double exactly;
  only 2S coefficient positions can be nonzero. With public bound b>0 use
  `h=max(b,2^-300)*log2(S)*2^-44`, normalized component transform error.
  S=1 is exact DC; an identically zero input has exactly zero encoding error.
  The floor in the envelope, not the data, covers underflow for tiny b.
  Per coefficient set `t=F*(b+h) < 2^60` and `u=1+(t+1)/2^51` (u=0 for b=0).
  Scaling by a positive power of two is exact for a finite already-encoded
  binary64 component. The rounding of its absolute value plus 0.5, followed by
  truncation to uint64, differs from that value by at most u, including an
  exponent crossing. No signed int64 cast. This uses the small-word arm of
  `schemes/ckks/utils.go:SingleFloat64ToFixedPointCRT`. Require for every q
  `max(q,floor(t+u))+2*q*log2(N) < 2^64` before the unrolled NTT. Hence
  `Bplain=floor(t+u)`, encoding slot error `2*S*(F*h+u)`.
- For the singleton-P `ring/basis_extension.go:ModUpPtoQ`, set hP=(P-1)/2.
  After adding hP the single normal CRT digit y is in [0,P). `reconstructRNS`
  removes `v*P` with `v=trunc(RN64(RN64(y)/RN64(P)))`. The quotient cannot
  exceed one (monotonic input rounding). If P<2^50, nonzero endpoint distance
  is at least 1/P and v=0. Otherwise, v=1 implies P-y <= P*2^-50:
  the two integer conversions and division each have relative error <=2^-53;
  `(1-u)/(1+u)^2 >= 1-4u` for u=2^-53. The lifted remainder `y-hP-vP`
  thus has absolute value <= `HP=hP` in the low case and
  `HP=hP+floor(P/2^50)+1` in the high case. It is one common integer on
  *all* Q limbs. For routine high-P constants, always using hP is incorrect.
- In `core/rlwe/encryptor.go:encryptZeroPk` write `pk0+pk1*s=ePK mod QP`.
  Each fresh ciphertext adds the integral lift
  `(u*ePK+e0+e1*s-r0-r1*s)/P`; the numerator is divisible coefficientwise.
  Ternary s,u have absolute coefficients <=1, actual Gaussian rejection before
  rounding gives <=19; |r0|,|r1|<=HP. So
  `T=floor((19*(2*N+1)+(N+1)*HP)/P)`. Start every W and x with
  `raw=Bplain+T, E=encoding+k*N*T`, even when b=0. Reusing x does not
  produce another draw or allow any cancellation at a later add.

## Actual arithmetic edges

- Rotate/relinearize: full singleton-P RNS decomposition has one digit per
  active limb, coefficient bounded by its q (the SDK center comparison is not
  an ideal symmetric division). Each generated key row has support 19. Native
  `GadgetProduct` divides by P with two remainder components. On the tested
  high level set `J=floor((19*N*(q0+q1)+(N+1)*HP)/P)`. Rotation permutes
  signed polynomial coefficients and the ideal slots, relinearization maps the
  input s^2 component to s. Charge `raw=Bparent+J`, `E=Eparent+k*N*J` on
  **each actual occurrence**; sharing the key earns no independence discount.
- Multiply: in the unreduced integral ring the product lift is congruent to
  decryption of the degree-2 product. `raw=N*Ba*Bb` by negacyclic convolution.
  The ideal tile is the pointwise product. With respective ideal peaks Ia,Ib,
  `E=ma*Ia*Eb + mb*Ib*Ea + Ea*Eb`. The last term is mandatory, including for
  zero ideal inputs. The operation itself has no rescale/relin or independent
  noise draw. Each multiplicative edge must pass its own coefficient test.
- Add: aligned, exactly equal metadata and actual degree/level required. Sum
  the two raw parent B's, two E's and pointwise ideal envelopes. Do this for
  **each accumulation prefix**, not just the last one.
- Rescale: only after a degree-one relinearization. The SDK removes q1 with
  `DivRoundByLastModulusManyNTT` on both components. With hq=(q1-1)/2 the
  output decrypts to `(v-r0-r1*s)/q1 mod q0`, an integral candidate. Charge
  `raw=(Bparent+(N+1)*hq)/q1` and the slot error
  `Eparent/q1 + (k*N+N^2/2)*hq/q1 + |mparent/q1-mout|*Iparent`.
  Terms bound sigma(r0), sigma(r1)*sigma(s), and **actual metadata drift**.
  Require `q1+(3+2*log2(N))*q0<2^64` for this forward NTT as in
  `src/compiler/ir/B2FreshMulRescale.md`. No q1 at the output. `mout` is
  nearest-even 128-significand rounding; `snabf.scale_exact` instead describes
  the physical rational. Never turn a forged physical witness into rounded metadata.
- Sink: compare `E/mout` to the exact requested tolerance. It is a canonical
  embedding bound, not a theorem about arbitrary Decode code or any other graph.
  Security, concrete prime selection, and independent formal artifact dispatch
  belong to A/C. For a budget failure the rows end at the first offending edge;
  a malformed later instruction must not be masked as recoverable budget.

## Independent checks

`test/compiler/encmatvec_noise/run.sh` rebuilds two standalone C++ probes,
replays both schedules in Python (Fraction and its own primality, rounding,
shape and edge reconstruction), runs ASan/UBSan, and runs actual native
Lattigo Go tests in the caller's private evidence directory. The tester's
transport is whitespace-delimited header, ordered Q/P, offsets and real SSA;
`replay.py REQUEST LEDGER` does not read reported bounds until comparison.
For arbitrary formally extracted requests:

```sh
"$OUT/probe" < candidate.request > actual.ledger
python3 test/compiler/encmatvec_noise/replay.py candidate.request actual.ledger
```

The Go probe builds raw row dot products independently from client diagonalization.
It tests every slot of two W times two x, then decrypts each actual SSA edge and
inverse-NTTs and CRT-centers every integer for comparison to the exact ledger.
It also exercises high-P ModUp at the decision boundary, noncanonical exact
metadata and input/model substitution. No observed number feeds the formulas.
These tests use a concrete SDK instance, not a substitute for an automatically
planned artifact or for the formal checker/backend isolation tests.

With `B_SELECTED_LOG` and `B_SELECTED_SHA256` set, also replay the three actual
selections in A's published log (two independently selected requests; the
per-term third is a deliberately forced comparison). Verify the file digest,
ordered integer Q and QP products, every A row's op and six exposed fields,
and the exact normalized value against the B replay. Execute each of those
physical instances with four real input combinations and compare all coefficients
to their ledger. A's log projection is not the registered MLIR operand graph.
