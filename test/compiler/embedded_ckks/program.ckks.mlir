// Hand-authored artifact for the Step 1 consumer. No frontend/planner claim.
!q0 = !mod_arith.int<562949952847873 : i64>
!q1 = !mod_arith.int<35184372121601 : i64>
!p0 = !mod_arith.int<1152921504606994433 : i64>
!q = !rns.rns<!q0,!q1>
!base = !rns.rns<!q0>
!qp = !rns.rns<!q0,!q1,!p0>
#hi = #polynomial.ring<coefficientType = !q, polynomialModulus = <1 + x**8192>>
#lo = #polynomial.ring<coefficientType = !base, polynomialModulus = <1 + x**8192>>
#k = #lwe.key<>
#s = #lwe.inverse_canonical_encoding<scaling_factor = 45>
#ss = #lwe.inverse_canonical_encoding<scaling_factor = 90>
#c0 = #lwe.modulus_chain<elements = <562949952847873 : i64, 35184372121601 : i64>, current = 0>
#c1 = #lwe.modulus_chain<elements = <562949952847873 : i64, 35184372121601 : i64>, current = 1>
#ab = #lwe.ciphertext_space<ring = #hi, encryption_type = mix>
#abc = #lwe.ciphertext_space<ring = #hi, encryption_type = mix, size = 3>
#res = #lwe.ciphertext_space<ring = #lo, encryption_type = mix>
!ct = !lwe.lwe_ciphertext<encoding = #s, ciphertext_space = #ab, key = #k, modulus_chain = #c1>
!mul = !lwe.lwe_ciphertext<encoding = #ss, ciphertext_space = #abc, key = #k, modulus_chain = #c1>
!rel = !lwe.lwe_ciphertext<encoding = #ss, ciphertext_space = #ab, key = #k, modulus_chain = #c1>
!out = !lwe.lwe_ciphertext<encoding = #s, ciphertext_space = #res, key = #k, modulus_chain = #c0>
module attributes {scheme.ckks, snabf.key_domain = "domain0", snabf.ks_rns = !qp,
 ckks.schemeParam = #ckks.scheme_param<logN = 13, Q = [562949952847873, 35184372121601], P = [1152921504606994433], logDefaultScale = 45, encryptionType = pk, encryptionTechnique = extended>} {
  func.func @eval(%w: tensor<2x!ct> {snabf.key_domain = "domain0", snabf.freshness = "fresh-pk", snabf.abs_bound = 1.0 : f64},
                  %x: !ct {snabf.key_domain = "domain0", snabf.freshness = "fresh-pk", snabf.abs_bound = 1.0 : f64}) -> !out {
    %i = arith.constant 0 : index
    %j = arith.constant 1 : index
    %w0 = tensor.extract %w[%i] : tensor<2x!ct>
    %w1 = tensor.extract %w[%j] : tensor<2x!ct>
    %rot = ckks.rotate %x <static_shift = 1 : i64> : !ct
    %t0 = ckks.mul %w0, %x : (!ct,!ct) -> !mul
    %t1 = ckks.mul %w1, %rot : (!ct,!ct) -> !mul
    %r0 = ckks.relinearize %t0 <from_basis = [0, 1, 2], to_basis = [0, 1]> : (!mul) -> !rel
    %r1 = ckks.relinearize %t1 <from_basis = [0, 1, 2], to_basis = [0, 1]> : (!mul) -> !rel
    %sum = ckks.add %r0, %r1 : (!rel,!rel) -> !rel
    %out = ckks.rescale %sum <to_ring = #lo> : !rel -> !out
    return %out : !out
  }
}
