module {
  func.func @apply(%W: tensor<3x5xf64> {secret.secret, snabf.key_domain = "owner", snabf.freshness = "fresh-pk", snabf.abs_bound = 1.0 : f64},
                   %x: tensor<5xf64> {secret.secret, snabf.key_domain = "owner", snabf.freshness = "fresh-pk", snabf.abs_bound = 1.0 : f64}) -> tensor<3xf64> {
    %zero = arith.constant dense<0.0> : tensor<3xf64>
    %v = linalg.matvec ins(%W, %x : tensor<3x5xf64>, tensor<5xf64>) outs(%zero : tensor<3xf64>) -> tensor<3xf64>
    return %v : tensor<3xf64>
  }
}
