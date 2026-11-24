module {
  func.func @spatial(%x: tensor<32xf64> {secret.secret}) -> tensor<32xf64> {
    %b = arith.constant dense<[0.0, 0.015625, -0.03125, 0.046875, -0.0625, 0.078125, -0.09375, 0.109375, -0.125, 0.140625, -0.15625, 0.171875, -0.1875, 0.203125, -0.21875, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]> : tensor<32xf64>
    %z = arith.constant dense<0.0> : tensor<32xf64>
    %v = "snabf.conv2d"(%x, %b) {
      shape = array<i64: 1, 3, 5>, stride = array<i64: 1, 1>, padding = array<i64: 1, 1, 1, 1>, groups = 1 : i64,
      in_slots = array<i64: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14>,
      out_slots = array<i64: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14>,
      kernel = dense<[[[[0.03125, -0.0625, 0.09375], [0.125, 0.25, -0.15625], [-0.03125, 0.0625, 0.03125]]]]> : tensor<1x1x3x3xf64>,
      bn = {mean = dense<0.03125> : tensor<1xf64>, beta = dense<-0.015625> : tensor<1xf64>, gamma = dense<1.5> : tensor<1xf64>, variance = dense<0.75> : tensor<1xf64>, epsilon = 0.25 : f64}
    } : (tensor<32xf64>, tensor<32xf64>) -> tensor<32xf64>
    %y = "snabf.avg_pool2d"(%v, %z) {
      shape = array<i64: 1, 3, 5>, window = array<i64: 1, 3>, stride = array<i64: 1, 1>, padding = array<i64: 0, 1, 0, 1>,
      in_slots = array<i64: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14>,
      out_slots = array<i64: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14>
    } : (tensor<32xf64>, tensor<32xf64>) -> tensor<32xf64>
    return %y : tensor<32xf64>
  }
}
