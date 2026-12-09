// RUN: bishengir-opt %s -hivm-inline-fixpipe | FileCheck %s

// CHECK-LABEL: func.func @inline_fixpipe_preserves_l2_cache_mode
// CHECK-NOT: hivm.hir.store
// CHECK: hivm.hir.fixpipe
// CHECK-SAME: l2_cache_mode = 4 : i32
func.func @inline_fixpipe_preserves_l2_cache_mode(
    %src: tensor<64x64xf32>,
    %dst: memref<64x64xf16, #hivm.address_space<gm>>) {
  %empty_f32 = tensor.empty() : tensor<64x64xf32>
  %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
      ins(%src : tensor<64x64xf32>)
      outs(%empty_f32 : tensor<64x64xf32>) -> tensor<64x64xf32>
  %empty_f16 = tensor.empty() : tensor<64x64xf16>
  %cast = hivm.hir.vcast ins(%fp : tensor<64x64xf32>)
                         outs(%empty_f16 : tensor<64x64xf16>) -> tensor<64x64xf16>
  hivm.hir.store ins(%cast : tensor<64x64xf16>)
                 outs(%dst : memref<64x64xf16, #hivm.address_space<gm>>)
                 {l2_cache_mode = 4 : i32}
  return
}
