// RUN: bishengir-opt %s -hivm-infer-data-layout -hivm-aggregated-decompose-op="decompose-phase=after-infer-hivm-data-layout" | FileCheck %s

// CHECK-LABEL: func.func @load_to_nd2nz_preserves_l2_cache_mode
// CHECK: hivm.hir.vbrc
// CHECK: hivm.hir.nd2nz
// CHECK-SAME: l2_cache_mode = 4 : i32
// CHECK: hivm.hir.nd2nz
// CHECK-NOT: l2_cache_mode
// CHECK: hivm.hir.mmadL1
module {
  func.func @load_to_nd2nz_preserves_l2_cache_mode(
      %gmA: memref<64x64xf16, #hivm.address_space<gm>>,
      %gmB: memref<64x64xf16, #hivm.address_space<gm>>)
      attributes {hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %c0 = arith.constant 0 : index
    %c64 = arith.constant 64 : index
    %true = arith.constant true
    %cst = arith.constant 0.000000e+00 : f16
    %l1A = memref.alloc() : memref<64x64xf16, #hivm.address_space<cbuf>>
    %l1B = memref.alloc() : memref<64x64xf16, #hivm.address_space<cbuf>>
    %l0C = memref.alloc() : memref<64x64xf32, #hivm.address_space<cc>>
    hivm.hir.load ins(%gmA : memref<64x64xf16, #hivm.address_space<gm>>)
                  outs(%l1A : memref<64x64xf16, #hivm.address_space<cbuf>>)
                  {l2_cache_mode = 4 : i32}
                  pad_mode = <PadValue> pad_value = %cst : f16
                  left_padding_num = %c0 : index init_out_buffer = true
    hivm.hir.load ins(%gmB : memref<64x64xf16, #hivm.address_space<gm>>)
                  outs(%l1B : memref<64x64xf16, #hivm.address_space<cbuf>>)
    hivm.hir.mmadL1 ins(%l1A, %l1B, %true, %c64, %c64, %c64 :
                        memref<64x64xf16, #hivm.address_space<cbuf>>,
                        memref<64x64xf16, #hivm.address_space<cbuf>>,
                        i1, index, index, index)
                    outs(%l0C : memref<64x64xf32, #hivm.address_space<cc>>)
    return
  }
}
