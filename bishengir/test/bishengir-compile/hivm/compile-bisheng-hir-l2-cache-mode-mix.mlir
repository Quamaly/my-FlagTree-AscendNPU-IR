// REQUIRES: hivmc
// UNSUPPORTED: bishengir_published
// End-to-end MIX kernel test: both AIC (linalg.matmul input load -> nd2nz)
// and AIV (bias load + output store) carry l2_cache_mode = 4.
// Verifies InferHIVMDataLayout preserves l2_cache_mode on nd2nz and
// consumeL2CacheHints emits a weak AIC_OR_AIV @g_opSystemRunCfg (V) so hivmc
// splits mix_aic / mix_aiv and ld.lld merges the symbol cleanly.
// RUN: bishengir-compile --target=Ascend910B3 --enable-hfusion-compile=true --enable-hivm-compile=true --enable-triton-kernel-compile=true %s -o %t.o
// RUN: llvm-nm %t.o | FileCheck %s --check-prefix=NM

// NM: V g_opSystemRunCfg
module {
  func.func @l2_mix_dual(
      %arg0: memref<?xi8>,
      %arg1: memref<?xi8>,
      %gmA: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32},
      %gmB: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32},
      %gmD: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32},
      %gmC: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32},
      %g0: i32, %g1: i32, %g2: i32, %p0: i32, %p1: i32, %p2: i32)
      attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64,
                  global_kernel = "local", mix_mode = "mix", parallel_mode = "simd"} {
    %cst = arith.constant 0.000000e+00 : f32
    %viewA = memref.reinterpret_cast %gmA to offset: [0], sizes: [64, 64], strides: [64, 1]
             : memref<?xf16> to memref<64x64xf16, strided<[64, 1], offset: ?>>
    %viewB = memref.reinterpret_cast %gmB to offset: [0], sizes: [64, 64], strides: [64, 1]
             : memref<?xf16> to memref<64x64xf16, strided<[64, 1], offset: ?>>
    %viewD = memref.reinterpret_cast %gmD to offset: [0], sizes: [64, 64], strides: [64, 1]
             : memref<?xf16> to memref<64x64xf16, strided<[64, 1], offset: ?>>
    %viewC = memref.reinterpret_cast %gmC to offset: [0], sizes: [64, 64], strides: [64, 1]
             : memref<?xf16> to memref<64x64xf16, strided<[64, 1], offset: ?>>
    %allocA = memref.alloc() : memref<64x64xf16>
    %allocB = memref.alloc() : memref<64x64xf16>
    %allocD = memref.alloc() : memref<64x64xf16>
    memref.copy %viewA, %allocA {l2_cache_mode = 4 : i32} : memref<64x64xf16, strided<[64, 1], offset: ?>> to memref<64x64xf16>
    memref.copy %viewB, %allocB : memref<64x64xf16, strided<[64, 1], offset: ?>> to memref<64x64xf16>
    memref.copy %viewD, %allocD {l2_cache_mode = 4 : i32} : memref<64x64xf16, strided<[64, 1], offset: ?>> to memref<64x64xf16>
    %tA = bufferization.to_tensor %allocA restrict writable : memref<64x64xf16>
    %tB = bufferization.to_tensor %allocB restrict writable : memref<64x64xf16>
    %tD = bufferization.to_tensor %allocD restrict writable : memref<64x64xf16>
    %init = tensor.empty() : tensor<64x64xf32>
    %zero = linalg.fill ins(%cst : f32) outs(%init : tensor<64x64xf32>) -> tensor<64x64xf32>
    %mm = linalg.matmul ins(%tA, %tB : tensor<64x64xf16>, tensor<64x64xf16>)
                        outs(%zero : tensor<64x64xf32>) -> tensor<64x64xf32>
    %mmF16 = arith.truncf %mm : tensor<64x64xf32> to tensor<64x64xf16>
    %sum = arith.addf %mmF16, %tD : tensor<64x64xf16>
    bufferization.materialize_in_destination %sum in writable %viewC {l2_cache_mode = 4 : i32}
        : (tensor<64x64xf16>, memref<64x64xf16, strided<[64, 1], offset: ?>>) -> ()
    return
  }
}
