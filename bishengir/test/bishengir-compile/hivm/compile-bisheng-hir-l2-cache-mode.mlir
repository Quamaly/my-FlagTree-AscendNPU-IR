// REQUIRES: hivmc
// UNSUPPORTED: bishengir_published
// A hinted GM operand whose nearest reinterpret_cast has a static offset. The
// encoded cast built for the hint carries a dynamic offset, so the layout
// attributes of the original cast must not be copied onto it.
// RUN: bishengir-compile --enable-hivm-compile %s -o %t.o
// RUN: llvm-nm %t.o | FileCheck %s --check-prefix=NM

// The hint is consumed into the address arithmetic through the run config global.
// NM: g_opSystemRunCfg
module {
  func.func @l2_cache_mode_static_offset(%valueA: memref<16xf16, #hivm.address_space<gm>>,
                                         %valueB: memref<16xf16, #hivm.address_space<gm>>)
                                         attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>}
  {
    %viewA = memref.reinterpret_cast %valueA to offset: [0], sizes: [16], strides: [1]
             : memref<16xf16, #hivm.address_space<gm>> to memref<16xf16, strided<[1]>, #hivm.address_space<gm>>
    %ubA = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
    hivm.hir.load ins(%viewA : memref<16xf16, strided<[1]>, #hivm.address_space<gm>>) outs(%ubA : memref<16xf16, #hivm.address_space<ub>>) {l2_cache_mode = 4 : i32}

    %viewB = memref.reinterpret_cast %valueB to offset: [0], sizes: [16], strides: [1]
             : memref<16xf16, #hivm.address_space<gm>> to memref<16xf16, strided<[1]>, #hivm.address_space<gm>>
    hivm.hir.store ins(%ubA : memref<16xf16, #hivm.address_space<ub>>) outs(%viewB : memref<16xf16, strided<[1]>, #hivm.address_space<gm>>) {l2_cache_mode = 4 : i32}
    return
  }
}
