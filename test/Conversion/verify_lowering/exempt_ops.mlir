// Tests that verify-lowering-to-neura does not report func.return and
// memref.alloc, which may stay in an accelerated function. The pipeline has no
// lower-llvm-to-neura, so func.return is not lowered.

// RUN: mlir-neura-opt %s \
// RUN:   --assign-accelerator \
// RUN:   --lower-arith-to-neura \
// RUN:   --lower-memref-to-neura \
// RUN:   --verify-lowering-to-neura -o %t
// RUN: FileCheck %s --input-file=%t

func.func @alloc_and_return(%a: f32) -> memref<4xf32> {
  %buffer = memref.alloc() : memref<4xf32>
  %zero = arith.constant 0 : index
  memref.store %a, %buffer[%zero] : memref<4xf32>
  return %buffer : memref<4xf32>
}

// CHECK-LABEL: func.func @alloc_and_return
// CHECK-SAME: accelerator = "neura"
// CHECK: memref.alloc
// CHECK: neura.store
// CHECK: return
