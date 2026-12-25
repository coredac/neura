// Tests that a void return in the entry block of a function with two loop
// nests is rejected: no single loop marks the end of the function, so the
// return has no trigger.

// RUN: not mlir-neura-opt %s \
// RUN:   --assign-accelerator \
// RUN:   --lower-affine-to-neura \
// RUN:   --lower-llvm-to-neura \
// RUN:   --promote-input-arg-to-const \
// RUN:   --fold-constant \
// RUN:   --canonicalize-return 2>&1 | FileCheck %s

func.func @return_void_after_two_loop_nests(%a: memref<8xi32>, %b: memref<8xi32>) {
  affine.for %i = 0 to 8 {
    %v = affine.load %a[%i] : memref<8xi32>
    affine.store %v, %b[%i] : memref<8xi32>
  }
  affine.for %i = 0 to 8 {
    %v = affine.load %b[%i] : memref<8xi32>
    affine.store %v, %a[%i] : memref<8xi32>
  }
  return
}

// CHECK: error: void return in a block with 2 outermost loops is not supported; only one loop nest can trigger the return
