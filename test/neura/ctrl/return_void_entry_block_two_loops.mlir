// Tests a void return in the entry block of a function with two loop nests:
// the second loop starts from the done signal of the first loop, and the
// return is triggered by the done signal of the second loop, so it fires after
// both loops have completed.

// RUN: mlir-neura-opt %s \
// RUN:   --assign-accelerator \
// RUN:   --lower-affine-to-neura \
// RUN:   --lower-llvm-to-neura \
// RUN:   --promote-input-arg-to-const \
// RUN:   --fold-constant \
// RUN:   --canonicalize-return \
// RUN:   -o %t-canonicalized.mlir
// RUN: FileCheck %s --input-file=%t-canonicalized.mlir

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

// CHECK:      %nextindex, %valid = "neura.loop_control"(%0)
// CHECK:      %2 = "neura.not"(%valid) : (i1) -> i1
// CHECK-NEXT: %3 = neura.grant_predicate %2, %2 : i1, i1 -> i1
// CHECK-NEXT: %nextindex_0, %valid_1 = "neura.loop_control"(%3)
// CHECK:      %5 = "neura.not"(%valid_1) : (i1) -> i1
// CHECK-NEXT: %6 = neura.grant_predicate %5, %5 : i1, i1 -> i1
// CHECK-NEXT: "neura.return"(%6) {return_type = "void"} : (i1) -> ()
