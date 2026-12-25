// Tests a void return in the entry block of a function with one loop nest:
// the return is triggered when the loop completes, by the negated valid signal
// of the outermost neura.loop_control granted by itself, not by the inner
// loop and not by a one-time grant at the entry.

// RUN: mlir-neura-opt %s \
// RUN:   --assign-accelerator \
// RUN:   --lower-affine-to-neura \
// RUN:   --lower-llvm-to-neura \
// RUN:   --promote-input-arg-to-const \
// RUN:   --fold-constant \
// RUN:   --canonicalize-return \
// RUN:   -o %t-canonicalized.mlir
// RUN: FileCheck %s --input-file=%t-canonicalized.mlir --check-prefix=CANONICALIZE

// RUN: mlir-neura-opt %s \
// RUN:   --assign-accelerator \
// RUN:   --lower-affine-to-neura \
// RUN:   --lower-llvm-to-neura \
// RUN:   --promote-input-arg-to-const \
// RUN:   --fold-constant \
// RUN:   --canonicalize-return \
// RUN:   --canonicalize-live-in \
// RUN:   --leverage-predicated-value \
// RUN:   --transform-ctrl-to-data-flow \
// RUN:   --fold-constant \
// RUN:   -o %t-dataflow.mlir
// RUN: FileCheck %s --input-file=%t-dataflow.mlir --check-prefix=DATAFLOW

func.func @return_void_after_loop_nest(%a: memref<4x4xi32>, %b: memref<4x4xi32>) {
  affine.for %i = 0 to 4 {
    affine.for %j = 0 to 4 {
      %v = affine.load %a[%i, %j] : memref<4x4xi32>
      affine.store %v, %b[%i, %j] : memref<4x4xi32>
    }
  }
  return
}

// CANONICALIZE:      %nextindex, %valid = "neura.loop_control"(%0)
// CANONICALIZE-NEXT: %nextindex_0, %valid_1 = "neura.loop_control"(%valid)
// CANONICALIZE:      %2 = "neura.not"(%valid) : (i1) -> i1
// CANONICALIZE-NEXT: %3 = neura.grant_predicate %2, %2 : i1, i1 -> i1
// CANONICALIZE-NEXT: "neura.return"(%3) {return_type = "void"} : (i1) -> ()

// DATAFLOW:      %2 = "neura.not"(%valid) : (!neura.data<i1, i1>) -> !neura.data<i1, i1>
// DATAFLOW-NEXT: %3 = neura.grant_predicate %2, %2 : !neura.data<i1, i1>, !neura.data<i1, i1> -> !neura.data<i1, i1>
// DATAFLOW-NEXT: neura.return_void %3 : !neura.data<i1, i1>
// DATAFLOW-NEXT: neura.yield
