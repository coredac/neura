// Tests a void return in the entry block of a function without branches: the
// return is triggered by a neura.grant_once of true instead of by a branch
// condition, and becomes a neura.return_void in dataflow form.

// RUN: mlir-neura-opt %s \
// RUN:   --assign-accelerator \
// RUN:   --lower-llvm-to-neura \
// RUN:   --promote-input-arg-to-const \
// RUN:   --fold-constant \
// RUN:   --canonicalize-return \
// RUN:   -o %t-canonicalized.mlir
// RUN: FileCheck %s --input-file=%t-canonicalized.mlir --check-prefix=CANONICALIZE

// RUN: mlir-neura-opt %s \
// RUN:   --assign-accelerator \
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

llvm.func @return_void_entry_block(%p: !llvm.ptr, %a: i32, %b: i32) {
  %sum = llvm.add %a, %b : i32
  llvm.store %sum, %p : i32, !llvm.ptr
  llvm.return
}

// CANONICALIZE:      "neura.store"(%1) {rhs_value = "%arg0"} : (i32) -> ()
// CANONICALIZE-NEXT: %2 = "neura.constant"() <{value = true}> : () -> i1
// CANONICALIZE-NEXT: %3 = "neura.grant_once"(%2) : (i1) -> i1
// CANONICALIZE-NEXT: "neura.return"(%3) {return_type = "void"} : (i1) -> ()

// DATAFLOW:      "neura.store"(%1) {rhs_value = "%arg0"} : (!neura.data<i32, i1>) -> ()
// DATAFLOW-NEXT: %2 = "neura.grant_once"() <{constant_value = true}> : () -> !neura.data<i1, i1>
// DATAFLOW-NEXT: neura.return_void %2 : !neura.data<i1, i1>
// DATAFLOW-NEXT: neura.yield
