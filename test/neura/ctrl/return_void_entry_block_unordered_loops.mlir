// Tests that a void return in the entry block of a function with two loop
// nests that are not chained is rejected: neither loop starts from the done
// signal of the other, so no single loop marks the end of the function and the
// return has no trigger. --lower-affine-to-neura always chains the loops it
// lowers, so the input is already in the neura dialect.

// RUN: not mlir-neura-opt %s \
// RUN:   --lower-llvm-to-neura \
// RUN:   --canonicalize-return 2>&1 | FileCheck %s

func.func @return_void_after_unordered_loops(%a: memref<8xi32>, %b: memref<8xi32>) attributes {accelerator = "neura"} {
  %0 = "neura.constant"() <{value = true}> : () -> i1
  %i, %valid_i = "neura.loop_control"(%0) <{end = 8 : i64, iterationType = "increment", start = 0 : i64, step = 1 : i64}> : (i1) -> (index, i1)
  %v = neura.load_indexed %a[%i : index] memref<8xi32> : i32
  %1 = "neura.constant"() <{value = true}> : () -> i1
  %j, %valid_j = "neura.loop_control"(%1) <{end = 8 : i64, iterationType = "increment", start = 0 : i64, step = 1 : i64}> : (i1) -> (index, i1)
  neura.store_indexed %v to %b[%j : index] memref<8xi32> : i32
  return
}

// CHECK: error: void return in a block with 2 loop nests that no other loop nest starts from is not supported; only the last loop nest of one chain can trigger the return
