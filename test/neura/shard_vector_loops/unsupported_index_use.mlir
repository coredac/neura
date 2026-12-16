// y[i] = x[i + 1]: the last iteration of shard 0 needs the first element of
// shard 1, so the pass reports an error.

// RUN: not mlir-neura-opt %s \
// RUN:   --assign-accelerator \
// RUN:   --lower-llvm-to-neura \
// RUN:   --shard-vector-loops \
// RUN:   --architecture-spec=%S/../../arch_spec/architecture_with_global_reduce.yaml \
// RUN:   2>&1 | FileCheck %s

func.func @kernel(%x: !llvm.ptr, %y: !llvm.ptr) {
  %c0 = llvm.mlir.constant(0 : i64) : i64
  %c1 = llvm.mlir.constant(1 : i64) : i64
  %c8 = llvm.mlir.constant(8 : i64) : i64
  %n = llvm.mlir.constant(64 : i64) : i64
  llvm.br ^bb1(%c0 : i64)

^bb1(%i: i64):
  // CHECK: error: shard-vector-loops only supports a loop index that is used to step the loop, to end it, or directly as an array index
  %offset = llvm.add %i, %c1 : i64
  %p = llvm.getelementptr inbounds %x[%offset] : (!llvm.ptr, i64) -> !llvm.ptr, i32
  %v = llvm.load %p : !llvm.ptr -> vector<8xi32>
  %q = llvm.getelementptr inbounds %y[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
  llvm.store %v, %q : vector<8xi32>, !llvm.ptr
  %i_next = llvm.add %i, %c8 : i64
  %cmp = llvm.icmp "eq" %i_next, %n : i64
  llvm.cond_br %cmp, ^exit, ^bb1(%i_next : i64)

^exit:
  return
}

// The same kernel, with the offset written as a second getelementptr.
func.func @second_gep(%x: !llvm.ptr, %y: !llvm.ptr) {
  %c0 = llvm.mlir.constant(0 : i64) : i64
  %c8 = llvm.mlir.constant(8 : i64) : i64
  %n = llvm.mlir.constant(64 : i64) : i64
  llvm.br ^bb1(%c0 : i64)

^bb1(%i: i64):
  // CHECK: error: shard-vector-loops only supports a loop index that is used to step the loop, to end it, or directly as an array index
  %p = llvm.getelementptr inbounds %x[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
  %next = llvm.getelementptr inbounds %p[1] : (!llvm.ptr) -> !llvm.ptr, i32
  %v = llvm.load %next : !llvm.ptr -> vector<8xi32>
  %q = llvm.getelementptr inbounds %y[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
  llvm.store %v, %q : vector<8xi32>, !llvm.ptr
  %i_next = llvm.add %i, %c8 : i64
  %cmp = llvm.icmp "eq" %i_next, %n : i64
  llvm.cond_br %cmp, ^exit, ^bb1(%i_next : i64)

^exit:
  return
}
