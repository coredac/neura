// A sum-of-squares loop vectorized by 8, compiled for function units with 4
// lanes. The pass divides the array into 2 shards: the kernel for one shard is
// 4 lanes wide, steps by 4 and stops at 32 of the 64 elements.
// RUN: mlir-neura-opt %s \
// RUN:   --assign-accelerator \
// RUN:   --lower-llvm-to-neura \
// RUN:   --shard-vector-loops \
// RUN:   --architecture-spec=%S/../../arch_spec/architecture_with_global_reduce.yaml \
// RUN:   | FileCheck %s --check-prefix=SHARD
// RUN: mlir-neura-opt %s \
// RUN:   --assign-accelerator \
// RUN:   --lower-llvm-to-neura \
// RUN:   --shard-vector-loops \
// RUN:   --promote-input-arg-to-const \
// RUN:   --fold-constant \
// RUN:   --canonicalize-return \
// RUN:   --canonicalize-live-in \
// RUN:   --leverage-predicated-value \
// RUN:   --transform-ctrl-to-data-flow \
// RUN:   --fold-constant \
// RUN:   --insert-data-mov \
// RUN:   --map-to-accelerator="mapping-strategy=heuristic" \
// RUN:   --architecture-spec=%S/../../arch_spec/architecture_with_global_reduce.yaml \
// RUN:   --generate-code -o %t-mapping.mlir
// RUN: FileCheck %s --input-file=tmp-generated-instructions.yaml --check-prefix=YAML

func.func @kernel(%a: !llvm.ptr, %out: !llvm.ptr) {
  %c0 = llvm.mlir.constant(0 : i64) : i64
  %c8 = llvm.mlir.constant(8 : i64) : i64
  %n = llvm.mlir.constant(64 : i64) : i64
  %zero = llvm.mlir.constant(dense<0> : vector<8xi32>) : vector<8xi32>
  llvm.br ^bb1(%c0, %zero : i64, vector<8xi32>)

^bb1(%i: i64, %acc: vector<8xi32>):
  %p = llvm.getelementptr inbounds %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
  %v = llvm.load %p : !llvm.ptr -> vector<8xi32>
  %sq = llvm.mul %v, %v : vector<8xi32>
  %acc_next = llvm.add %acc, %sq : vector<8xi32>
  %i_next = llvm.add %i, %c8 : i64
  %cmp = llvm.icmp "eq" %i_next, %n : i64
  llvm.cond_br %cmp, ^exit(%acc_next : vector<8xi32>), ^bb1(%i_next, %acc_next : i64, vector<8xi32>)

^exit(%r: vector<8xi32>):
  %sum = "neura.vector.reduce.add"(%r) : (vector<8xi32>) -> i32
  llvm.store %sum, %out : i32, !llvm.ptr
  return
}

// SHARD:      func.func @kernel
// SHARD-SAME: shard_info = {elements_per_shard = 32 : i64, num_shards = 2 : i64, sharded_args = ["arg0"], vector_lanes = 4 : i64}
// SHARD-DAG:  "neura.constant"() <{value = dense<0> : vector<4xi32>}>
// SHARD-DAG:  "neura.constant"() <{value = 4 : i64}>
// SHARD-DAG:  "neura.constant"() <{value = 32 : i64}>
// SHARD-NOT:  vector<8xi32>
// SHARD:      "neura.load"({{.*}}) : (!llvm.ptr) -> vector<4xi32>
// SHARD:      "neura.vector.reduce.add"({{.*}}) : (vector<4xi32>) -> i32

// YAML:      shard_info:
// YAML-NEXT:   num_shards: 2
// YAML-NEXT:   elements_per_shard: 32
// YAML-NEXT:   vector_lanes: 4
// YAML-NEXT:   sharded_args: ["arg0"]
