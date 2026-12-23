// A kernel with vectors of two widths is rejected, since the YAML records one
// vectorization factor per kernel.
// RUN: not mlir-neura-opt %s \
// RUN:   --assign-accelerator \
// RUN:   --lower-llvm-to-neura \
// RUN:   --promote-input-arg-to-const \
// RUN:   --fold-constant \
// RUN:   --canonicalize-return \
// RUN:   --canonicalize-live-in \
// RUN:   --leverage-predicated-value \
// RUN:   --transform-ctrl-to-data-flow \
// RUN:   --fold-constant \
// RUN:   --insert-data-mov \
// RUN:   --map-to-accelerator="mapping-strategy=heuristic" \
// RUN:   --architecture-spec=%S/../arch_spec/architecture_with_global_reduce.yaml \
// RUN:   --generate-code -o %t-mapping.mlir 2>&1 | FileCheck %s

func.func @kernel(%a: vector<4xi32>, %b: vector<8xi32>) -> i32 {
  %0 = "neura.vector.reduce.add"(%a) : (vector<4xi32>) -> i32
  %1 = "neura.vector.reduce.add"(%b) : (vector<8xi32>) -> i32
  %2 = llvm.add %0, %1 : i32
  return %2 : i32
}

// CHECK: kernel mixes vectors of 4 and 8 elements
