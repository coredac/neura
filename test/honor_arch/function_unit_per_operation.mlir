// Tests that an operation is placed only on a tile that has its function unit.
// In this architecture every tile has an adder, but only tile (1, 2) has the
// logic FU and only tile (2, 1) has the return FU.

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
// RUN:   --insert-data-mov \
// RUN:   --map-to-accelerator="mapping-strategy=heuristic" \
// RUN:   --architecture-spec=%S/../arch_spec/architecture_sparse_function_units.yaml \
// RUN:   -o %t-after-mapping.mlir

// RUN: FileCheck %s --input-file=%t-after-mapping.mlir

func.func @kernel(%a: i32, %b: i32) -> i32 {
  %0 = llvm.and %a, %b : i32
  return %0 : i32
}

// CHECK: mapping_info =
// CHECK: neura.and
// CHECK-SAME: x = 1 : i32, y = 2 : i32
// CHECK: neura.return_value
// CHECK-SAME: x = 2 : i32, y = 1 : i32
