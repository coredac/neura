// Tests that ResMII accounts for the tiles that provide each function unit.
// The architecture has 16 tiles but a multiplier only on tile (1, 1), so the
// three multiplications of this kernel need three time steps on that tile.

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
// RUN:   --architecture-spec=%S/../arch_spec/architecture_one_multiplier.yaml \
// RUN:   -o %t-after-mapping.mlir

// RUN: FileCheck %s --input-file=%t-after-mapping.mlir

func.func @kernel(%a: i32, %b: i32, %c: i32, %d: i32) -> i32 {
  %0 = llvm.mul %a, %b : i32
  %1 = llvm.mul %0, %c : i32
  %2 = llvm.mul %1, %d : i32
  return %2 : i32
}

// CHECK: mapping_info = {compiled_ii = 3 : i32
// CHECK-SAME: rec_mii = 1 : i32, res_mii = 3 : i32
