// Checks that code generation fails on an architecture with a link from a tile
// to itself.
// RUN: sed 's/^link_overrides:$/&\n  - {src_tile_x: 0, src_tile_y: 0, dst_tile_x: 0, dst_tile_y: 0, existence: true}/' \
// RUN:   %S/../arch_spec/architecture.yaml > %t-arch.yaml
// RUN: not --crash mlir-neura-opt %s \
// RUN:   --assign-accelerator \
// RUN:   --lower-llvm-to-neura \
// RUN:   --canonicalize-return \
// RUN:   --canonicalize-live-in \
// RUN:   --leverage-predicated-value \
// RUN:   --transform-ctrl-to-data-flow \
// RUN:   --insert-data-mov \
// RUN:   --map-to-accelerator="mapping-strategy=heuristic" \
// RUN:   --architecture-spec=%t-arch.yaml \
// RUN:   --generate-code 2>&1 | FileCheck %s

func.func @kernel() -> f32 {
  %a = llvm.mlir.constant(1.0 : f32) : f32
  %b = llvm.mlir.constant(2.0 : f32) : f32
  %c = llvm.fadd %a, %b : f32
  return %c : f32
}

// CHECK: connects tile 0 to itself.
