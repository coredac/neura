// Checks the per-tile port limit: a tile has 8 data ports, one per neighbor
// offset it links to, and the cardinal ports facing the CGRA edge are
// reserved for memory and inter-CGRA connections.
//
// An interior king-mesh tile already uses all 8 ports, so one more skip link
// on tile (1,1) needs a 9th port and is rejected.
// RUN: sed 's/^link_overrides:$/&\n  - {src_tile_x: 1, src_tile_y: 1, dst_tile_x: 3, dst_tile_y: 1, existence: true}/' \
// RUN:   %S/architecture_king_mesh.yaml > %t-king.yaml
// RUN: not --crash mlir-neura-opt %s --assign-accelerator \
// RUN:   --lower-llvm-to-neura --canonicalize-return --canonicalize-live-in \
// RUN:   --leverage-predicated-value --transform-ctrl-to-data-flow --insert-data-mov \
// RUN:   --map-to-accelerator="mapping-strategy=heuristic" \
// RUN:   --architecture-spec=%t-king.yaml 2>&1 | FileCheck %s --check-prefix=KING
//
// The mesh corner tile (0,0) uses E and N, and W and S are reserved. Four
// skip links bring it to exactly 8 ports, which is accepted.
// RUN: sed 's/^link_overrides:$/&\n  - {src_tile_x: 0, src_tile_y: 0, dst_tile_x: 2, dst_tile_y: 0, existence: true}\n  - {src_tile_x: 0, src_tile_y: 0, dst_tile_x: 0, dst_tile_y: 2, existence: true}\n  - {src_tile_x: 0, src_tile_y: 0, dst_tile_x: 2, dst_tile_y: 2, existence: true}\n  - {src_tile_x: 3, src_tile_y: 3, dst_tile_x: 0, dst_tile_y: 0, existence: true}/' \
// RUN:   %S/architecture.yaml > %t-corner8.yaml
// RUN: mlir-neura-opt %s --assign-accelerator \
// RUN:   --lower-llvm-to-neura --canonicalize-return --canonicalize-live-in \
// RUN:   --leverage-predicated-value --transform-ctrl-to-data-flow --insert-data-mov \
// RUN:   --map-to-accelerator="mapping-strategy=heuristic" \
// RUN:   --architecture-spec=%t-corner8.yaml 2>&1 | FileCheck %s --check-prefix=CORNER8
//
// A fifth skip link needs a 9th port on tile (0,0).
// RUN: sed 's/^link_overrides:$/&\n  - {src_tile_x: 0, src_tile_y: 0, dst_tile_x: 2, dst_tile_y: 1, existence: true}/' \
// RUN:   %t-corner8.yaml > %t-corner9.yaml
// RUN: not --crash mlir-neura-opt %s --assign-accelerator \
// RUN:   --lower-llvm-to-neura --canonicalize-return --canonicalize-live-in \
// RUN:   --leverage-predicated-value --transform-ctrl-to-data-flow --insert-data-mov \
// RUN:   --map-to-accelerator="mapping-strategy=heuristic" \
// RUN:   --architecture-spec=%t-corner9.yaml 2>&1 | FileCheck %s --check-prefix=CORNER9

func.func @kernel() -> f32 {
  %a = llvm.mlir.constant(1.0 : f32) : f32
  %b = llvm.mlir.constant(2.0 : f32) : f32
  %c = llvm.fadd %a, %b : f32
  return %c : f32
}

// KING: Tile (1, 1) needs 9 ports, but a tile has 8 (edge-facing cardinal ports are reserved): SOUTHWEST WEST NORTHWEST SOUTH NORTH SOUTHEAST EAST NORTHEAST X2Y0
// KING-NOT: Tile (3, 1)
// KING: Failed to get architecture.

// CORNER8-NOT: needs
// CORNER8-NOT: Failed to get architecture.

// CORNER9: Tile (0, 0) needs 9 ports, but a tile has 8 (edge-facing cardinal ports are reserved): WEST SOUTH NORTH X0Y2 EAST X2Y0 X2Y1 X2Y2 X3Y3
// CORNER9: Failed to get architecture.
