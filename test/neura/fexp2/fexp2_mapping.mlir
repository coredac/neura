// Tests that neura.fexp2 is mapped onto a tile that has an fexp2 function unit,
// that it is bound to the tile for every time step of a multi-cycle latency,
// and that the mapping fails when no tile has the unit.

// The default architecture gives every tile an fexp2 function unit.
// RUN: mlir-neura-opt %s \
// RUN:   --assign-accelerator \
// RUN:   --lower-arith-to-neura \
// RUN:   --lower-llvm-to-neura \
// RUN:   --canonicalize-return \
// RUN:   --promote-input-arg-to-const \
// RUN:   --fold-constant \
// RUN:   --canonicalize-live-in \
// RUN:   --leverage-predicated-value \
// RUN:   --transform-ctrl-to-data-flow \
// RUN:   --fold-constant \
// RUN:   --insert-data-mov \
// RUN:   --map-to-accelerator="mapping-strategy=heuristic" -o %t-mapping.mlir
// RUN: FileCheck %s --input-file=%t-mapping.mlir --check-prefix=MAPPING

// RUN: echo "fexp2: 3" > %t-latency.yaml
// RUN: mlir-neura-opt %s \
// RUN:   --assign-accelerator \
// RUN:   --lower-arith-to-neura \
// RUN:   --lower-llvm-to-neura \
// RUN:   --canonicalize-return \
// RUN:   --promote-input-arg-to-const \
// RUN:   --fold-constant \
// RUN:   --canonicalize-live-in \
// RUN:   --leverage-predicated-value \
// RUN:   --transform-ctrl-to-data-flow \
// RUN:   --fold-constant \
// RUN:   --insert-data-mov \
// RUN:   --init-exec-latency --latency-spec=%t-latency.yaml \
// RUN:   --map-to-accelerator="mapping-strategy=heuristic" -o %t-latency.mlir
// RUN: FileCheck %s --input-file=%t-latency.mlir --check-prefix=LATENCY

// The tiles of architecture.yaml have no fexp2 function unit.
// RUN: not mlir-neura-opt %s \
// RUN:   --assign-accelerator \
// RUN:   --lower-arith-to-neura \
// RUN:   --lower-llvm-to-neura \
// RUN:   --canonicalize-return \
// RUN:   --promote-input-arg-to-const \
// RUN:   --fold-constant \
// RUN:   --canonicalize-live-in \
// RUN:   --leverage-predicated-value \
// RUN:   --transform-ctrl-to-data-flow \
// RUN:   --fold-constant \
// RUN:   --insert-data-mov \
// RUN:   --map-to-accelerator="mapping-strategy=heuristic" \
// RUN:   --architecture-spec=%S/../../arch_spec/architecture.yaml 2>&1 \
// RUN:   | FileCheck %s --check-prefix=NOUNIT

func.func @pow2(%x: f32) -> f32 {
  %y = "neura.fexp2"(%x) : (f32) -> f32
  %one = arith.constant 1.0 : f32
  %r = arith.addf %y, %one : f32
  return %r : f32
}

// MAPPING: "neura.fexp2"(%{{[0-9]+}}) {{{.*}}resource = "tile", time_step = 1 : i32

// The operation is bound to its tile at time steps 1 to 3, and its user runs
// after the last of them.
// LATENCY: "neura.fexp2"(%{{[0-9]+}}) {{{.*}}latency = 3 : i32, mapping_locs = [{{{.*}}time_step = 1 : i32{{.*}}time_step = 2 : i32{{.*}}time_step = 3 : i32
// LATENCY: "neura.fadd"(%{{[0-9]+}}) {{{.*}}time_step = 4 : i32

// NOUNIT: error: operation neura.fexp2 is not supported by any tile of the architecture; enable the fexp2 function unit on at least one tile
// NOUNIT: [MapToAcceleratorPass] Failed to map function.
