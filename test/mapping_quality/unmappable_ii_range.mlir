// Tests the diagnostics of a kernel that cannot be mapped within the II
// range of the architecture. The largest II is ctrl_mem_items (20 here).

// A kernel with 23 operations on a single tile needs an II of 23.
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
// RUN:   --map-to-accelerator="mapping-strategy=heuristic x-tiles=1 y-tiles=1" \
// RUN:   --architecture-spec=%S/../arch_spec/architecture_4x4.yaml \
// RUN:   -o %t-single-tile.mlir 2>&1 | FileCheck %s --check-prefix=MIN-II

// No tile of this architecture has the vector_reduce FU, so the mapper reports
// the operation and the FU instead of searching every II.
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
// RUN:   --architecture-spec=%S/../arch_spec/architecture_4x4.yaml \
// RUN:   -o %t-no-reduce.mlir 2>&1 | FileCheck %s --check-prefix=NO-II

func.func @add_chain(%a: i32) -> i32 {
  %0 = llvm.add %a, %a : i32
  %1 = llvm.add %0, %a : i32
  %2 = llvm.add %1, %a : i32
  %3 = llvm.add %2, %a : i32
  %4 = llvm.add %3, %a : i32
  %5 = llvm.add %4, %a : i32
  %6 = llvm.add %5, %a : i32
  %7 = llvm.add %6, %a : i32
  %8 = llvm.add %7, %a : i32
  %9 = llvm.add %8, %a : i32
  %10 = llvm.add %9, %a : i32
  %11 = llvm.add %10, %a : i32
  %12 = llvm.add %11, %a : i32
  %13 = llvm.add %12, %a : i32
  %14 = llvm.add %13, %a : i32
  %15 = llvm.add %14, %a : i32
  %16 = llvm.add %15, %a : i32
  %17 = llvm.add %16, %a : i32
  %18 = llvm.add %17, %a : i32
  %19 = llvm.add %18, %a : i32
  %20 = llvm.add %19, %a : i32
  return %20 : i32
}

func.func @reduce(%v: vector<4xi32>) -> i32 {
  %0 = "neura.vector.reduce.add"(%v) : (vector<4xi32>) -> i32
  return %0 : i32
}

// MIN-II: error: minimum II 23 (rec_mii = 1, res_mii = 23) exceeds the 20 control memory items (ctrl_mem_items) of the architecture

// NO-II: error: operation neura.vector.reduce.add is not supported by any tile of the architecture; enable the vector_reduce function unit on at least one tile
// NO-II-NOT: no mapping found for any II
