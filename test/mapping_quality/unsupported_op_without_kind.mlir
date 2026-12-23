// Tests the diagnostic for an operation with no operation kind of its own.
// Such an operation runs on tiles with the add function unit (#369), so with
// no add unit the mapper says that instead of naming add as the operation's
// own unit.

// RUN: sed 's/"add", //g' %S/../arch_spec/architecture_4x4.yaml > %t-no-add.yaml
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
// RUN:   --architecture-spec=%t-no-add.yaml 2>&1 | FileCheck %s

func.func @fmax(%a: f32, %b: f32) -> f32 {
  %r = neura.fmax<"maxnum">(%a, %b : f32) : f32 -> f32
  return %r : f32
}

// CHECK: error: operation neura.fmax is not supported by any tile of the architecture; it has no function unit of its own and is placed on tiles with the add function unit, so enable that on at least one tile
// CHECK-NOT: enable the add function unit
