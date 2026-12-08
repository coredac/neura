// Checks that code generation fails when a route ends on a tile other than its
// consumer's. The mapping is generated normally, then every link in it is
// replaced by link 0, which goes from tile 0 to tile 1.
// RUN: mkdir -p %t.dir
// RUN: mlir-neura-opt %s \
// RUN:   --assign-accelerator \
// RUN:   --lower-llvm-to-neura \
// RUN:   --canonicalize-return \
// RUN:   --canonicalize-live-in \
// RUN:   --leverage-predicated-value \
// RUN:   --transform-ctrl-to-data-flow \
// RUN:   --insert-data-mov \
// RUN:   --map-to-accelerator="mapping-strategy=heuristic" \
// RUN:   --architecture-spec=%S/../arch_spec/architecture.yaml -o %t-mapping.mlir
// RUN: cd %t.dir && sed 's/{id = [0-9]* : i32\(, [^}]*resource = "link"\)/{id = 0 : i32\1/g' %t-mapping.mlir | \
// RUN:   not mlir-neura-opt --architecture-spec=%S/../arch_spec/architecture.yaml --generate-code 2>&1 | FileCheck %s

func.func @kernel() -> f32 {
  %a = llvm.mlir.constant(1.0 : f32) : f32
  %b = llvm.mlir.constant(2.0 : f32) : f32
  %c = llvm.fadd %a, %b : f32
  return %c : f32
}

// CHECK: error: route ends on tile 1, but its consumer is placed on tile
