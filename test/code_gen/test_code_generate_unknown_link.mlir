// Checks that code generation fails on a link id that the architecture does
// not have. The mapping is generated normally, then every link id in it is set
// to 999.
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
// RUN: sed 's/{id = [0-9]* : i32\(, [^}]*resource = "link"\)/{id = 999 : i32\1/g' %t-mapping.mlir | \
// RUN:   not --crash mlir-neura-opt --architecture-spec=%S/../arch_spec/architecture.yaml --generate-code 2>&1 | FileCheck %s

func.func @kernel() -> f32 {
  %a = llvm.mlir.constant(1.0 : f32) : f32
  %b = llvm.mlir.constant(2.0 : f32) : f32
  %c = llvm.fadd %a, %b : f32
  return %c : f32
}

// CHECK: Unknown link id 999.
