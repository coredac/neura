// Checks that links between non-adjacent tiles get "X<dx>Y<dy>" port names.
// The architecture has no mesh links between columns 1 and 2, so every value
// that crosses between the two halves uses a multi-hop link of offset (2,0) or
// (-2,0).
// RUN: mkdir -p %t.dir
// RUN: cd %t.dir && mlir-neura-opt %s \
// RUN:   --assign-accelerator \
// RUN:   --lower-llvm-to-neura \
// RUN:   --canonicalize-return \
// RUN:   --canonicalize-live-in \
// RUN:   --leverage-predicated-value \
// RUN:   --transform-ctrl-to-data-flow \
// RUN:   --insert-data-mov \
// RUN:   --map-to-accelerator="mapping-strategy=heuristic" \
// RUN:   --architecture-spec=%S/../arch_spec/architecture_multi_hop_links.yaml \
// RUN:   --generate-code -o %t-mapping.mlir
// RUN: FileCheck %s --input-file=%t.dir/tmp-generated-instructions.yaml --check-prefix=YAML --implicit-check-not=LOCAL
// RUN: FileCheck %s --input-file=%t.dir/tmp-generated-instructions.asm --check-prefix=ASM --implicit-check-not=LOCAL

func.func @loop_test_multi_hop_links() -> f32 {
  %n        = llvm.mlir.constant(10 : i64) : i64
  %c0       = llvm.mlir.constant(0  : i64) : i64
  %c1       = llvm.mlir.constant(1  : i64) : i64
  %c1f      = llvm.mlir.constant(3.0 : f32) : f32
  %acc_init = llvm.mlir.constant(0.0 : f32) : f32

  llvm.br ^bb1(%c0, %acc_init : i64, f32)

^bb1(%i: i64, %acc: f32):
  %next_acc = llvm.fadd %acc, %c1f : f32
  %i_next   = llvm.add  %i, %c1    : i64
  %cmp      = llvm.icmp "slt" %i_next, %n : i64
  llvm.cond_br %cmp, ^bb1(%i_next, %next_acc : i64, f32), ^exit(%next_acc : f32)

^exit(%result: f32):
  return %result : f32
}

// YAML-DAG: operand: "X2Y0"
// YAML-DAG: operand: "X-2Y0"

// ASM-DAG: [X2Y0, RED]
// ASM-DAG: [X-2Y0, RED]
