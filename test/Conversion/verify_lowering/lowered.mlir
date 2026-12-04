// Tests that verify-lowering-to-neura accepts a function in which every
// operation was lowered, and leaves the IR unchanged.

// RUN: mlir-neura-opt %s \
// RUN:   --assign-accelerator \
// RUN:   --lower-arith-to-neura \
// RUN:   --lower-builtin-to-neura \
// RUN:   --lower-llvm-to-neura \
// RUN:   --verify-lowering-to-neura -o %t
// RUN: FileCheck %s --input-file=%t

func.func @add(%a: f32) -> f32 {
  %one = arith.constant 1.0 : f32
  %r = arith.addf %a, %one : f32
  return %r : f32
}

// CHECK-LABEL: func.func @add
// CHECK: neura.fadd
// CHECK: neura.return
