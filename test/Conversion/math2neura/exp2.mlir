// Tests that lower-math-to-neura converts math.exp2 to neura.fexp2 in a
// function and in a neura.kernel assigned to the neura accelerator, and
// leaves it in a function that is not.

// RUN: mlir-neura-opt %s --assign-accelerator --lower-math-to-neura -o %t
// RUN: FileCheck %s --input-file=%t

func.func @pow2(%x: f32) -> f32 {
  %y = math.exp2 %x : f32
  return %y : f32
}

// The main function is not assigned to an accelerator.
func.func @main(%x: f32) -> f32 {
  %y = math.exp2 %x : f32
  return %y : f32
}

func.func @kernel_holder(%x: f32) -> f32 {
  %r = neura.kernel inputs(%x : f32) {
  ^bb0(%a: f32):
    %y = math.exp2 %a : f32
    neura.yield results(%y : f32)
  } : f32
  return %r : f32
}

// CHECK-LABEL: func.func @pow2
// CHECK: "neura.fexp2"(%arg0) : (f32) -> f32
// CHECK-NOT: math.exp2

// CHECK-LABEL: func.func @main
// CHECK: math.exp2

// CHECK-LABEL: func.func @kernel_holder
// CHECK: "neura.fexp2"(%{{.*}}) : (f32) -> f32
// CHECK-NOT: math.exp2
