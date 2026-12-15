// Tests that verify-lowering-to-neura names every operation that the
// lower-*-to-neura passes left in an accelerated function or neura.kernel, and
// that it reports nothing outside them.

// RUN: not mlir-neura-opt %s \
// RUN:   --assign-accelerator \
// RUN:   --lower-arith-to-neura \
// RUN:   --lower-builtin-to-neura \
// RUN:   --lower-llvm-to-neura \
// RUN:   --verify-lowering-to-neura 2>&1 | FileCheck %s

func.func @exp_floor(%a: f32) -> f32 {
  %one = arith.constant 1.0 : f32
  %e = math.exp %a : f32
  %f = math.floor %e : f32
  %r = arith.addf %f, %one : f32
  return %r : f32
}

// A function that holds a neura.kernel is not accelerated itself, so only the
// operation inside the kernel is reported.
func.func @kernel_holder(%a: f32) -> f32 {
  %outside = math.absf %a : f32
  %r = neura.kernel inputs(%outside : f32) {
  ^bb0(%x: f32):
    %s = math.sqrt %x : f32
    neura.yield results(%s : f32)
  } : f32
  return %r : f32
}

// CHECK: error: 'math.exp' op was not lowered to the neura dialect
// CHECK: error: 'math.floor' op was not lowered to the neura dialect
// CHECK-NOT: error:
// CHECK: error: 'math.sqrt' op was not lowered to the neura dialect
// CHECK-NOT: error:
