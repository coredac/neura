// Tests that rewrite-math-exp-to-exp2 rewrites math.exp x as
// math.exp2 (x * log2(e)) in an accelerated function, with log2(e) rounded to
// the type of the operand, and that the lowering passes then produce
// neura.fmul and neura.fexp2.

// RUN: mlir-neura-opt %s --assign-accelerator --rewrite-math-exp-to-exp2 \
// RUN:   -o %t-rewrite.mlir
// RUN: FileCheck %s --input-file=%t-rewrite.mlir --check-prefix=REWRITE

// RUN: mlir-neura-opt %s --assign-accelerator --rewrite-math-exp-to-exp2 \
// RUN:   --lower-arith-to-neura --lower-math-to-neura --lower-llvm-to-neura \
// RUN:   -o %t-lowered.mlir
// RUN: FileCheck %s --input-file=%t-lowered.mlir --check-prefix=LOWERED

func.func @exp_f32(%x: f32) -> f32 {
  %y = math.exp %x : f32
  return %y : f32
}

func.func @exp_f64(%x: f64) -> f64 {
  %y = math.exp %x : f64
  return %y : f64
}

func.func @exp_vector(%x: vector<4xf32>) -> vector<4xf32> {
  %y = math.exp %x fastmath<fast> : vector<4xf32>
  return %y : vector<4xf32>
}

// A dynamically shaped operand has no constant of its type, so the operation
// is left as it is.
func.func @exp_dynamic(%x: tensor<?xf32>) -> tensor<?xf32> {
  %y = math.exp %x : tensor<?xf32>
  return %y : tensor<?xf32>
}

// Only the operation inside the neura.kernel is rewritten: a function that
// holds a kernel is not assigned to an accelerator itself.
func.func @kernel_holder(%x: f32) -> f32 {
  %outside = math.exp %x : f32
  %r = neura.kernel inputs(%outside : f32) {
  ^bb0(%a: f32):
    %y = math.exp %a : f32
    neura.yield results(%y : f32)
  } : f32
  return %r : f32
}

// The main function is not assigned to an accelerator.
func.func @main(%x: f32) -> f32 {
  %y = math.exp %x : f32
  return %y : f32
}

// REWRITE-LABEL: func.func @exp_f32
// REWRITE: %[[LOG2E:.*]] = arith.constant 1.44269502 : f32
// REWRITE: %[[SCALED:.*]] = arith.mulf %arg0, %[[LOG2E]] : f32
// REWRITE: math.exp2 %[[SCALED]] : f32
// REWRITE-NOT: math.exp %

// REWRITE-LABEL: func.func @exp_f64
// REWRITE: arith.constant 1.4426950408889634 : f64
// REWRITE: math.exp2 %{{.*}} : f64

// REWRITE-LABEL: func.func @exp_vector
// REWRITE: arith.constant dense<1.44269502> : vector<4xf32>
// REWRITE: arith.mulf %arg0, %{{.*}} fastmath<fast> : vector<4xf32>
// REWRITE: math.exp2 %{{.*}} fastmath<fast> : vector<4xf32>

// REWRITE-LABEL: func.func @exp_dynamic
// REWRITE: math.exp %arg0 : tensor<?xf32>

// REWRITE-LABEL: func.func @kernel_holder
// REWRITE: math.exp %arg0 : f32
// REWRITE: neura.kernel
// REWRITE: arith.mulf %{{.*}}, %{{.*}} : f32
// REWRITE: math.exp2 %{{.*}} : f32

// REWRITE-LABEL: func.func @main
// REWRITE: math.exp %arg0 : f32

// LOWERED-LABEL: func.func @exp_f32
// LOWERED: %[[LOG2E:.*]] = "neura.constant"() <{value = 1.44269502 : f32}> : () -> f32
// LOWERED: %[[SCALED:.*]] = "neura.fmul"(%arg0, %[[LOG2E]]) : (f32, f32) -> f32
// LOWERED: "neura.fexp2"(%[[SCALED]]) : (f32) -> f32
// LOWERED-NOT: math.exp
// LOWERED-LABEL: func.func @exp_f64
