// Tests that the interpreter evaluates neura.fexp2 as 2 raised to the power of
// the operand.

// RUN: neura-interpreter %s --verbose | FileCheck %s

func.func @test_fexp2_positive_integer() -> f32 {
  %a = arith.constant 3.0 : f32
  %res = "neura.fexp2"(%a) : (f32) -> f32
  // CHECK: [neura-interpreter]  → Output: 8.000000
  return %res : f32
}

func.func @test_fexp2_zero() -> f32 {
  %a = arith.constant 0.0 : f32
  %res = "neura.fexp2"(%a) : (f32) -> f32
  // CHECK: [neura-interpreter]  → Output: 1.000000
  return %res : f32
}

func.func @test_fexp2_negative_integer() -> f32 {
  %a = arith.constant -2.0 : f32
  %res = "neura.fexp2"(%a) : (f32) -> f32
  // CHECK: [neura-interpreter]  → Output: 0.250000
  return %res : f32
}

func.func @test_fexp2_fraction() -> f32 {
  %a = arith.constant 0.5 : f32
  %res = "neura.fexp2"(%a) : (f32) -> f32
  // CHECK: [neura-interpreter]  → Output: 1.414214
  return %res : f32
}

// 2^128 does not fit in f32.
func.func @test_fexp2_overflow() -> f32 {
  %a = arith.constant 128.0 : f32
  %res = "neura.fexp2"(%a) : (f32) -> f32
  // CHECK: [neura-interpreter]  → Output: inf
  return %res : f32
}

// 0x7FC00000 is the bit pattern of a quiet NaN in f32.
func.func @test_fexp2_nan() -> f32 {
  %a = arith.constant 0x7FC00000 : f32
  %res = "neura.fexp2"(%a) : (f32) -> f32
  // CHECK: [neura-interpreter]  → Output: nan
  return %res : f32
}
