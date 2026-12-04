// RUN: neura-interpreter %s --verbose | FileCheck %s

// ====== Equal comparison (eq) ======
func.func @test_fcmp_eq_true() -> i1 {
  %a = arith.constant 3.14 : f32
  %eq = "neura.fcmp"(%a, %a) {cmpType = "eq"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 1.000000
  return %eq : i1  
}

func.func @test_fcmp_eq_false() -> i1 {
  %a = arith.constant 3.14 : f32
  %b = arith.constant 2.71 : f32
  %eq = "neura.fcmp"(%a, %b) {cmpType = "eq"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 0.000000
  return %eq : i1  
}

func.func @test_fcmp_ne_true() -> i1 {
  %a = arith.constant 3.14 : f32
  %b = arith.constant 2.71 : f32
  %ne = "neura.fcmp"(%a, %b) {cmpType = "ne"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 1.000000
  return %ne : i1  
}

func.func @test_fcmp_ne_false() -> i1 {
  %a = arith.constant 3.14 : f32
  %ne = "neura.fcmp"(%a, %a) {cmpType = "ne"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 0.000000
  return %ne : i1  
}

func.func @test_fcmp_lt_true() -> i1 {
  %a = arith.constant 2.0 : f32
  %b = arith.constant 3.0 : f32
  %lt = "neura.fcmp"(%a, %b) {cmpType = "lt"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 1.000000
  return %lt : i1  
}

func.func @test_fcmp_lt_false() -> i1 {
  %a = arith.constant 3.0 : f32
  %b = arith.constant 2.0 : f32
  %lt = "neura.fcmp"(%a, %b) {cmpType = "lt"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 0.000000
  return %lt : i1  
}

func.func @test_fcmp_le_true() -> i1 {
  %a = arith.constant 2.5 : f32
  %b = arith.constant 2.5 : f32
  %le = "neura.fcmp"(%a, %b) {cmpType = "le"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 1.000000
  return %le : i1  
}

func.func @test_fcmp_le_false() -> i1 {
  %a = arith.constant 3.5 : f32
  %b = arith.constant 2.5 : f32
  %le = "neura.fcmp"(%a, %b) {cmpType = "le"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 0.000000
  return %le : i1  
}

func.func @test_fcmp_gt_true() -> i1 {
  %a = arith.constant 5.0 : f32
  %b = arith.constant 3.0 : f32
  %gt = "neura.fcmp"(%a, %b) {cmpType = "gt"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 1.000000
  return %gt : i1  
}

func.func @test_fcmp_gt_false() -> i1 {
  %a = arith.constant 3.0 : f32
  %b = arith.constant 5.0 : f32
  %gt = "neura.fcmp"(%a, %b) {cmpType = "gt"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 0.000000
  return %gt : i1  
}

func.func @test_fcmp_ge_true() -> i1 {
  %a = arith.constant 5.0 : f32
  %b = arith.constant 5.0 : f32
  %ge = "neura.fcmp"(%a, %b) {cmpType = "ge"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 1.000000
  return %ge : i1  
}

func.func @test_fcmp_ge_false() -> i1 {
  %a = arith.constant 3.0 : f32
  %b = arith.constant 5.0 : f32
  %ge = "neura.fcmp"(%a, %b) {cmpType = "ge"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 0.000000
  return %ge : i1  
}

// ====== Ordered ("o") and unordered ("u") comparisons ======
// With a NaN operand (0x7FC00000) an ordered comparison is false and an
// unordered comparison is true.
func.func @test_fcmp_ogt_true() -> i1 {
  %a = arith.constant 3.0 : f32
  %b = arith.constant 2.0 : f32
  %c = "neura.fcmp"(%a, %b) {cmpType = "ogt"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 1.000000
  return %c : i1
}

func.func @test_fcmp_ogt_nan() -> i1 {
  %a = arith.constant 0x7FC00000 : f32
  %b = arith.constant 2.0 : f32
  %c = "neura.fcmp"(%a, %b) {cmpType = "ogt"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 0.000000
  return %c : i1
}

func.func @test_fcmp_ugt_false() -> i1 {
  %a = arith.constant 2.0 : f32
  %b = arith.constant 3.0 : f32
  %c = "neura.fcmp"(%a, %b) {cmpType = "ugt"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 0.000000
  return %c : i1
}

func.func @test_fcmp_ugt_nan() -> i1 {
  %a = arith.constant 0x7FC00000 : f32
  %b = arith.constant 2.0 : f32
  %c = "neura.fcmp"(%a, %b) {cmpType = "ugt"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 1.000000
  return %c : i1
}

func.func @test_fcmp_ole_true() -> i1 {
  %a = arith.constant 2.0 : f32
  %b = arith.constant 2.0 : f32
  %c = "neura.fcmp"(%a, %b) {cmpType = "ole"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 1.000000
  return %c : i1
}

func.func @test_fcmp_ule_nan() -> i1 {
  %a = arith.constant 2.0 : f32
  %b = arith.constant 0x7FC00000 : f32
  %c = "neura.fcmp"(%a, %b) {cmpType = "ule"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 1.000000
  return %c : i1
}

func.func @test_fcmp_oeq_nan() -> i1 {
  %a = arith.constant 0x7FC00000 : f32
  %b = arith.constant 0x7FC00000 : f32
  %c = "neura.fcmp"(%a, %b) {cmpType = "oeq"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 0.000000
  return %c : i1
}

func.func @test_fcmp_ueq_false() -> i1 {
  %a = arith.constant 2.0 : f32
  %b = arith.constant 3.0 : f32
  %c = "neura.fcmp"(%a, %b) {cmpType = "ueq"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 0.000000
  return %c : i1
}

func.func @test_fcmp_one_true() -> i1 {
  %a = arith.constant 2.0 : f32
  %b = arith.constant 3.0 : f32
  %c = "neura.fcmp"(%a, %b) {cmpType = "one"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 1.000000
  return %c : i1
}

func.func @test_fcmp_one_nan() -> i1 {
  %a = arith.constant 0x7FC00000 : f32
  %b = arith.constant 3.0 : f32
  %c = "neura.fcmp"(%a, %b) {cmpType = "one"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 0.000000
  return %c : i1
}

func.func @test_fcmp_une_nan() -> i1 {
  %a = arith.constant 0x7FC00000 : f32
  %b = arith.constant 3.0 : f32
  %c = "neura.fcmp"(%a, %b) {cmpType = "une"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 1.000000
  return %c : i1
}

func.func @test_fcmp_une_false() -> i1 {
  %a = arith.constant 3.0 : f32
  %b = arith.constant 3.0 : f32
  %c = "neura.fcmp"(%a, %b) {cmpType = "une"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 0.000000
  return %c : i1
}

func.func @test_fcmp_olt_true() -> i1 {
  %a = arith.constant 2.0 : f32
  %b = arith.constant 3.0 : f32
  %c = "neura.fcmp"(%a, %b) {cmpType = "olt"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 1.000000
  return %c : i1
}

func.func @test_fcmp_ult_false() -> i1 {
  %a = arith.constant 3.0 : f32
  %b = arith.constant 2.0 : f32
  %c = "neura.fcmp"(%a, %b) {cmpType = "ult"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 0.000000
  return %c : i1
}

func.func @test_fcmp_oge_false() -> i1 {
  %a = arith.constant 2.0 : f32
  %b = arith.constant 3.0 : f32
  %c = "neura.fcmp"(%a, %b) {cmpType = "oge"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 0.000000
  return %c : i1
}

func.func @test_fcmp_uge_true() -> i1 {
  %a = arith.constant 3.0 : f32
  %b = arith.constant 3.0 : f32
  %c = "neura.fcmp"(%a, %b) {cmpType = "uge"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 1.000000
  return %c : i1
}

func.func @test_fcmp_ord_true() -> i1 {
  %a = arith.constant 2.0 : f32
  %b = arith.constant 3.0 : f32
  %c = "neura.fcmp"(%a, %b) {cmpType = "ord"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 1.000000
  return %c : i1
}

func.func @test_fcmp_ord_nan() -> i1 {
  %a = arith.constant 2.0 : f32
  %b = arith.constant 0x7FC00000 : f32
  %c = "neura.fcmp"(%a, %b) {cmpType = "ord"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 0.000000
  return %c : i1
}

func.func @test_fcmp_uno_false() -> i1 {
  %a = arith.constant 2.0 : f32
  %b = arith.constant 3.0 : f32
  %c = "neura.fcmp"(%a, %b) {cmpType = "uno"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 0.000000
  return %c : i1
}

func.func @test_fcmp_uno_nan() -> i1 {
  %a = arith.constant 0x7FC00000 : f32
  %b = arith.constant 3.0 : f32
  %c = "neura.fcmp"(%a, %b) {cmpType = "uno"} : (f32, f32) -> i1
  // CHECK: [neura-interpreter]  → Output: 1.000000
  return %c : i1
}
