// Tests that lower-arith-to-neura converts arith.cmpf to neura.fcmp and keeps
// the ordered or unordered predicate name.

// RUN: mlir-neura-opt --assign-accelerator --lower-arith-to-neura %s -o %t
// RUN: FileCheck %s --input-file=%t

// Unordered greater-than is the comparison torch-mlir emits for ReLU.
func.func @relu(%a: f32) -> f32 {
  %zero = arith.constant 0.0 : f32
  %c = arith.cmpf ugt, %a, %zero : f32
  %r = arith.select %c, %a, %zero : f32
  return %r : f32
}

func.func @ordered(%a: f32, %b: f32) -> i1 {
  %c = arith.cmpf ole, %a, %b : f32
  return %c : i1
}

func.func @is_nan(%a: f32) -> i1 {
  %c = arith.cmpf uno, %a, %a : f32
  return %c : i1
}

// CHECK-NOT: arith.cmpf
// CHECK-LABEL: func.func @relu
// CHECK: "neura.fcmp"(%arg0, %{{.*}}) <{cmpType = "ugt"}> : (f32, f32) -> i1
// CHECK-NOT: arith.cmpf
// CHECK-LABEL: func.func @ordered
// CHECK: "neura.fcmp"(%arg0, %arg1) <{cmpType = "ole"}> : (f32, f32) -> i1
// CHECK-NOT: arith.cmpf
// CHECK-LABEL: func.func @is_nan
// CHECK: "neura.fcmp"(%arg0, %arg0) <{cmpType = "uno"}> : (f32, f32) -> i1
// CHECK-NOT: arith.cmpf
