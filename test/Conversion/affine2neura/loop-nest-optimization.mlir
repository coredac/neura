// RUN: mlir-neura-opt %s --lower-affine-to-neura | FileCheck %s

// This test verifies proper handling of various loop nest patterns.

module {
  func.func @perfect_nest_2d(%arg0: memref<10x20xf32>) {
    affine.for %i = 0 to 10 {
      affine.for %j = 0 to 20 {
        %v = affine.load %arg0[%i, %j] : memref<10x20xf32>
      }
    }
    return
  }

  func.func @two_top_level_loops(%arg0: memref<10xf32>, %arg1: memref<20xf32>) {
    affine.for %i = 0 to 10 {
      %v = affine.load %arg0[%i] : memref<10xf32>
    }
    affine.for %j = 0 to 20 {
      %w = affine.load %arg1[%j] : memref<20xf32>
    }
    return
  }

  func.func @sibling_loops_in_loop(%arg0: memref<10x20xf32>, %arg1: memref<10x20xf32>) {
    affine.for %i = 0 to 10 {
      affine.for %j = 0 to 20 {
        %v = affine.load %arg0[%i, %j] : memref<10x20xf32>
      }
      affine.for %k = 0 to 20 {
        %w = affine.load %arg1[%i, %k] : memref<10x20xf32>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @perfect_nest_2d(%arg0: memref<10x20xf32>)
// CHECK-NEXT: %0 = "neura.constant"() <{value = true}> : () -> i1
// CHECK-NEXT: %{{.*}}, %{{.*}} = "neura.loop_control"(%0) <{end = 10 : i64, iterationType = "increment", start = 0 : i64, step = 1 : i64}> : (i1) -> (index, i1)
// CHECK-NEXT: %{{.*}}, %{{.*}} = "neura.loop_control"(%{{.*}}) <{end = 20 : i64, iterationType = "increment", start = 0 : i64, step = 1 : i64}> : (i1) -> (index, i1)
//
// CHECK-NEXT: %{{.*}} = neura.load_indexed %arg0[%{{.*}}, %{{.*}} : index, index] memref<10x20xf32> : f32
// CHECK-NEXT: return
// CHECK-NEXT: }

// CHECK-LABEL: func.func @two_top_level_loops(%arg0: memref<10xf32>, %arg1: memref<20xf32>)
// CHECK-NEXT: %0 = "neura.constant"() <{value = true}> : () -> i1
// CHECK-NEXT: %{{.*}}, %{{.*}} = "neura.loop_control"(%0) <{end = 10 : i64, iterationType = "increment", start = 0 : i64, step = 1 : i64}> : (i1) -> (index, i1)
// CHECK-NEXT: %{{.*}} = neura.load_indexed %arg0[%{{.*}} : index] memref<10xf32> : f32
//
// The second loop starts from the done signal of the first loop.
// CHECK-NEXT: %2 = "neura.not"(%valid) : (i1) -> i1
// CHECK-NEXT: %3 = neura.grant_predicate %2, %2 : i1, i1 -> i1
// CHECK-NEXT: %{{.*}}, %{{.*}} = "neura.loop_control"(%3) <{end = 20 : i64, iterationType = "increment", start = 0 : i64, step = 1 : i64}> : (i1) -> (index, i1)
// CHECK-NEXT: %{{.*}} = neura.load_indexed %arg1[%{{.*}} : index] memref<20xf32> : f32
// CHECK-NEXT: return
// CHECK-NEXT: }

// CHECK-LABEL: func.func @sibling_loops_in_loop(%arg0: memref<10x20xf32>, %arg1: memref<10x20xf32>)
// CHECK-NEXT: %0 = "neura.constant"() <{value = true}> : () -> i1
// CHECK-NEXT: %nextindex, %valid = "neura.loop_control"(%0) <{end = 10 : i64, iterationType = "increment", start = 0 : i64, step = 1 : i64}> : (i1) -> (index, i1)
// CHECK-NEXT: %nextindex_0, %valid_1 = "neura.loop_control"(%valid) <{end = 20 : i64, iterationType = "increment", start = 0 : i64, step = 1 : i64}> : (i1) -> (index, i1)
// CHECK-NEXT: %{{.*}} = neura.load_indexed %arg0[%nextindex, %nextindex_0 : index, index] memref<10x20xf32> : f32
//
// The second inner loop starts from the done signal of the first inner loop,
// not from the valid signal of the outer loop.
// CHECK-NEXT: %2 = "neura.not"(%valid_1) : (i1) -> i1
// CHECK-NEXT: %3 = neura.grant_predicate %2, %2 : i1, i1 -> i1
// CHECK-NEXT: %nextindex_2, %valid_3 = "neura.loop_control"(%3) <{end = 20 : i64, iterationType = "increment", start = 0 : i64, step = 1 : i64}> : (i1) -> (index, i1)
// CHECK-NEXT: %{{.*}} = neura.load_indexed %arg1[%nextindex, %nextindex_2 : index, index] memref<10x20xf32> : f32
// CHECK-NEXT: return
// CHECK-NEXT: }
