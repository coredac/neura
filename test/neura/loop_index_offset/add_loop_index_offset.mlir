// The index i of a loop vectorized by 8 gets the offset wherever the loop body
// uses it: as an address (x[i]) and as a value (i * x[i]). Its increment and
// the exit test do not.

// RUN: mlir-neura-opt %s --add-loop-index-offset | FileCheck %s
// RUN: mlir-neura-opt %s --add-loop-index-offset --fold-constant | FileCheck %s --check-prefix=FOLD

func.func @index_weighted_sum() -> i32 attributes {accelerator = "neura"} {
  %x = "neura.constant"() <{value = "%arg0"}> : () -> !llvm.ptr
  %zero = "neura.constant"() <{value = 0 : i64}> : () -> i64
  %vzero = "neura.constant"() <{value = dense<0> : vector<8xi32>}> : () -> vector<8xi32>
  %start = "neura.constant"() <{value = dense<[0, 1, 2, 3, 4, 5, 6, 7]> : vector<8xi32>}> : () -> vector<8xi32>
  %step = "neura.constant"() <{value = 8 : i64}> : () -> i64
  %vstep = "neura.constant"() <{value = dense<8> : vector<8xi32>}> : () -> vector<8xi32>
  %bound = "neura.constant"() <{value = 64 : i64}> : () -> i64
  neura.br %zero, %vzero, %start : i64, vector<8xi32>, vector<8xi32> to ^loop
^loop(%i: i64, %sum: vector<8xi32>, %i_vec: vector<8xi32>):
  %addr = "neura.gep"(%x, %i) <{operandSegmentSizes = array<i32: 1, 1>, strides = [1]}> : (!llvm.ptr, i64) -> !llvm.ptr
  %v = "neura.load"(%addr) : (!llvm.ptr) -> vector<8xi32>
  %p = "neura.vmul"(%v, %i_vec) : (vector<8xi32>, vector<8xi32>) -> vector<8xi32>
  %sum_next = "neura.vadd"(%p, %sum) : (vector<8xi32>, vector<8xi32>) -> vector<8xi32>
  %i_next = "neura.add"(%i, %step) : (i64, i64) -> i64
  %i_vec_next = "neura.vadd"(%i_vec, %vstep) : (vector<8xi32>, vector<8xi32>) -> vector<8xi32>
  %done = "neura.icmp"(%i_next, %bound) <{cmpType = "eq"}> : (i64, i64) -> i1
  neura.cond_br %done : i1 then to ^exit else %i_next, %sum_next, %i_vec_next : i64, vector<8xi32>, vector<8xi32> to ^loop
^exit:
  %total = "neura.vector.reduce.add"(%sum_next) : (vector<8xi32>) -> i32
  "neura.return"(%total) : (i32) -> ()
}

// CHECK-LABEL: func.func @index_weighted_sum
// CHECK:       ^bb1(%[[I:.*]]: i64, %[[SUM:.*]]: vector<8xi32>, %[[IVEC:.*]]: vector<8xi32>):
// CHECK-DAG:     %[[OFF32:.*]] = "neura.constant"() <{value = "%index_offset"}> : () -> i32
// CHECK-DAG:     %[[IVEC2:.*]] = "neura.vadd"(%[[IVEC]], %[[OFF32]]) : (vector<8xi32>, i32) -> vector<8xi32>
// CHECK-DAG:     %[[OFF64:.*]] = "neura.constant"() <{value = "%index_offset"}> : () -> i64
// CHECK-DAG:     %[[I2:.*]] = "neura.add"(%[[I]], %[[OFF64]]) : (i64, i64) -> i64
// CHECK:         %[[ADDR:.*]] = "neura.gep"(%{{.*}}, %[[I2]])
// CHECK:         %[[V:.*]] = "neura.load"(%[[ADDR]])
// CHECK:         "neura.vmul"(%[[V]], %[[IVEC2]])
// CHECK:         %[[NEXT:.*]] = "neura.add"(%[[I]], %{{.*}})
// CHECK:         "neura.vadd"(%[[IVEC]], %{{.*}}) : (vector<8xi32>, vector<8xi32>) -> vector<8xi32>
// CHECK:         "neura.icmp"(%[[NEXT]], %{{.*}})

// FOLD-LABEL: func.func @index_weighted_sum
// FOLD-DAG:     "neura.vadd"(%{{.*}}) {rhs_value = "%index_offset"} : (vector<8xi32>) -> vector<8xi32>
// FOLD-DAG:     "neura.add"(%{{.*}}) {rhs_value = "%index_offset"} : (i64) -> i64
// FOLD-DAG:     "neura.vadd"(%{{.*}}) {rhs_value = dense<8> : vector<8xi32>} : (vector<8xi32>) -> vector<8xi32>

// The outer loop is not vectorized, so its index %row gets no offset.
func.func @outer_loop() attributes {accelerator = "neura"} {
  %x = "neura.constant"() <{value = "%arg0"}> : () -> !llvm.ptr
  %zero = "neura.constant"() <{value = 0 : i64}> : () -> i64
  %one = "neura.constant"() <{value = 1 : i64}> : () -> i64
  %step = "neura.constant"() <{value = 8 : i64}> : () -> i64
  %bound = "neura.constant"() <{value = 64 : i64}> : () -> i64
  neura.br %zero : i64 to ^outer
^outer(%row: i64):
  neura.br %zero : i64 to ^inner
^inner(%i: i64):
  %addr = "neura.gep"(%x, %row, %i) <{operandSegmentSizes = array<i32: 1, 2>, strides = [64, 1]}> : (!llvm.ptr, i64, i64) -> !llvm.ptr
  %v = "neura.load"(%addr) : (!llvm.ptr) -> vector<8xi32>
  "neura.store"(%v, %addr) : (vector<8xi32>, !llvm.ptr) -> ()
  %i_next = "neura.add"(%i, %step) : (i64, i64) -> i64
  %inner_done = "neura.icmp"(%i_next, %bound) <{cmpType = "eq"}> : (i64, i64) -> i1
  neura.cond_br %inner_done : i1 then to ^latch else %i_next : i64 to ^inner
^latch:
  %row_next = "neura.add"(%row, %one) : (i64, i64) -> i64
  %outer_done = "neura.icmp"(%row_next, %bound) <{cmpType = "eq"}> : (i64, i64) -> i1
  neura.cond_br %outer_done : i1 then to ^exit else %row_next : i64 to ^outer
^exit:
  "neura.return"() : () -> ()
}

// CHECK-LABEL: func.func @outer_loop
// CHECK:       ^bb1(%[[ROW:.*]]: i64):
// CHECK-NOT:     index_offset
// CHECK:       ^bb2(%[[I:.*]]: i64):
// CHECK:         %[[OFF:.*]] = "neura.constant"() <{value = "%index_offset"}> : () -> i64
// CHECK:         %[[I2:.*]] = "neura.add"(%[[I]], %[[OFF]])
// CHECK:         "neura.gep"(%{{.*}}, %[[ROW]], %[[I2]])
// CHECK-NOT:     index_offset
// CHECK:         return
