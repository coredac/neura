// RUN: split-file %s %t
// RUN: neura-interpreter %t/late_kernel.mlir --dataflow --verbose \
// RUN:   --memory-in=%t/memory.json --memory-out=%t/late_kernel.json \
// RUN:   | head -n 400 | FileCheck %s --check-prefix=LATE \
// RUN:       --implicit-check-not="value = 9.600000e+01"
// RUN: FileCheck %s --check-prefix=LATE-OUT --input-file=%t/late_kernel.json
// RUN: neura-interpreter %t/value_return.mlir --dataflow --verbose \
// RUN:   --memory-in=%t/memory.json | head -n 400 \
// RUN:   | FileCheck %s --check-prefix=VALUE
// RUN: neura-interpreter %t/neura_return.mlir --dataflow --verbose \
// RUN:   --memory-in=%t/memory.json | head -n 400 \
// RUN:   | FileCheck %s --check-prefix=NEURA
// RUN: neura-interpreter %t/two_kernels.mlir --dataflow --verbose \
// RUN:   | head -n 400 | FileCheck %s --check-prefix=TWO

// In dataflow mode a return ends execution as soon as it fires, but it is
// not ready until every op of the DFG pass that may write memory has run.
// In each case the kernel waits for a chain of adds, so without that rule
// the return is ready at an earlier level and the kernel never runs. head
// bounds the output if execution never ends.

// The return waits for the kernel, but not for ops that do not write
// memory: the add chain past the return's level does not run.
// LATE:      Entering neura.kernel
// LATE:      Final memory[input #0] = [14]
// LATE:      → Output: (void)
// LATE:      Execution terminated due to valid return
// LATE-OUT:  {"0":[14]}

// A value return waits too, although its value is ready at level 1.
// VALUE:      Final memory[input #0] = [14]
// VALUE:      → Output: 1.000000
// VALUE:      Execution terminated due to valid return

// neura.return behaves like func.return.
// NEURA:      Final memory[input #0] = [14]
// NEURA:      → Output: (void)
// NEURA:      Execution terminated due to valid return

// The return waits for every kernel, not only the first one. --memory-in
// allows one kernel per run, so both kernels start from zeros.
// TWO:      Final memory[input #0] = [2]
// TWO:      Final memory[input #0] = [16]
// TWO:      → Output: (void)
// TWO:      Execution terminated due to valid return

//--- late_kernel.mlir
func.func @late_kernel(%a: memref<1xi32>) {
  %c = "neura.constant"() <{value = 1 : i32}> : () -> i32
  %k1 = "neura.add"(%c, %c) : (i32, i32) -> i32
  %k2 = "neura.add"(%k1, %k1) : (i32, i32) -> i32
  neura.kernel inputs(%a, %k2 : memref<1xi32>, i32) {
  ^bb0(%arg: memref<1xi32>, %kk: i32):
    %v = "neura.load"(%arg) {constants = array<i64: 0>} : (memref<1xi32>) -> i32
    %s = "neura.add"(%v, %kk) : (i32, i32) -> i32
    "neura.store"(%s, %arg) {constants = array<i64: 0>} : (i32, memref<1xi32>) -> ()
    neura.yield
  }
  %d = "neura.constant"() <{value = 3 : i32}> : () -> i32
  %x1 = "neura.add"(%d, %d) : (i32, i32) -> i32
  %x2 = "neura.add"(%x1, %x1) : (i32, i32) -> i32
  %x3 = "neura.add"(%x2, %x2) : (i32, i32) -> i32
  %x4 = "neura.add"(%x3, %x3) : (i32, i32) -> i32
  %x5 = "neura.add"(%x4, %x4) : (i32, i32) -> i32
  return
}

//--- value_return.mlir
func.func @value_return(%a: memref<1xi32>) -> i32 {
  %c = "neura.constant"() <{value = 1 : i32}> : () -> i32
  %k1 = "neura.add"(%c, %c) : (i32, i32) -> i32
  %k2 = "neura.add"(%k1, %k1) : (i32, i32) -> i32
  neura.kernel inputs(%a, %k2 : memref<1xi32>, i32) {
  ^bb0(%arg: memref<1xi32>, %kk: i32):
    %v = "neura.load"(%arg) {constants = array<i64: 0>} : (memref<1xi32>) -> i32
    %s = "neura.add"(%v, %kk) : (i32, i32) -> i32
    "neura.store"(%s, %arg) {constants = array<i64: 0>} : (i32, memref<1xi32>) -> ()
    neura.yield
  }
  return %c : i32
}

//--- neura_return.mlir
func.func @neura_return(%a: memref<1xi32>) {
  %c = "neura.constant"() <{value = 1 : i32}> : () -> i32
  %k1 = "neura.add"(%c, %c) : (i32, i32) -> i32
  %k2 = "neura.add"(%k1, %k1) : (i32, i32) -> i32
  neura.kernel inputs(%a, %k2 : memref<1xi32>, i32) {
  ^bb0(%arg: memref<1xi32>, %kk: i32):
    %v = "neura.load"(%arg) {constants = array<i64: 0>} : (memref<1xi32>) -> i32
    %s = "neura.add"(%v, %kk) : (i32, i32) -> i32
    "neura.store"(%s, %arg) {constants = array<i64: 0>} : (i32, memref<1xi32>) -> ()
    neura.yield
  }
  "neura.return"() : () -> ()
}

//--- two_kernels.mlir
func.func @two_kernels(%a: memref<1xi32>) {
  %c = "neura.constant"() <{value = 1 : i32}> : () -> i32
  %k1 = "neura.add"(%c, %c) : (i32, i32) -> i32
  %k2 = "neura.add"(%k1, %k1) : (i32, i32) -> i32
  %k3 = "neura.add"(%k2, %k2) : (i32, i32) -> i32
  %k4 = "neura.add"(%k3, %k3) : (i32, i32) -> i32
  neura.kernel inputs(%a, %k1 : memref<1xi32>, i32) {
  ^bb0(%arg: memref<1xi32>, %kk: i32):
    %v = "neura.load"(%arg) {constants = array<i64: 0>} : (memref<1xi32>) -> i32
    %s = "neura.add"(%v, %kk) : (i32, i32) -> i32
    "neura.store"(%s, %arg) {constants = array<i64: 0>} : (i32, memref<1xi32>) -> ()
    neura.yield
  }
  neura.kernel inputs(%a, %k4 : memref<1xi32>, i32) {
  ^bb0(%arg: memref<1xi32>, %kk: i32):
    %v = "neura.load"(%arg) {constants = array<i64: 0>} : (memref<1xi32>) -> i32
    %s = "neura.add"(%v, %kk) : (i32, i32) -> i32
    "neura.store"(%s, %arg) {constants = array<i64: 0>} : (i32, memref<1xi32>) -> ()
    neura.yield
  }
  return
}

//--- memory.json
{"0": [10]}
