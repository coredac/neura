// RUN: split-file %s %t
// RUN: not neura-interpreter %t/func_return.mlir --dataflow 2>&1 \
// RUN:   | head -n 400 | FileCheck %s --implicit-check-not="Output"
// RUN: not neura-interpreter %t/neura_return.mlir --dataflow 2>&1 \
// RUN:   | head -n 400 | FileCheck %s --implicit-check-not="Output"

// In dataflow mode a return ends execution as soon as it fires, so it is not
// ready until every op that may write memory has run: neura.store,
// neura.store_indexed, neura.memset and neura.kernel. The interpreter cannot
// execute these ops yet. Here the memset is ready only at level 4, after the
// return would be ready, so the error shows that the return waited for the
// memset instead of ending execution first. head bounds the output if
// execution never ends.

// CHECK: Unhandled op: "neura.memset"

//--- func_return.mlir
func.func @func_return_waits_for_memset(%p: i64, %v: i8) {
  %c = "neura.constant"() <{value = 1 : i64}> : () -> i64
  %n1 = "neura.add"(%c, %c) : (i64, i64) -> i64
  %n2 = "neura.add"(%n1, %n1) : (i64, i64) -> i64
  "neura.memset"(%p, %v, %n2) <{is_volatile = false}> : (i64, i8, i64) -> ()
  return
}

//--- neura_return.mlir
func.func @neura_return_waits_for_memset(%p: i64, %v: i8) {
  %c = "neura.constant"() <{value = 1 : i64}> : () -> i64
  %n1 = "neura.add"(%c, %c) : (i64, i64) -> i64
  %n2 = "neura.add"(%n1, %n1) : (i64, i64) -> i64
  "neura.memset"(%p, %v, %n2) <{is_volatile = false}> : (i64, i8, i64) -> ()
  "neura.return"() : () -> ()
}
