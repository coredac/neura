// RUN: neura-interpreter %s --dataflow --verbose | head -n 400 \
// RUN:   | FileCheck %s --implicit-check-not="value = 4.000000e+00" \
// RUN:       --implicit-check-not="value = 8.000000e+00"

// In dataflow mode a return ends execution as soon as it fires. The adds
// that become ready at a later level of the same DFG pass (values 4 and 8)
// do not run. head bounds the output if execution never ends.

// The void return is ready at level 1.
// CHECK: → Output: (void)
// CHECK: Execution terminated due to valid return
func.func @void_return_stops_at_once() {
  %c = "neura.constant"() <{value = 1 : i32}> : () -> i32
  %a = "neura.add"(%c, %c) : (i32, i32) -> i32
  %b = "neura.add"(%a, %a) : (i32, i32) -> i32
  %d = "neura.add"(%b, %b) : (i32, i32) -> i32
  return
}

// The value return is ready at level 2, as soon as %c is valid.
// CHECK: → Output: 1.000000
// CHECK: Execution terminated due to valid return
func.func @value_return_stops_at_once() -> i32 {
  %c = "neura.constant"() <{value = 1 : i32}> : () -> i32
  %a = "neura.add"(%c, %c) : (i32, i32) -> i32
  %b = "neura.add"(%a, %a) : (i32, i32) -> i32
  %d = "neura.add"(%b, %b) : (i32, i32) -> i32
  return %c : i32
}
