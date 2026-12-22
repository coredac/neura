// The initial value 5 is in lane 0 only. Every CGRA would get the first lanes
// of this constant and add 5 to the result once more, so it is rejected.

// RUN: not mlir-neura-opt %s --add-loop-index-offset 2>&1 | FileCheck %s
// CHECK: error: a vector constant whose lanes differ is only supported as the start of a loop index

func.func @sum_from_five() -> i32 attributes {accelerator = "neura"} {
  %init = "neura.constant"() <{value = dense<[5, 0, 0, 0, 0, 0, 0, 0]> : vector<8xi32>}> : () -> vector<8xi32>
  %total = "neura.vector.reduce.add"(%init) : (vector<8xi32>) -> i32
  "neura.return"(%total) : (i32) -> ()
}
