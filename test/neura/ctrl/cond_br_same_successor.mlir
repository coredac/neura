// Tests a cond_br whose true and false edges both go to the same block: the
// live-in %c100 is appended once to each edge, not once per edge per visit.

// RUN: mlir-neura-opt %s \
// RUN:   --assign-accelerator \
// RUN:   --lower-llvm-to-neura \
// RUN:   --promote-input-arg-to-const \
// RUN:   --canonicalize-return \
// RUN:   --canonicalize-live-in \
// RUN:   | FileCheck %s

func.func @cond_br_same_successor(%in: i64) -> i64 {
  %c1 = llvm.mlir.constant(1 : i64) : i64
  %c100 = llvm.mlir.constant(100 : i64) : i64
  %cond = llvm.icmp "eq" %in, %c1 : i64
  llvm.cond_br %cond, ^merge(%c1 : i64), ^merge(%in : i64)

^merge(%x: i64):
  %y = llvm.mul %x, %c100 : i64
  llvm.br ^exit

^exit:
  return %y : i64
}

// CHECK:      neura.cond_br %3 : i1 then %1, %2 : i64, i64 to ^bb1 else %0, %2 : i64, i64 to ^bb1
// CHECK-NEXT: ^bb1(%4: i64, %5: i64):
// CHECK-NEXT:   %6 = "neura.mul"(%4, %5) : (i64, i64) -> i64
