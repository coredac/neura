// Maps the fir kernel onto an architecture whose two halves are joined only by multi-hop links.
// The architecture has no mesh links between columns 1 and 2, so every value that crosses between the two halves uses a multi-hop link of offset (2,0) or (-2,0).
// RUN: clang++ -S -emit-llvm -O3 -fno-vectorize -fno-unroll-loops -o %t-kernel-full.ll %S/../../benchmark/CGRA-Bench/kernels/fir/fir_int.cpp
// RUN: llvm-extract --rfunc=".*kernel.*" %t-kernel-full.ll -o %t-kernel-only.ll
// RUN: mlir-translate --import-llvm %t-kernel-only.ll -o %t-kernel.mlir

// RUN: mkdir -p %t.dir
// RUN: cp %t-kernel.mlir %t.dir/
// RUN: cd %t.dir && mlir-neura-opt %t-kernel.mlir \
// RUN:   --assign-accelerator \
// RUN:   --lower-llvm-to-neura \
// RUN:   --promote-input-arg-to-const \
// RUN:   --fold-constant \
// RUN:   --canonicalize-return \
// RUN:   --canonicalize-live-in \
// RUN:   --leverage-predicated-value \
// RUN:   --transform-ctrl-to-data-flow \
// RUN:   --fold-constant \
// RUN:   --insert-data-mov \
// RUN:   --map-to-accelerator="mapping-strategy=heuristic" \
// RUN:   --architecture-spec=%S/../../arch_spec/architecture_multi_hop_links.yaml \
// RUN:   --generate-code -o %t-mapping.mlir
// RUN: cp %t.dir/tmp-generated-instructions.yaml %t-generated-instructions.yaml
// RUN: cp %t.dir/tmp-generated-instructions.asm %t-generated-instructions.asm
// RUN: FileCheck %s --input-file=%t-generated-instructions.yaml --check-prefix=YAML --implicit-check-not=LOCAL
// RUN: FileCheck %s --input-file=%t-generated-instructions.asm --check-prefix=ASM --implicit-check-not=LOCAL

// YAML-DAG: operand: "X2Y0"
// YAML-DAG: operand: "X-2Y0"

// ASM-DAG: [X2Y0, RED]
// ASM-DAG: [X-2Y0, RED]
