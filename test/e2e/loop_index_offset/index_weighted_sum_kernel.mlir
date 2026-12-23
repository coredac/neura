// Compiles a kernel vectorized by 8 whose loop index gets a per-CGRA offset.
// The offset reaches the YAML under its name, once for the address and once
// for the vector <i, ..., i+7>, whose start and step are vector constants.
// RUN: clang++ -S -emit-llvm -O3 -fno-unroll-loops -mllvm -force-vector-width=8 -o %t-kernel-full.ll %S/index_weighted_sum_kernel.cpp
// RUN: llvm-extract --rfunc=".*kernel.*" %t-kernel-full.ll -o %t-kernel-only.ll
// RUN: mlir-translate --import-llvm %t-kernel-only.ll -o %t-kernel.mlir

// RUN: mlir-neura-opt %t-kernel.mlir \
// RUN:   --assign-accelerator \
// RUN:   --lower-llvm-to-neura \
// RUN:   --promote-input-arg-to-const \
// RUN:   --add-loop-index-offset \
// RUN:   --fold-constant \
// RUN:   --canonicalize-return \
// RUN:   --canonicalize-live-in \
// RUN:   --leverage-predicated-value \
// RUN:   --transform-ctrl-to-data-flow \
// RUN:   --fold-constant \
// RUN:   --insert-data-mov \
// RUN:   --map-to-accelerator="mapping-strategy=heuristic" \
// RUN:   --architecture-spec=%S/../../arch_spec/architecture_with_global_reduce.yaml \
// RUN:   --generate-code -o %t-mapping.mlir
// RUN: FileCheck %s --input-file=tmp-generated-instructions.yaml --check-prefix=YAML
// RUN: FileCheck %s --input-file=tmp-generated-instructions.yaml --check-prefix=ADD
// RUN: FileCheck %s --input-file=tmp-generated-instructions.yaml --check-prefix=VADD

// YAML:     sw_vectorization_factor: 8
// YAML-DAG: operand: "#[0, 0, 0, 0, 0, 0, 0, 0]"
// YAML-DAG: operand: "#[0, 1, 2, 3, 4, 5, 6, 7]"
// YAML-DAG: operand: "#[8, 8, 8, 8, 8, 8, 8, 8]"

// ADD:      opcode: "ADD"
// ADD:      operand: "index_offset"

// VADD:     opcode: "VADD"
// VADD:     operand: "index_offset"
