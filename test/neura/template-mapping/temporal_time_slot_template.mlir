// RUN: mlir-neura-opt %s \
// RUN:   --insert-data-mov \
// RUN:   --map-to-accelerator="mapping-strategy=template mapping-mode=spatial-temporal" \
// RUN:   -o %t-mapping.mlir
// RUN: FileCheck %s --input-file=%t-mapping.mlir --check-prefix=MAPPING

// RUN: mkdir -p %t.dir
// RUN: cd %t.dir && mlir-neura-opt %s \
// RUN:   --insert-data-mov \
// RUN:   --map-to-accelerator="mapping-strategy=template mapping-mode=spatial-temporal" \
// RUN:   --generate-code -o %t-codegen.mlir
// RUN: FileCheck %s --input-file=%t.dir/tmp-generated-instructions.asm --check-prefix=ASM

// Two constants time-multiplexed onto the same PE(0,0) via explicit modulo-II
// time_slot (slot 0 and slot 1), feeding an add on adjacent PE(1,0) at slot 1.
module {
  func.func @temporal_time_slot_add() {
    neura.kernel attributes {accelerator = "neura"} {
      %lhs = "neura.constant"() <{value = 1 : i32}> {placement = {x = 0 : i32, y = 0 : i32, time_slot = 0 : i32}} : () -> !neura.data<i32, i1>

      %rhs = "neura.constant"() <{value = 2 : i32}> {placement = {x = 0 : i32, y = 0 : i32, time_slot = 1 : i32}} : () -> !neura.data<i32, i1>

      %result = "neura.add"(%lhs, %rhs) {placement = {x = 1 : i32, y = 0 : i32, time_slot = 1 : i32}} : (!neura.data<i32, i1>, !neura.data<i32, i1>) -> !neura.data<i32, i1>

      neura.yield
    }
    return
  }
}

// MAPPING: neura.kernel attributes {accelerator = "neura", mapping_info = {compiled_ii = 2 : i32, mapping_mode = "spatial-temporal", mapping_strategy = "template"
// MAPPING: "neura.constant"() <{value = 1 : i32}> {{{.*}}index_per_ii = 0 : i32,{{.*}}resource = "tile",{{.*}}x = 0 : i32, y = 0 : i32
// MAPPING: "neura.constant"() <{value = 2 : i32}> {{{.*}}index_per_ii = 1 : i32,{{.*}}resource = "tile",{{.*}}x = 0 : i32, y = 0 : i32
// MAPPING: "neura.add"({{.*}}) {{{.*}}index_per_ii = 1 : i32,{{.*}}resource = "tile",{{.*}}x = 1 : i32, y = 0 : i32

// ASM: # Compiled II: 2
// ASM: PE(0,0):
// ASM: CONSTANT, [#1]
// ASM: CONSTANT, [#2]
// ASM: PE(1,0):
// ASM: ADD,
