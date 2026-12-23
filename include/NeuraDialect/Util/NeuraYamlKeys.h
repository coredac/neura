#pragma once

#include "llvm/ADT/StringRef.h"

namespace mlir {
namespace neura {
namespace yamlkeys {

constexpr llvm::StringLiteral kArchitecture = "architecture";
constexpr llvm::StringLiteral kMultiCgraDefaults = "multi_cgra_defaults";
constexpr llvm::StringLiteral kPerCgraDefaults = "per_cgra_defaults";
constexpr llvm::StringLiteral kTileDefaults = "tile_defaults";
constexpr llvm::StringLiteral kTileOverrides = "tile_overrides";
constexpr llvm::StringLiteral kLinkDefaults = "link_defaults";
constexpr llvm::StringLiteral kLinkOverrides = "link_overrides";
constexpr llvm::StringLiteral kFuTypes = "fu_types";
constexpr llvm::StringLiteral kNumRegisters = "num_registers";
constexpr llvm::StringLiteral kLatency = "latency";
constexpr llvm::StringLiteral kBandwidth = "bandwidth";
constexpr llvm::StringLiteral kExistence = "existence";
constexpr llvm::StringLiteral kRows = "rows";
constexpr llvm::StringLiteral kColumns = "columns";
constexpr llvm::StringLiteral kBaseTopology = "base_topology";
constexpr llvm::StringLiteral kCtrlMemItems = "ctrl_mem_items";
constexpr llvm::StringLiteral kGlobalReduceEntries = "global_reduce_entries";
constexpr llvm::StringLiteral kMaxPortsPerTile = "max_ports_per_tile";
constexpr llvm::StringLiteral kTileX = "tile_x";
constexpr llvm::StringLiteral kTileY = "tile_y";
constexpr llvm::StringLiteral kCgraX = "cgra_x";
constexpr llvm::StringLiteral kCgraY = "cgra_y";
constexpr llvm::StringLiteral kSrcTileX = "src_tile_x";
constexpr llvm::StringLiteral kSrcTileY = "src_tile_y";
constexpr llvm::StringLiteral kDstTileX = "dst_tile_x";
constexpr llvm::StringLiteral kDstTileY = "dst_tile_y";
constexpr llvm::StringLiteral kMesh = "mesh";
constexpr llvm::StringLiteral kKingMesh = "king_mesh";
constexpr llvm::StringLiteral kKingMeshAlt = "king mesh";
constexpr llvm::StringLiteral kRing = "ring";

// Keys of the instruction and DFG YAML that generate-code writes. rows,
// columns, tile_x and tile_y reuse the keys above.
constexpr llvm::StringLiteral kArrayConfig = "array_config";
constexpr llvm::StringLiteral kCompiledII = "compiled_ii";
constexpr llvm::StringLiteral kSwVectorizationFactor =
    "sw_vectorization_factor";
constexpr llvm::StringLiteral kCores = "cores";
constexpr llvm::StringLiteral kColumn = "column";
constexpr llvm::StringLiteral kRow = "row";
constexpr llvm::StringLiteral kCoreId = "core_id";
constexpr llvm::StringLiteral kEntries = "entries";
constexpr llvm::StringLiteral kEntryId = "entry_id";
constexpr llvm::StringLiteral kInstructions = "instructions";
constexpr llvm::StringLiteral kIndexPerII = "index_per_ii";
constexpr llvm::StringLiteral kOperations = "operations";
constexpr llvm::StringLiteral kOpcode = "opcode";
constexpr llvm::StringLiteral kId = "id";
constexpr llvm::StringLiteral kReduceId = "reduce_id";
constexpr llvm::StringLiteral kTimeStep = "time_step";
constexpr llvm::StringLiteral kInvalidIterations = "invalid_iterations";
constexpr llvm::StringLiteral kStride = "stride";
constexpr llvm::StringLiteral kSrcOperands = "src_operands";
constexpr llvm::StringLiteral kDstOperands = "dst_operands";
constexpr llvm::StringLiteral kOperand = "operand";
constexpr llvm::StringLiteral kColor = "color";
constexpr llvm::StringLiteral kAccess = "access";
constexpr llvm::StringLiteral kOffsets = "offsets";
constexpr llvm::StringLiteral kNodes = "nodes";
constexpr llvm::StringLiteral kEdges = "edges";
constexpr llvm::StringLiteral kFrom = "from";
constexpr llvm::StringLiteral kTo = "to";

} // namespace yamlkeys
} // namespace neura
} // namespace mlir
