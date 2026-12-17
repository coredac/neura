#pragma once

#include "llvm/ADT/StringRef.h"

namespace mlir {
namespace neura {

namespace attr {

// Attribute Keys

// Specifies the dataflow representation mode, as opposed to control-flow.
constexpr llvm::StringLiteral kDataflowMode = "dataflow_mode";

// Specifies the mapping strategy mode, can be either 'spatial-only' or
// 'spatial-temporal'.
constexpr llvm::StringLiteral kMappingMode = "mapping_mode";

constexpr llvm::StringLiteral kMappingStrategy = "mapping_strategy";
constexpr llvm::StringLiteral kBacktrackConfig = "backtrack_config";

// Keys for the template mapping input constraints.
constexpr llvm::StringLiteral kPlacement = "placement";
constexpr llvm::StringLiteral kX = "x";
constexpr llvm::StringLiteral kY = "y";

// Identification & Results.
constexpr llvm::StringLiteral kDfgId = "dfg_id";
constexpr llvm::StringLiteral kMappingInfo = "mapping_info";
// Describes how the arrays of a kernel wider than one function unit are
// divided into shards.
constexpr llvm::StringLiteral kShardInfo = "shard_info";
constexpr llvm::StringLiteral kNumShards = "num_shards";
constexpr llvm::StringLiteral kElementsPerShard = "elements_per_shard";
constexpr llvm::StringLiteral kVectorLanes = "vector_lanes";
constexpr llvm::StringLiteral kShardedArgs = "sharded_args";
constexpr llvm::StringLiteral kXTiles = "x_tiles";
constexpr llvm::StringLiteral kYTiles = "y_tiles";
constexpr llvm::StringLiteral kCompiledII = "compiled_ii";
constexpr llvm::StringLiteral kRecMII = "rec_mii";
constexpr llvm::StringLiteral kResMII = "res_mii";

// Values & Constants Keys.
constexpr llvm::StringLiteral kValue = "value";
constexpr llvm::StringLiteral kConstantValue = "constant_value";
constexpr llvm::StringLiteral kRhsValue = "rhs_value";
constexpr llvm::StringLiteral kLhsValue = "lhs_value";

// Attribute Values & Constants
namespace val {
// Strategy & Mode
constexpr llvm::StringLiteral kSpatialOnly = "spatial-only";
constexpr llvm::StringLiteral kSpatialTemporal = "spatial-temporal";
constexpr llvm::StringLiteral kTemplate = "template";
constexpr llvm::StringLiteral kHeuristic = "heuristic";
constexpr llvm::StringLiteral kCustomized = "customized";
constexpr llvm::StringLiteral kSimple = "simple";
constexpr llvm::StringLiteral kGreedy = "greedy";
constexpr llvm::StringLiteral kExhaustive = "exhaustive";

// Identifiers
constexpr llvm::StringLiteral kModeSteering = "steering";
constexpr llvm::StringLiteral kModePredicate = "predicate";

// Operation Logic
constexpr llvm::StringLiteral kOpFused = "fused_op";
constexpr llvm::StringLiteral kNeuraFusedOp = "neura.fused_op";

// Relations of a neura.fcmp comparison type, held in the cmpType attribute.
constexpr llvm::StringLiteral kCmpEq = "eq";
constexpr llvm::StringLiteral kCmpNe = "ne";
constexpr llvm::StringLiteral kCmpLt = "lt";
constexpr llvm::StringLiteral kCmpLe = "le";
constexpr llvm::StringLiteral kCmpGt = "gt";
constexpr llvm::StringLiteral kCmpGe = "ge";

// Prefixes of a neura.fcmp comparison type. With a NaN operand, an ordered
// comparison is false and an unordered one is true.
constexpr llvm::StringLiteral kFCmpOrderedPrefix = "o";
constexpr llvm::StringLiteral kFCmpUnorderedPrefix = "u";

// Comparison types of neura.fcmp that only test whether an operand is NaN.
constexpr llvm::StringLiteral kFCmpOrd = "ord";
constexpr llvm::StringLiteral kFCmpUno = "uno";

// Ordered less-than and greater-than comparison types of neura.fcmp.
constexpr llvm::StringLiteral kFCmpOlt = "olt";
constexpr llvm::StringLiteral kFCmpOgt = "ogt";

} // namespace val

} // namespace attr
} // namespace neura
} // namespace mlir