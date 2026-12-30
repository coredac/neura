#include <iterator>
#include <stdlib.h>

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "NeuraDialect/NeuraAttributes.h"
#include "NeuraDialect/NeuraDialect.h"
#include "NeuraDialect/NeuraOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/FileUtilities.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

// Predicated data structure that stores scalar/vector values and related
// metadata.
struct PredicatedData {
  /* Scalar floating-point value (valid when is_vector is false). */
  float value;
  /* Validity flag: true means the value is valid, false means it should be
   * ignored. */
  bool predicate;
  /* Indicates if it's a vector: true for vector, false for scalar. */
  bool is_vector;
  /* Vector data (valid when is_vector is true). */
  std::vector<float> vector_data;
  /* Reserve flag (may be used for memory reservation or temporary storage
   * marking). */
  bool is_reserve;
  /* Update flag (indicates whether the data has been modified). */
  bool is_updated;

  /**
   * @brief Constructs a new PredicatedData object with default values.
   *
   * Initializes all member variables to their default states: scalar value
   * 0.0f, valid predicate, scalar type, empty vector data, and flags set to
   * false.
   */
  PredicatedData()
      : value{0.0f}, predicate{true}, is_vector{false}, vector_data{},
        is_reserve{false}, is_updated{false} {}

  /**
   * @brief Compares this PredicatedData instance with another to check for
   * updates.
   *
   * Determines whether any part of the current PredicatedData differs from
   * another instance. Compares scalar values, predicate flags, vector flags,
   * and vector contents (if applicable). Useful in dataflow analysis to
   * determine if a value change should trigger downstream updates.
   *
   * @param other   The PredicatedData instance to compare against.
   * @return bool   True if any field differs (indicating an update); false if
   * all fields are equal.
   */
  bool isUpdatedComparedTo(const PredicatedData &other) const;
};

bool PredicatedData::isUpdatedComparedTo(const PredicatedData &other) const {
  if (value != other.value) {
    return true;
  }
  if (predicate != other.predicate) {
    return true;
  }
  if (is_vector != other.is_vector) {
    return true;
  }
  if (is_vector && vector_data != other.vector_data) {
    return true;
  }
  return false;
}

// Row-major contents of one memref-typed kernel input. Every kernel
// invocation allocates its own buffers, so stores are not visible to later
// kernels.
using MemoryBuffer = std::vector<int64_t>;

// Defined after executeOperation, which it depends on.
bool runKernel(neura::KernelOp kernel,
               llvm::DenseMap<Value, PredicatedData> &outer_value_map);

// State of the neura.kernel being executed, set by runKernel for the
// duration of the kernel (like the verbose/dataflow mode flags below).
// Buffers are keyed by the kernel's block arguments.
static llvm::DenseMap<Value, MemoryBuffer> *current_kernel_memory_map = nullptr;
// The k-th firing of a configured load/store uses constants[k].
static llvm::DenseMap<Operation *, int> current_op_firing_count;
// The kernel itself: runKernel rejects a nested kernel, and handleMacOp
// reads its kernel_metadata.template.stationary.
static neura::KernelOp current_kernel = nullptr;

// --memory-in: initial contents of kernel memref inputs, keyed by kernel input
// index. Inputs without an entry start as zeros.
static std::map<unsigned, std::vector<int64_t>> memory_in_values;
static bool has_memory_in = false;
// --memory-out: file that receives the final kernel memory as JSON.
static std::string memory_out_path;
static int executed_kernel_count = 0;

/**
 * @brief Structure that holds operation handling results and control flow
 * information.
 */
struct OperationHandleResult {
  /* Indicates if the operation was processed successfully. */
  bool success;
  /* Indicates if execution should terminate (e.g., after return operations).
   */
  bool is_terminated;
  /* Indicates if the operation is a branch (requires special index handling).
   */
  bool is_branch;
};

/**
 * @brief Checks if an operation may write memory, so that its effect is
 * still visible after execution ends. A neura.kernel writes memory through
 * the stores in its body.
 *
 * @param op The operation to check
 * @return true if the operation may write memory; false otherwise
 */
static bool mayWriteMemory(Operation *op) {
  return isa<neura::StoreOp, neura::StoreIndexedOp, neura::MemsetOp,
             neura::KernelOp>(op);
}

/**
 * @brief Structure that represents the dependency graph of operations.
 */
struct DependencyGraph {
  // Tracks the number of pending producer operations that each consumer
  // operation is waiting for.
  llvm::DenseMap<Operation *, int> consumer_pending_producers;
  // Records operations that have been executed.
  llvm::DenseSet<Operation *> executed_ops;
  // Stores the initial dependency counts for resetting purposes.
  llvm::DenseMap<Operation *, int> initial_dependency_counts;
  // Maps each operation that may write memory to the returns that wait for
  // it. These dependencies are not SSA uses.
  llvm::DenseMap<Operation *, llvm::SmallVector<Operation *, 1>>
      waiting_returns;

  /**
   * @brief Builds a dependency graph for operations, calculating the initial
   * count of producer operations that each consumer operation depends on.
   * This count represents how many preceding producer operations within the
   * same sequence the current consumer operation relies on. A return also
   * depends on every operation in the sequence that may write memory.
   *
   * @param op_sequence The sequence of operations for which to build the
   * dependency graph.
   */
  void build(const std::vector<Operation *> &op_sequence);

  /**
   * @brief Determines if an operation can be executed based on its count of
   * pending producers. An operation is executable when it has zero pending
   * producers (all dependencies have been satisfied) and it hasn't been
   * executed yet.
   *
   * @param op The operation to check for execution eligibility.
   * @return true if the operation can be executed; false otherwise.
   */
  bool canExecute(Operation *op);

  /**
   * @brief Updates the dependency graph after an operation has been executed.
   * This involves marking the operation as executed and decrementing the
   * pending producer count for all consumer operations that depend on it.
   *
   * @param executed_op The operation that has been executed (acts as a
   * producer).
   */
  void updateAfterExecution(Operation *executed_op);

  /**
   * @brief Retrieves a list of operations that are ready to be executed,
   * meaning they have no pending producers and have not yet been executed.
   *
   * @return A vector of operations that can be executed.
   */
  std::vector<Operation *> getReadyToExecuteOperations();

  /**
   * @brief Retrieves a list of operations that depend on a specific
   * operation.
   *
   * @param op The operation to check for dependents.
   * @return A vector of operations that depend on the specified operation.
   */
  std::vector<Operation *> getReadyToExecuteConsumerOperations(Operation *op);

  /**
   * @brief Resets the dependency graph for the next iteration of execution.
   */
  void resetForNextIteration();

  /**
   * @brief Checks if there are any unexecuted operations in the graph.
   *
   * @return true if there are unexecuted operations; false otherwise.
   */
  bool hasUnexecutedOperations();
};

void DependencyGraph::build(const std::vector<Operation *> &op_sequence) {
  llvm::SmallVector<Operation *> memory_writers;
  for (Operation *op : op_sequence) {
    if (mayWriteMemory(op)) {
      memory_writers.push_back(op);
    }
  }

  for (Operation *consumer_op : op_sequence) {
    int required_producers = 0;
    // Counts how many producer operations this consumer depends on.
    for (Value operand : consumer_op->getOperands()) {
      if (Operation *producer_op = operand.getDefiningOp()) {
        // Counts only producers within the same operation sequence.
        if (std::find(op_sequence.begin(), op_sequence.end(), producer_op) !=
            op_sequence.end()) {
          required_producers++;
        }
      }
    }
    // A return ends dataflow execution as soon as it fires, so it waits for
    // every operation that may write memory, or that write would be lost.
    // The order of the operations in the block does not matter here.
    if (isa<func::ReturnOp, neura::ReturnOp>(consumer_op)) {
      for (Operation *writer : memory_writers) {
        required_producers++;
        waiting_returns[writer].push_back(consumer_op);
      }
    }
    consumer_pending_producers[consumer_op] = required_producers;
    initial_dependency_counts[consumer_op] = required_producers;
  }
}

bool DependencyGraph::canExecute(Operation *op) {
  auto it = consumer_pending_producers.find(op);
  // Operation is executable if:
  // 1. It exists in the dependency graph.
  // 2. It has no pending producers (all dependencies satisfied).
  return it != consumer_pending_producers.end() && it->second == 0;
}

void DependencyGraph::updateAfterExecution(Operation *executed_op) {
  // Marks the completed operation as executed (it acts as a producer).
  executed_ops.insert(executed_op);

  // Updates all consumer operations that depend on this producer.
  for (Value result : executed_op->getResults()) {
    for (Operation *consumer_op : result.getUsers()) {
      auto it = consumer_pending_producers.find(consumer_op);
      // Decrements pending producer count for valid consumers.
      if (it != consumer_pending_producers.end() && it->second > 0) {
        it->second--;
      }
    }
  }

  // Updates the returns that wait for this operation to write memory.
  for (Operation *return_op : waiting_returns.lookup(executed_op)) {
    auto it = consumer_pending_producers.find(return_op);
    if (it != consumer_pending_producers.end() && it->second > 0) {
      it->second--;
    }
  }
}

std::vector<Operation *> DependencyGraph::getReadyToExecuteOperations() {
  std::vector<Operation *> executable_ops;
  for (const auto &entry : this->consumer_pending_producers) {
    if (entry.second == 0 && !this->executed_ops.count(entry.first)) {
      executable_ops.push_back(entry.first);
    }
  }
  return executable_ops;
}

std::vector<Operation *>
DependencyGraph::getReadyToExecuteConsumerOperations(Operation *op) {
  std::vector<Operation *> dependent_ops;
  for (Value result : op->getResults()) {
    for (Operation *user : result.getUsers()) {
      if (this->consumer_pending_producers.count(user) &&
          !this->executed_ops.count(user)) {
        dependent_ops.push_back(user);
      }
    }
  }

  if (neura::CtrlMovOp ctrl_mov_op = dyn_cast<neura::CtrlMovOp>(op)) {
    Value target = ctrl_mov_op.getTarget();
    for (Operation *user : target.getUsers()) {
      if (user != ctrl_mov_op && this->consumer_pending_producers.count(user) &&
          !this->executed_ops.count(user)) {
        dependent_ops.push_back(user);
      }
    }
  }

  for (Operation *return_op : waiting_returns.lookup(op)) {
    if (this->consumer_pending_producers.count(return_op) &&
        !this->executed_ops.count(return_op)) {
      dependent_ops.push_back(return_op);
    }
  }

  return dependent_ops;
}

void DependencyGraph::resetForNextIteration() {
  this->executed_ops.clear();
  for (const auto &entry : initial_dependency_counts) {
    consumer_pending_producers[entry.first] = entry.second;
  }
}

bool DependencyGraph::hasUnexecutedOperations() {
  return this->executed_ops.size() < this->consumer_pending_producers.size();
}

static llvm::SmallVector<Operation *, 16>
    pending_operation_queue; /* List of operations to execute in current
                                iteration. */
static llvm::DenseMap<Operation *, bool>
    is_operation_enqueued; /* Marks whether an operation is already in
                              pending_operation_queue. */

static bool verbose = false;  /* Verbose logging mode switch: outputs debug
                                 information when true. */
static bool dataflow = false; /* Dataflow analysis mode switch: enables
                                 dataflow-related analysis logic when true. */

inline void setDataflowMode(bool v) { dataflow = v; }

inline bool isDataflowMode() { return dataflow; }

inline void setVerboseMode(bool v) { verbose = v; }

inline bool isVerboseMode() { return verbose; }

/**
 * @brief Handles the execution of an arithmetic constant operation
 * (arith.constant) by parsing its value and storing it in the value map.
 *
 * This function processes MLIR's arith.constant operations, which represent
 * constant values. It extracts the constant value from the operation's
 * attribute, converts it to a floating-point representation (supporting
 * floats, integers, and booleans), and stores it in the value map with a
 * predicate set to true (since constants are always valid). Unsupported
 * constant types result in an error.
 *
 * @param op                             The arith.constant operation to
 * handle
 * @param value_to_predicated_data_map   Reference to the map where the parsed
 * constant value will be stored, keyed by the operation's result value
 * @return bool                          True if the constant is successfully
 * parsed and stored; false if the constant type is unsupported
 */
bool handleArithConstantOp(
    mlir::arith::ConstantOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  auto attr = op.getValue();
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing arith.constant:\n";
  }

  PredicatedData val;

  // Handles floating-point constants (convert to double-precision float).
  if (auto float_attr = llvm::dyn_cast<mlir::FloatAttr>(attr)) {
    val.value = float_attr.getValueAsDouble();
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  └─ Parsed float constant : "
                   << llvm::format("%.6f", val.value) << "\n";
    }
  }
  // Handles integer constants (including booleans, which are 1-bit integers).
  else if (auto int_attr = llvm::dyn_cast<mlir::IntegerAttr>(attr)) {
    if (int_attr.getType().isInteger(1)) {
      val.value = int_attr.getInt() != 0 ? 1.0f : 0.0f;
      if (isVerboseMode()) {
        llvm::outs() << "[neura-interpreter]  └─ Parsed boolean constant : "
                     << (val.value ? "true" : "false") << "\n";
      }
    } else {
      val.value = static_cast<float>(int_attr.getInt());
      if (isVerboseMode()) {
        llvm::outs() << "[neura-interpreter]  └─ Parsed integer constant : "
                     << llvm::format("%.6f", val.value) << "\n";
      }
    }
  }
  // Handles unsupported constant types.
  else {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ Unsupported constant type in "
                      "arith.constant\n";
    }
    return false;
  }

  assert(value_to_predicated_data_map.count(op.getResult()) == 0 &&
         "Duplicate constant result?");
  value_to_predicated_data_map[op.getResult()] = val;
  return true;
}

/**
 * @brief Handles the execution of a Neura constant operation (neura.constant)
 * by parsing its value (scalar or vector) and storing it in the value map.
 *
 * This function processes Neura's custom constant operations, which can
 * represent floating-point scalars, integer scalars, or floating-point
 * vectors. It extracts the constant value from the operation's attribute,
 * converts it to the appropriate format, and stores it in the value map. The
 * predicate for the constant can be explicitly set via an attribute
 * (defaulting to true if not specified). Unsupported types or vector element
 * types result in an error.
 *
 * @param op                             The neura.constant operation to
 * handle
 * @param value_to_predicated_data_map   Reference to the map where the parsed
 * constant value will be stored, keyed by the operation's result value
 * @return bool                          True if the constant is successfully
 * parsed and stored; false if the constant type or vector element type is
 * unsupported
 */
bool handleNeuraConstantOp(
    neura::ConstantOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  auto attr = op.getValue();

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.constant:\n";
  }
  // Handles floating-point scalar constants.
  if (auto float_attr = llvm::dyn_cast<mlir::FloatAttr>(attr)) {
    PredicatedData val;
    val.value = float_attr.getValueAsDouble();
    val.predicate = true;
    val.is_vector = false;

    if (auto pred_attr = op->getAttrOfType<BoolAttr>("predicate")) {
      val.predicate = pred_attr.getValue();
    }

    assert(value_to_predicated_data_map.count(op.getResult()) == 0 &&
           "Duplicate constant result?");
    value_to_predicated_data_map[op.getResult()] = val;
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  └─ Constant  : value = "
                   << val.value << " [pred = " << val.predicate << "]\n";
    }
  }
  // Handles integer scalar constants.
  else if (auto int_attr = llvm::dyn_cast<mlir::IntegerAttr>(attr)) {
    PredicatedData val;
    val.value = static_cast<float>(int_attr.getInt());
    val.predicate = true;
    val.is_vector = false;

    if (auto pred_attr = op->getAttrOfType<BoolAttr>("predicate")) {
      val.predicate = pred_attr.getValue();
    }

    assert(value_to_predicated_data_map.count(op.getResult()) == 0 &&
           "Duplicate constant result?");
    value_to_predicated_data_map[op.getResult()] = val;
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  └─ Constant  : value = "
                   << val.value << " [pred = " << val.predicate << "]\n";
    }
  }
  // Handles vector constants (dense element attributes).
  else if (auto dense_attr = llvm::dyn_cast<mlir::DenseElementsAttr>(attr)) {
    if (!dense_attr.getElementType().isF32()) {
      if (isVerboseMode()) {
        llvm::errs() << "[neura-interpreter]  └─ Unsupported vector element "
                        "type in neura.constant\n";
      }
      return false;
    }

    PredicatedData val;
    val.is_vector = true;
    val.predicate = true;

    size_t vector_size = dense_attr.getNumElements();
    val.vector_data.resize(vector_size);

    auto float_values = dense_attr.getValues<float>();
    std::copy(float_values.begin(), float_values.end(),
              val.vector_data.begin());

    if (auto pred_attr = op->getAttrOfType<BoolAttr>("predicate")) {
      val.predicate = pred_attr.getValue();
    }

    assert(value_to_predicated_data_map.count(op.getResult()) == 0 &&
           "Duplicate constant result?");
    value_to_predicated_data_map[op.getResult()] = val;

    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  ├─ Constant  : pred = "
                   << val.predicate << "]\n";
      llvm::outs() << "[neura-interpreter]  └─ Parsed vector constant of size: "
                   << vector_size << "\n";
    }
  }
  // Handles unsupported constant types.
  else {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ Unsupported constant type in "
                      "neura.constant\n";
    }
    return false;
  }
  return true;
}

/**
 * @brief Handles the execution of an arithmetic constant operation
 * (arith.constant) by parsing its value and storing it in the value map.
 *
 * This function processes MLIR's arith.constant operations, which represent
 * constant values. It extracts the constant value from the operation's
 * attribute, converts it to a floating-point representation (supporting
 * floats, integers, and booleans), and stores it in the value map with a
 * predicate set to true (since constants are always valid). Unsupported
 * constant types result in an error.
 *
 * @param op                             The arith.constant operation to
 * handle
 * @param value_to_predicated_data_map   Reference to the map where the parsed
 * constant value will be stored, keyed by the operation's result value
 * @return bool                          True if the constant is successfully
 * parsed and stored; false if the constant type is unsupported
 */
/**
 * @brief Resolves the LHS/RHS operands for a binary op that supports both
 * the pre-mapping two-operand form and the post-mapping single-operand form.
 *
 * After --map-to-accelerator, FoldConstantPass folds compile-time constant
 * operands into a rhs_value attribute, leaving a single SSA operand (the
 * LHS). This is the shape shared by every binary neura op whose $rhs field
 * is Optional<AnyType> in NeuraOps.td (e.g. AddOp, ICmpOp) — the mapper
 * always folds into the same slot, so one resolver covers all of them.
 *
 * @param op          The op being handled (must have 1-2 operands + optional
 * rhs_value attribute)
 * @param op_name     Name used in diagnostics, e.g. "neura.add"
 * @param lhs, rhs    Out params, populated on success
 * @return bool       True if operands were resolved; false (with a
 * diagnostic in verbose mode) if the op has zero operands or a single
 * operand without a rhs_value attribute
 */
bool resolveBinaryOperands(
    mlir::Operation *op, const char *op_name,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map,
    PredicatedData &lhs, PredicatedData &rhs) {
  if (op->getNumOperands() >= 2) {
    lhs = value_to_predicated_data_map[op->getOperand(0)];
    rhs = value_to_predicated_data_map[op->getOperand(1)];
    return true;
  }
  if (op->getNumOperands() == 1) {
    auto rhs_attr = op->getAttrOfType<mlir::IntegerAttr>("rhs_value");
    if (!rhs_attr) {
      if (isVerboseMode()) {
        llvm::errs() << "[neura-interpreter]  └─ " << op_name
                     << ": single-operand form requires rhs_value attribute\n";
      }
      return false;
    }
    lhs = value_to_predicated_data_map[op->getOperand(0)];
    rhs.value = static_cast<float>(rhs_attr.getInt());
    rhs.predicate = true; // compile-time constant is always valid
    rhs.is_vector = false;
    return true;
  }
  if (isVerboseMode()) {
    llvm::errs() << "[neura-interpreter]  └─ " << op_name << ": no operands\n";
  }
  return false;
}

bool handleAddOp(
    neura::AddOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.add:\n";
  }

  PredicatedData lhs, rhs;
  if (!resolveBinaryOperands(op, "neura.add", value_to_predicated_data_map, lhs,
                             rhs)) {
    return false;
  }

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Operands \n";
    llvm::outs() << "[neura-interpreter]  │  ├─ LHS  : value = " << lhs.value
                 << " [pred = " << lhs.predicate << "]\n";
    llvm::outs() << "[neura-interpreter]  │  └─ RHS  : value = " << rhs.value
                 << " [pred = " << rhs.predicate << "]\n";
  }

  int64_t lhs_int = static_cast<int64_t>(std::round(lhs.value));
  int64_t rhs_int = static_cast<int64_t>(std::round(rhs.value));
  bool final_predicate = lhs.predicate && rhs.predicate;

  if (op.getNumOperands() > 2) {
    auto pred = value_to_predicated_data_map[op.getOperand(2)];
    final_predicate = final_predicate && pred.predicate && (pred.value != 0.0f);
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  ├─ Execution Context\n";
      llvm::outs() << "[neura-interpreter]  │  └─ Pred : value = " << pred.value
                   << " [pred = " << pred.predicate << "]\n";
    }
  }

  int64_t sum = lhs_int + rhs_int;

  PredicatedData result;
  result.value = static_cast<float>(sum);
  result.predicate = final_predicate;
  result.is_vector = false;

  value_to_predicated_data_map[op.getResult()] = result;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  └─ Result  : value = " << result.value
                 << " [pred = " << result.predicate << "]\n";
  }

  return true;
}

/**
 * @brief Handles the execution of a Neura subtraction operation (neura.sub)
 * by computing the difference of integer operands.
 *
 * This function processes Neura's subtraction operations, which take 2-3
 * operands: two integer inputs (LHS and RHS) and an optional predicate
 * operand. It computes the difference of the integer values (LHS - RHS),
 * combines the predicates of all operands (including the optional predicate
 * if present), and stores the result in the value map. The operation requires
 * at least two operands; fewer will result in an error.
 *
 * @param op                             The neura.sub operation to handle
 * @param value_to_predicated_data_map   Reference to the map where the result
 *                                       will be stored, keyed by the
 * operation's result value
 * @return bool                          True if the subtraction is
 * successfully computed; false if there are fewer than 2 operands
 */
bool handleSubOp(
    neura::SubOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.sub:\n";
  }

  if (op.getNumOperands() < 2) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ neura.sub expects at least two "
                      "operands\n";
    }
    return false;
  }

  auto lhs = value_to_predicated_data_map[op.getOperand(0)];
  auto rhs = value_to_predicated_data_map[op.getOperand(1)];

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Operands \n";
    llvm::outs() << "[neura-interpreter]  │  ├─ LHS  : value = " << lhs.value
                 << " [pred = " << lhs.predicate << "]\n";
    llvm::outs() << "[neura-interpreter]  │  └─ RHS  : value = " << rhs.value
                 << " [pred = " << rhs.predicate << "]\n";
  }

  bool final_predicate = lhs.predicate && rhs.predicate;

  if (op.getNumOperands() > 2) {
    auto pred = value_to_predicated_data_map[op.getOperand(2)];
    final_predicate = final_predicate && pred.predicate && (pred.value != 0.0f);
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  ├─ Execution Context\n";
      llvm::outs() << "[neura-interpreter]  │  └─ Pred : value = " << pred.value
                   << " [pred = " << pred.predicate << "]\n";
    }
  }

  int64_t lhs_int = static_cast<int64_t>(std::round(lhs.value));
  int64_t rhs_int = static_cast<int64_t>(std::round(rhs.value));
  int64_t result_int = lhs_int - rhs_int;

  PredicatedData result;
  result.value = static_cast<float>(result_int);
  result.predicate = final_predicate;
  result.is_vector = false;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  └─ Result  : value = " << result.value
                 << " [pred = " << result.predicate << "]\n";
  }

  value_to_predicated_data_map[op.getResult()] = result;
  return true;
}

/**
 * @brief Handles the execution of a Neura floating-point addition operation
 *        (neura.fadd) by computing the sum of floating-point operands.
 *
 * This function processes Neura's floating-point addition operations, which
 * take 2-3 operands: two floating-point inputs (LHS and RHS) and an optional
 * predicate operand. It computes the sum of the floating-point values,
 * combines the predicates of all operands (including the optional predicate
 * if present), and stores the result in the value map. The operation requires
 * at least two operands; fewer will result in an error.
 *
 * @param op                             The neura.fadd operation to handle
 * @param value_to_predicated_data_map   Reference to the map where the result
 *                                       will be stored, keyed by the
 * operation's result value
 * @return bool                          True if the floating-point addition
 * is successfully computed; false if there are fewer than 2 operands
 */
bool handleFAddOp(
    neura::FAddOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.fadd:\n";
  }

  if (op.getNumOperands() < 2) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ neura.fadd expects at least two "
                      "operands\n";
    }
    return false;
  }

  auto lhs = value_to_predicated_data_map[op.getLhs()];
  auto rhs = value_to_predicated_data_map[op.getRhs()];
  bool final_predicate = lhs.predicate && rhs.predicate;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Operands \n";
    llvm::outs() << "[neura-interpreter]  │  ├─ LHS  : value = " << lhs.value
                 << " [pred = " << lhs.predicate << "]\n";
    llvm::outs() << "[neura-interpreter]  │  └─ RHS  : value = " << rhs.value
                 << " [pred = " << rhs.predicate << "]\n";
  }

  if (op.getNumOperands() > 2) {
    auto pred = value_to_predicated_data_map[op.getOperand(2)];
    final_predicate = final_predicate && pred.predicate && (pred.value != 0.0f);
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  ├─ Execution Context\n";
      llvm::outs() << "[neura-interpreter]  │  └─ Pred : value = " << pred.value
                   << " [pred = " << pred.predicate << "]\n";
    }
  }

  PredicatedData result;
  result.value = lhs.value + rhs.value;
  result.predicate = final_predicate;
  result.is_vector = false;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  └─ Result  : value = " << result.value
                 << " [pred = " << result.predicate << "]\n";
  }

  value_to_predicated_data_map[op.getResult()] = result;
  return true;
}

/**
 * @brief Handles the execution of a Neura floating-point subtraction
 * operation (neura.fsub) by computing the difference of floating-point
 * operands.
 *
 * This function processes Neura's floating-point subtraction operations,
 * which take 2-3 operands: two floating-point inputs (LHS and RHS) and an
 * optional predicate operand. It calculates the difference of the
 * floating-point values (LHS - RHS), combines the predicates of all operands
 * (including the optional predicate if present), and stores the result in the
 * value map. The operation requires at least two operands; fewer will result
 * in an error.
 *
 * @param op                             The neura.fsub operation to handle
 * @param value_to_predicated_data_map   Reference to the map where the result
 *                                       will be stored, keyed by the
 * operation's result value
 * @return bool                          True if the floating-point
 * subtraction is successfully computed; false if there are fewer than 2
 * operands
 */
bool handleFSubOp(
    neura::FSubOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.fsub:\n";
  }

  if (op.getNumOperands() < 2) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ neura.fsub expects at least two "
                      "operands\n";
    }
    return false;
  }

  auto lhs = value_to_predicated_data_map[op.getLhs()];
  auto rhs = value_to_predicated_data_map[op.getRhs()];
  bool final_predicate = lhs.predicate && rhs.predicate;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Operands \n";
    llvm::outs() << "[neura-interpreter]  │  ├─ LHS  : value = " << lhs.value
                 << " [pred = " << lhs.predicate << "]\n";
    llvm::outs() << "[neura-interpreter]  │  └─ RHS  : value = " << rhs.value
                 << " [pred = " << rhs.predicate << "]\n";
  }

  if (op.getNumOperands() > 2) {
    auto pred = value_to_predicated_data_map[op.getOperand(2)];
    final_predicate = final_predicate && pred.predicate && (pred.value != 0.0f);
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  ├─ Execution Context\n";
      llvm::outs() << "[neura-interpreter]  │  └─ Pred : value = " << pred.value
                   << " [pred = " << pred.predicate << "]\n";
    }
  }

  PredicatedData result;
  result.value = lhs.value - rhs.value;
  result.predicate = final_predicate;
  result.is_vector = false;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  └─ Result  : value = " << result.value
                 << " [pred = " << result.predicate << "]\n";
  }

  value_to_predicated_data_map[op.getResult()] = result;
  return true;
}

/**
 * @brief Handles the execution of a Neura floating-point multiplication
 * operation (neura.fmul) by computing the product of floating-point operands.
 *
 * This function processes Neura's floating-point multiplication operations,
 * which take 2-3 operands: two floating-point inputs (LHS and RHS) and an
 * optional predicate operand. It calculates the product of the floating-point
 * values (LHS * RHS), combines the predicates of all operands (including the
 * optional predicate if present), and stores the result in the value map. The
 * operation requires at least two operands; fewer will result in an error.
 *
 * @param op                             The neura.fmul operation to handle
 * @param value_to_predicated_data_map   Reference to the map where the result
 *                                       will be stored, keyed by the
 * operation's result value
 * @return bool                          True if the floating-point
 * multiplication is successfully computed; false if there are fewer than 2
 * operands
 */
bool handleFMulOp(
    neura::FMulOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.fmul:\n";
  }

  if (op.getNumOperands() < 2) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ neura.fmul expects at least two "
                      "operands\n";
    }
    return false;
  }

  auto lhs = value_to_predicated_data_map[op.getOperand(0)];
  auto rhs = value_to_predicated_data_map[op.getOperand(1)];

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Operands \n";
    llvm::outs() << "[neura-interpreter]  │  ├─ LHS  : value = " << lhs.value
                 << " [pred = " << lhs.predicate << "]\n";
    llvm::outs() << "[neura-interpreter]  │  └─ RHS  : value = " << rhs.value
                 << " [pred = " << rhs.predicate << "]\n";
  }

  bool final_predicate = lhs.predicate && rhs.predicate;

  if (op.getNumOperands() > 2) {
    auto pred = value_to_predicated_data_map[op.getOperand(2)];
    final_predicate = final_predicate && pred.predicate && (pred.value != 0.0f);
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  ├─ Execution Context\n";
      llvm::outs() << "[neura-interpreter]  │  └─ Pred : value = " << pred.value
                   << " [pred = " << pred.predicate << "]\n";
    }
  }

  float lhs_float = static_cast<float>(lhs.value);
  float rhs_float = static_cast<float>(rhs.value);
  float result_float = lhs_float * rhs_float;

  PredicatedData result;
  result.value = result_float;
  result.predicate = final_predicate;
  result.is_vector = false;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  └─ Result  : value = " << result.value
                 << " [pred = " << result.predicate << "]\n";
  }

  value_to_predicated_data_map[op.getResult()] = result;
  return true;
}

/**
 * @brief Handles the execution of a Neura floating-point division operation
 *        (neura.fdiv) by computing the quotient of floating-point operands.
 *
 * This function processes Neura's floating-point division operations, which
 * take 2-3 operands: two floating-point inputs (dividend/LHS and divisor/RHS)
 * and an optional predicate operand. It calculates the quotient of the
 * floating-point values (LHS / RHS), handles division by zero by returning
 * NaN, combines the predicates of all operands (including the optional
 * predicate if present), and stores the result in the value map. The
 * operation requires at least two operands; fewer will result in an error.
 *
 * @param op                             The neura.fdiv operation to handle
 * @param value_to_predicated_data_map   Reference to the map where the result
 *                                       will be stored, keyed by the
 * operation's result value
 * @return bool                          True if the floating-point division
 * is successfully computed; false if there are fewer than 2 operands
 */
bool handleFDivOp(
    neura::FDivOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.fdiv:\n";
  }

  if (op.getNumOperands() < 2) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ neura.fdiv expects at least two "
                      "operands\n";
    }
    return false;
  }

  auto lhs = value_to_predicated_data_map[op.getOperand(0)];
  auto rhs = value_to_predicated_data_map[op.getOperand(1)];

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Operands \n";
    llvm::outs() << "[neura-interpreter]  │  ├─ LHS  : value = " << lhs.value
                 << " [pred = " << lhs.predicate << "]\n";
    llvm::outs() << "[neura-interpreter]  │  └─ RHS  : value = " << rhs.value
                 << " [pred = " << rhs.predicate << "]\n";
  }

  bool final_predicate = lhs.predicate && rhs.predicate;

  if (op.getNumOperands() > 2) {
    auto pred = value_to_predicated_data_map[op.getOperand(2)];
    final_predicate = final_predicate && pred.predicate && (pred.value != 0.0f);
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  ├─ Execution Context\n";
      llvm::outs() << "[neura-interpreter]  │  └─ Pred : value = " << pred.value
                   << " [pred = " << pred.predicate << "]\n";
    }
  }

  float result_float = 0.0f;
  float rhs_float = static_cast<float>(rhs.value);

  if (rhs_float == 0.0f) {
    // Returns quiet NaN for division by zero to avoid runtime errors.
    result_float = std::numeric_limits<float>::quiet_NaN();
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  ├─ Warning: Division by zero, "
                      "result is NaN\n";
    }
  } else {
    float lhs_float = static_cast<float>(lhs.value);
    result_float = lhs_float / rhs_float;
  }

  PredicatedData result;
  result.value = result_float;
  result.predicate = final_predicate;
  result.is_vector = false;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  └─ Result  : value = " << result.value
                 << " [pred = " << result.predicate << "]\n";
  }

  value_to_predicated_data_map[op.getResult()] = result;
  return true;
}

/**
 * @brief Handles the execution of a Neura floating-point maximum operation
 *        (neura.fmax) by computing the maximum of floating-point operands.
 *
 * This function processes Neura's floating-point maximum operations, which
 * take 2-3 operands: two floating-point inputs (LHS and RHS) and an optional
 * predicate operand. It calculates the maximum of the floating-point values
 * (max(LHS, RHS)), combines the predicates of all operands (including the
 * optional predicate if present), and stores the result in the value map. The
 * operation requires at least two operands; fewer will result in an error.
 *
 * @param op                             The neura.fmax operation to handle
 * @param value_to_predicated_data_map   Reference to the map where the result
 *                                       will be stored, keyed by the
 * operation's result value
 * @return bool                          True if the floating-point maximum
 * is successfully computed; false if there are fewer than 2 operands
 */
bool handleFMaxOp(
    neura::FMaxOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.fmax:\n";
  }

  if (op.getNumOperands() < 2) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ neura.fmax expects at least two "
                      "operands\n";
    }
    return false;
  }

  auto lhs = value_to_predicated_data_map[op.getOperand(0)];
  auto rhs = value_to_predicated_data_map[op.getOperand(1)];

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Operands \n";
    llvm::outs() << "[neura-interpreter]  │  ├─ LHS  : value = " << lhs.value
                 << " [pred = " << lhs.predicate << "]\n";
    llvm::outs() << "[neura-interpreter]  │  └─ RHS  : value = " << rhs.value
                 << " [pred = " << rhs.predicate << "]\n";
  }

  bool final_predicate = lhs.predicate && rhs.predicate;

  if (op.getNumOperands() > 2) {
    auto pred = value_to_predicated_data_map[op.getOperand(2)];
    final_predicate = final_predicate && pred.predicate && (pred.value != 0.0f);
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  ├─ Execution Context\n";
      llvm::outs() << "[neura-interpreter]  │  └─ Pred : value = " << pred.value
                   << " [pred = " << pred.predicate << "]\n";
    }
  }

  float lhs_float = static_cast<float>(lhs.value);
  float rhs_float = static_cast<float>(rhs.value);

  // Get NaN semantic attribute (default is "maxnum")
  std::string nan_semantic = op.getNanSemantic().str();
  float result_float;

  if (nan_semantic == "maxnum") {
    // maxnum semantic: return non-NaN value when one operand is NaN
    if (std::isnan(lhs_float) && !std::isnan(rhs_float)) {
      result_float = rhs_float;
    } else if (std::isnan(rhs_float) && !std::isnan(lhs_float)) {
      result_float = lhs_float;
    } else {
      result_float = std::max(lhs_float, rhs_float);
    }
  } else { // "maximum"
    // maximum semantic: propagate NaN when any operand is NaN
    if (std::isnan(lhs_float) || std::isnan(rhs_float)) {
      result_float = std::nan("");
    } else {
      result_float = std::max(lhs_float, rhs_float);
    }
  }

  PredicatedData result;
  result.value = result_float;
  result.predicate = final_predicate;
  result.is_vector = false;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ NaN semantic: " << nan_semantic
                 << "\n";
    llvm::outs() << "[neura-interpreter]  └─ Result  : value = " << result.value
                 << " [pred = " << result.predicate << "]\n";
  }

  value_to_predicated_data_map[op.getResult()] = result;
  return true;
}

/**
 * @brief Handles the execution of a Neura floating-point minimum operation
 *        (neura.fmin) by computing the minimum of floating-point operands.
 *
 * This function processes Neura's floating-point minimum operations, which
 * take 2-3 operands: two floating-point inputs (LHS and RHS) and an optional
 * predicate operand. It calculates the minimum of the floating-point values
 * (min(LHS, RHS)), combines the predicates of all operands (including the
 * optional predicate if present), and stores the result in the value map. The
 * operation requires at least two operands; fewer will result in an error.
 *
 * @param op                             The neura.fmin operation to handle
 * @param value_to_predicated_data_map   Reference to the map where the result
 *                                       will be stored, keyed by the
 * operation's result value
 * @return bool                          True if the floating-point minimum
 * is successfully computed; false if there are fewer than 2 operands
 */
bool handleFMinOp(
    neura::FMinOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.fmin:\n";
  }

  if (op.getNumOperands() < 2) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ neura.fmin expects at least two "
                      "operands\n";
    }
    return false;
  }

  auto lhs = value_to_predicated_data_map[op.getOperand(0)];
  auto rhs = value_to_predicated_data_map[op.getOperand(1)];

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Operands \n";
    llvm::outs() << "[neura-interpreter]  │  ├─ LHS  : value = " << lhs.value
                 << " [pred = " << lhs.predicate << "]\n";
    llvm::outs() << "[neura-interpreter]  │  └─ RHS  : value = " << rhs.value
                 << " [pred = " << rhs.predicate << "]\n";
  }

  bool final_predicate = lhs.predicate && rhs.predicate;

  if (op.getNumOperands() > 2) {
    auto pred = value_to_predicated_data_map[op.getOperand(2)];
    final_predicate = final_predicate && pred.predicate && (pred.value != 0.0f);
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  ├─ Execution Context\n";
      llvm::outs() << "[neura-interpreter]  │  └─ Pred : value = " << pred.value
                   << " [pred = " << pred.predicate << "]\n";
    }
  }

  float lhs_float = static_cast<float>(lhs.value);
  float rhs_float = static_cast<float>(rhs.value);

  // Get NaN semantic attribute (default is "minnum")
  std::string nan_semantic = op.getNanSemantic().str();
  float result_float;

  if (nan_semantic == "minnum") {
    // minnum semantic: return non-NaN value when one operand is NaN
    if (std::isnan(lhs_float) && !std::isnan(rhs_float)) {
      result_float = rhs_float;
    } else if (std::isnan(rhs_float) && !std::isnan(lhs_float)) {
      result_float = lhs_float;
    } else {
      result_float = std::min(lhs_float, rhs_float);
    }
  } else { // "minimum"
    // minimum semantic: propagate NaN when any operand is NaN
    if (std::isnan(lhs_float) || std::isnan(rhs_float)) {
      result_float = std::nan("");
    } else {
      result_float = std::min(lhs_float, rhs_float);
    }
  }

  PredicatedData result;
  result.value = result_float;
  result.predicate = final_predicate;
  result.is_vector = false;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ NaN semantic: " << nan_semantic
                 << "\n";
    llvm::outs() << "[neura-interpreter]  └─ Result  : value = " << result.value
                 << " [pred = " << result.predicate << "]\n";
  }

  value_to_predicated_data_map[op.getResult()] = result;
  return true;
}

/**
 * @brief Handles the execution of a Neura vector floating-point
 * multiplication operation (neura.vfmul) by computing element-wise products
 * of vector operands.
 *
 * This function processes Neura's vector floating-point multiplication
 * operations, which take 2-3 operands: two vector inputs (LHS and RHS) and an
 * optional scalar predicate operand. It validates that both primary operands
 * are vectors of equal size, computes element-wise products, combines the
 * predicates of all operands (including the optional scalar predicate if
 * present), and stores the resulting vector in the value map. Errors are
 * returned for invalid operand types (non-vectors), size mismatches, or
 * vector predicates.
 *
 * @param op                             The neura.vfmul operation to handle
 * @param value_to_predicated_data_map   Reference to the map where the
 * resulting vector will be stored, keyed by the operation's result value
 * @return bool                          True if the vector multiplication is
 *                                       successfully computed; false if there
 * are invalid operands, size mismatches, or other errors
 */
bool handleVFMulOp(
    neura::VFMulOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.vfmul:\n";
  }

  if (op.getNumOperands() < 2) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ neura.vfmul expects at least "
                      "two operands\n";
    }
    return false;
  }

  auto lhs = value_to_predicated_data_map[op.getLhs()];
  auto rhs = value_to_predicated_data_map[op.getRhs()];

  if (!lhs.is_vector || !rhs.is_vector) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ neura.vfmul requires both "
                      "operands to be vectors\n";
    }
    return false;
  }

  auto print_vector = [](ArrayRef<float> vec) {
    llvm::outs() << "[";
    for (size_t i = 0; i < vec.size(); ++i) {
      llvm::outs() << vec[i];
      if (i != vec.size() - 1) {
        llvm::outs() << ", ";
      }
    }
    llvm::outs() << "]";
  };

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Operands \n";
    llvm::outs() << "[neura-interpreter]  │  ├─ LHS  : vector size = "
                 << lhs.vector_data.size() << ", ";
    print_vector(lhs.vector_data);
    llvm::outs() << ", [pred = " << lhs.predicate << "]\n";
    llvm::outs() << "[neura-interpreter]  │  └─ RHS  : vector size = "
                 << rhs.vector_data.size() << ", ";
    print_vector(rhs.vector_data);
    llvm::outs() << ", [pred = " << rhs.predicate << "]\n";
  }

  if (lhs.vector_data.size() != rhs.vector_data.size()) {
    if (isVerboseMode()) {
      llvm::errs()
          << "[neura-interpreter]  └─ Vector size mismatch in neura.vfmul\n";
    }
    return false;
  }

  bool final_predicate = lhs.predicate && rhs.predicate;

  if (op.getNumOperands() > 2) {
    auto pred = value_to_predicated_data_map[op.getOperand(2)];
    if (pred.is_vector) {
      if (isVerboseMode()) {
        llvm::errs() << "[neura-interpreter]  └─ Predicate operand must be a "
                        "scalar in neura.vfmul\n";
      }
      return false;
    }
    final_predicate = final_predicate && (pred.value != 0.0f);
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  ├─ Execution Context\n";
      llvm::outs() << "[neura-interpreter]  │  └─ Pred : value = " << pred.value
                   << " [pred = " << pred.predicate << "]\n";
    }
  }

  PredicatedData result;
  result.is_vector = true;
  result.predicate = final_predicate;
  result.vector_data.resize(lhs.vector_data.size());
  // Computes element-wise multiplication.
  for (size_t i = 0; i < lhs.vector_data.size(); ++i) {
    result.vector_data[i] = lhs.vector_data[i] * rhs.vector_data[i];
  }

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  └─ Result  : "
                 << "vector size = " << result.vector_data.size() << ", ";
    print_vector(result.vector_data);
    llvm::outs() << ", [pred = " << result.predicate << "]\n";
  }

  value_to_predicated_data_map[op.getResult()] = result;
  return true;
}

/**
 * @brief Handles the execution of a Neura chained floating-point addition
 *        operation (neura.fadd_fadd) by computing a three-operand sum.
 *
 * This function processes Neura's chained floating-point addition operations,
 * which take 3-4 operands: three floating-point inputs (A, B, C) and an
 * optional predicate operand. It calculates the sum using the order ((A + B)
 * + C), combines the predicates of all operands (including the optional
 * predicate if present), and stores the result in the value map. The
 * operation requires at least three operands; fewer will result in an error.
 *
 * @param op                             The neura.fadd_fadd operation to
 * handle
 * @param value_to_predicated_data_map   Reference to the map where the result
 *                                       will be stored, keyed by the
 * operation's result value
 * @return bool                          True if the chained floating-point
 *                                       addition is successfully computed;
 * false if there are fewer than 3 operands
 */
bool handleFAddFAddOp(
    neura::FAddFAddOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.fadd_fadd:\n";
  }

  if (op.getNumOperands() < 3) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ neura.fadd_fadd expects at "
                      "least three operands\n";
    }
    return false;
  }

  auto a = value_to_predicated_data_map[op.getA()];
  auto b = value_to_predicated_data_map[op.getB()];
  auto c = value_to_predicated_data_map[op.getC()];

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Operands \n";
    llvm::outs() << "[neura-interpreter]  │  ├─ Operand A : value = " << a.value
                 << ", [pred = " << a.predicate << "]\n";
    llvm::outs() << "[neura-interpreter]  │  ├─ Operand B : value = " << b.value
                 << ", [pred = " << b.predicate << "]\n";
    llvm::outs() << "[neura-interpreter]  │  └─ Operand C : value = " << c.value
                 << ", [pred = " << c.predicate << "]\n";
  }

  bool final_predicate = a.predicate && b.predicate && c.predicate;

  if (op.getNumOperands() > 3) {
    auto pred_operand = value_to_predicated_data_map[op.getOperand(3)];
    final_predicate = final_predicate && pred_operand.predicate &&
                      (pred_operand.value != 0.0f);
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  ├─ Execution Context\n";
      llvm::outs() << "[neura-interpreter]  │  └─ Pred      : value = "
                   << pred_operand.value
                   << " [pred = " << pred_operand.predicate << "]\n";
    }
  }

  // Computes the chained sum: ((A + B) + C).
  float result_value = (a.value + b.value) + c.value;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Calculation  : (" << a.value
                 << " + " << b.value << ") + " << c.value << " = "
                 << result_value << "\n";
  }

  PredicatedData result;
  result.value = result_value;
  result.predicate = final_predicate;
  result.is_vector = false;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  └─ Result       : value = "
                 << result_value << ", [pred = " << final_predicate << "]\n";
  }

  value_to_predicated_data_map[op.getResult()] = result;
  return true;
}

/**
 * @brief Handles the execution of a Neura fused multiply-add operation
 *        (neura.fmul_fadd) by computing (A * B) + C.
 *
 * This function processes Neura's fused multiply-add operations, which take
 * 3-4 operands: three floating-point inputs (A, B, C) and an optional
 * predicate operand. It calculates the result using the formula (A * B) + C,
 * combines the predicates of all operands (including the optional predicate
 * if present), and stores the result in the value map. The operation requires
 * at least three operands; fewer will result in an error.
 *
 * @param op                             The neura.fmul_fadd operation to
 * handle
 * @param value_to_predicated_data_map   Reference to the map where the result
 *                                       will be stored, keyed by the
 * operation's result value
 * @return bool                          True if the fused multiply-add is
 *                                       successfully computed; false if there
 * are fewer than 3 operands
 */
bool handleFMulFAddOp(
    neura::FMulFAddOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.fmul_fadd:\n";
  }
  if (op.getNumOperands() < 3) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ neura.fmul_fadd expects at "
                      "least three operands\n";
    }
    return false;
  }

  auto a = value_to_predicated_data_map[op.getA()];
  auto b = value_to_predicated_data_map[op.getB()];
  auto c = value_to_predicated_data_map[op.getC()];

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Operands \n";
    llvm::outs() << "[neura-interpreter]  │  ├─ Operand A : value = " << a.value
                 << ", [pred = " << a.predicate << "]\n";
    llvm::outs() << "[neura-interpreter]  │  ├─ Operand B : value = " << b.value
                 << ", [pred = " << b.predicate << "]\n";
    llvm::outs() << "[neura-interpreter]  │  └─ Operand C : value = " << c.value
                 << ", [pred = " << c.predicate << "]\n";
  }

  bool final_predicate = a.predicate && b.predicate && c.predicate;

  if (op.getNumOperands() > 3) {
    auto pred_operand = value_to_predicated_data_map[op.getOperand(3)];
    final_predicate = final_predicate && pred_operand.predicate &&
                      (pred_operand.value != 0.0f);
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  ├─ Execution Context\n";
      llvm::outs() << "[neura-interpreter]  │  └─ Pred      : value = "
                   << pred_operand.value
                   << ", [pred = " << pred_operand.predicate << "]\n";
    }
  }
  // Computes the fused multiply-add: (A * B) + C.
  float result_value = 0.0f;
  float mul_result = a.value * b.value;
  result_value = mul_result + c.value;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Calculation  : (" << a.value
                 << " * " << b.value << ") + " << c.value << " = " << mul_result
                 << " + " << c.value << " = " << result_value << "\n";
  }

  PredicatedData result;
  result.value = result_value;
  result.predicate = final_predicate;
  result.is_vector = false;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  └─ Result       : value = "
                 << result_value << ", [pred = " << final_predicate << "]\n";
  }

  value_to_predicated_data_map[op.getResult()] = result;
  return true;
}

/**
 * @brief Handles the execution of a function return operation (func.return)
 * by outputting the return value (if any).
 *
 * This function processes MLIR's standard function return operations, which
 * may optionally return a single value. It retrieves the return value from
 * the value map (if present) and prints it in a human-readable format—either
 * as a scalar or a vector. For vector values, it formats elements as a
 * comma-separated list. If no return value is present (void return), it
 * indicates a void output.
 *
 * @param op                             The func.return operation to handle
 * @param value_to_predicated_data_map   Reference to the map storing
 * predicated data for values (used to retrieve the return value)
 * @return bool                          True if the return operation is
 * processed successfully; false only if the operation is invalid (nullptr)
 */
bool handleFuncReturnOp(
    func::ReturnOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map,
    bool &has_valid_result) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing func.return:\n";
  }
  has_valid_result = false;
  if (!op && isVerboseMode()) {
    llvm::errs() << "[neura-interpreter]  └─ Expected func.return but got "
                    "something else\n";
    return false;
  }

  if (op.getNumOperands() == 0) {
    // Nothing to wait on, so a void return terminates on its first firing.
    has_valid_result = true;
    llvm::outs() << "[neura-interpreter]  → Output: (void)\n";
    return true;
  }

  auto result = value_to_predicated_data_map[op.getOperand(0)];
  if (value_to_predicated_data_map[op.getOperand(0)].predicate) {
    has_valid_result = true;
  }
  // Prints vector return value if the result is a vector.
  if (result.is_vector) {
    llvm::outs() << "[neura-interpreter]  → Output: [";
    for (size_t i = 0; i < result.vector_data.size(); ++i) {
      float val = result.predicate ? result.vector_data[i] : 0.0f;
      llvm::outs() << llvm::format("%.6f", val);
      if (i != result.vector_data.size() - 1) {
        llvm::outs() << ", ";
      }
    }
    llvm::outs() << "]\n";
  } else {
    float val = result.predicate ? result.value : 0.0f;
    llvm::outs() << "[neura-interpreter]  → Output: "
                 << llvm::format("%.6f", val) << "\n";
  }
  return true;
}

/**
 * @brief Handles the execution of a Neura floating-point comparison operation
 *        (neura.fcmp) by evaluating a specified comparison between two
 * operands.
 *
 * This function processes Neura's floating-point comparison operations, which
 * take 2-3 operands: two floating-point inputs (LHS and RHS) and an optional
 * execution predicate. It evaluates the comparison based on the specified
 * type (e.g., "eq" for equality, "lt" for less than), combines the predicates
 * of all operands (including the optional predicate if present), and stores
 * the result as a boolean scalar (1.0f for true, 0.0f for false) in the value
 * map. Errors are returned for insufficient operands or unsupported
 * comparison types. A type may carry an "o" (ordered) or "u" (unordered)
 * prefix, as in "ogt" or "ult", which decides the result when an operand is
 * NaN; "ord" and "uno" test only whether an operand is NaN.
 *
 * @param op                             The neura.fcmp operation to handle
 * @param value_to_predicated_data_map   Reference to the map where the
 * comparison result will be stored, keyed by the operation's result value
 * @return bool                          True if the comparison is
 * successfully evaluated; false if there are insufficient operands or an
 * unsupported comparison type
 */
bool handleFCmpOp(
    neura::FCmpOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.fcmp:\n";
  }
  if (op.getNumOperands() < 2) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ neura.fcmp expects at least two "
                      "operands\n";
    }
    return false;
  }

  auto lhs = value_to_predicated_data_map[op.getLhs()];
  auto rhs = value_to_predicated_data_map[op.getRhs()];

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Operands \n";
    llvm::outs() << "[neura-interpreter]  │  ├─ LHS               : value = "
                 << lhs.value << ", [pred = " << lhs.predicate << "]\n";
    llvm::outs() << "[neura-interpreter]  │  └─ RHS               : value = "
                 << rhs.value << ", [pred = " << rhs.predicate << "]\n";
  }

  // TODO: Support comparison with a constant value.
  bool pred = true;
  // if (op.getNumOperands() > 2) {
  //   auto pred_data = value_to_predicated_data_map[op.getPredicate()];
  //   pred = pred_data.predicate && (pred_data.value != 0.0f);
  //   if (isVerboseMode()) {
  //     llvm::outs() << "[neura-interpreter]  ├─ Execution Context\n";
  //     llvm::outs() << "[neura-interpreter]  │  └─ Pred           : value = "
  //                  << pred_data.value << ", [pred = " << pred_data.predicate
  //                  << "]\n";
  //   }
  // }

  bool fcmp_result = false;
  StringRef cmp_type = op.getCmpType();
  bool is_unordered = std::isnan(lhs.value) || std::isnan(rhs.value);
  // Evaluates the comparison based on the specified type.
  if (cmp_type == neura::attr::val::kFCmpOrd) {
    fcmp_result = !is_unordered;
  } else if (cmp_type == neura::attr::val::kFCmpUno) {
    fcmp_result = is_unordered;
  } else {
    // Splits off the "o" (ordered) or "u" (unordered) prefix that the arith
    // and llvm lowerings keep in front of the relation.
    StringRef relation = cmp_type;
    bool has_order_prefix =
        relation.size() == 3 &&
        (relation.consume_front(neura::attr::val::kFCmpOrderedPrefix) ||
         relation.consume_front(neura::attr::val::kFCmpUnorderedPrefix));
    if (relation == neura::attr::val::kCmpEq) {
      fcmp_result = (lhs.value == rhs.value);
    } else if (relation == neura::attr::val::kCmpNe) {
      fcmp_result = (lhs.value != rhs.value);
    } else if (relation == neura::attr::val::kCmpLe) {
      fcmp_result = (lhs.value <= rhs.value);
    } else if (relation == neura::attr::val::kCmpLt) {
      fcmp_result = (lhs.value < rhs.value);
    } else if (relation == neura::attr::val::kCmpGe) {
      fcmp_result = (lhs.value >= rhs.value);
    } else if (relation == neura::attr::val::kCmpGt) {
      fcmp_result = (lhs.value > rhs.value);
    } else {
      if (isVerboseMode()) {
        llvm::errs() << "[neura-interpreter]  └─ Unsupported comparison type: "
                     << cmp_type << "\n";
      }
      return false;
    }
    // With a NaN operand, an ordered comparison is false and an unordered one
    // is true, whatever the relation is.
    if (has_order_prefix && is_unordered) {
      fcmp_result =
          cmp_type.starts_with(neura::attr::val::kFCmpUnorderedPrefix);
    }
  }

  bool final_predicate = lhs.predicate && rhs.predicate && pred;
  float result_value = fcmp_result ? 1.0f : 0.0f;

  PredicatedData result;
  result.value = result_value;
  result.predicate = final_predicate;
  result.is_vector = false;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Evaluation\n";
    llvm::outs() << "[neura-interpreter]  │  ├─ Comparison type   : "
                 << op.getCmpType() << "\n";
    llvm::outs() << "[neura-interpreter]  │  └─ Comparison result : "
                 << (fcmp_result ? "true" : "false") << "\n";
    llvm::outs() << "[neura-interpreter]  └─ Result               : value = "
                 << result_value << ", [pred = " << final_predicate << "]\n";
  }

  value_to_predicated_data_map[op.getResult()] = result;
  return true;
}

/**
 * @brief Handles the execution of a Neura integer comparison operation
 *        (neura.icmp) by evaluating signed or unsigned comparisons between
 *        integer operands.
 *
 * This function processes Neura's integer comparison operations, which take
 * 2-3 operands: two integer inputs (LHS and RHS, stored as floats) and an
 * optional execution predicate. It converts the floating-point stored values
 * to integers, evaluates the comparison based on the specified type (e.g.,
 * "eq" for equality, "slt" for signed less than, "ult" for unsigned less
 * than), combines the predicates of all operands (including the optional
 * predicate if present), and stores the result as a boolean scalar (1.0f for
 * true, 0.0f for false) in the value map. Errors are returned for
 * insufficient operands or unsupported comparison types.
 *
 * @param op                             The neura.icmp operation to handle
 * @param value_to_predicated_data_map   Reference to the map where the
 *                                       comparison result will be stored,
 *                                       keyed by the operation's result value
 * @return bool                          True if the comparison is
 * successfully evaluated; false if there are insufficient operands or an
 * unsupported comparison type
 */
bool handleICmpOp(
    neura::ICmpOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.icmp:\n";
  }
  PredicatedData lhs, rhs;
  if (!resolveBinaryOperands(op, "neura.icmp", value_to_predicated_data_map,
                             lhs, rhs)) {
    return false;
  }

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Operands \n";
    llvm::outs() << "[neura-interpreter]  │  ├─ LHS               : value = "
                 << lhs.value << ", [pred = " << lhs.predicate << "]\n";
    llvm::outs() << "[neura-interpreter]  │  └─ RHS               : value = "
                 << rhs.value << ", [pred = " << rhs.predicate << "]\n";
  }

  // TODO: Support comparison with a constant value.
  bool pred = true;
  // if (op.getNumOperands() > 2) {
  //   auto pred_data = value_to_predicated_data_map[op.getPredicate()];
  //   pred = pred_data.predicate && (pred_data.value != 0.0f);
  //   if (isVerboseMode()) {
  //     llvm::outs() << "[neura-interpreter]  ├─ Execution Context\n";
  //     llvm::outs() << "[neura-interpreter]  │  └─ Pred           : value = "
  //                  << pred_data.value << ", [pred = " << pred_data.predicate
  //                  << "]\n";
  //   }
  // }
  // Converts stored floating-point values to signed integers (rounded to
  // nearest integer).
  int64_t s_lhs = static_cast<int64_t>(std::round(lhs.value));
  int64_t s_rhs = static_cast<int64_t>(std::round(rhs.value));

  auto signed_to_unsigned = [](int64_t val) {
    return val >= 0 ? static_cast<uint64_t>(val)
                    : static_cast<uint64_t>(UINT64_MAX + val + 1);
  };
  // Converts signed integers to unsigned for unsigned comparisons.
  uint64_t u_lhs = signed_to_unsigned(s_lhs);
  uint64_t u_rhs = signed_to_unsigned(s_rhs);

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Evaluation\n";
    llvm::outs() << "[neura-interpreter]  │  ├─ Signed values     : LHS = "
                 << s_lhs << ", RHS = " << s_rhs << "\n";
    llvm::outs() << "[neura-interpreter]  │  ├─ Unsigned values   : LHS = "
                 << u_lhs << ", RHS = " << u_rhs << "\n";
    llvm::outs() << "[neura-interpreter]  │  ├─ Comparison type   : "
                 << op.getCmpType() << "\n";
  }

  bool icmp_result = false;
  StringRef cmp_type = op.getCmpType();
  // Evaluates the comparison based on the specified type (signed, unsigned,
  // or equality).
  if (cmp_type == "eq") {
    icmp_result = (s_lhs == s_rhs);
  } else if (cmp_type == "ne") {
    icmp_result = (s_lhs != s_rhs);
  } else if (cmp_type.starts_with("s")) {
    if (cmp_type == "slt") {
      icmp_result = (s_lhs < s_rhs);
    } else if (cmp_type == "sle") {
      icmp_result = (s_lhs <= s_rhs);
    } else if (cmp_type == "sgt") {
      icmp_result = (s_lhs > s_rhs);
    } else if (cmp_type == "sge") {
      icmp_result = (s_lhs >= s_rhs);
    } else {
      if (isVerboseMode()) {
        llvm::errs()
            << "[neura-interpreter]  └─ Unsupported signed comparison type: "
            << cmp_type << "\n";
      }
      return false;
    }
  }
  // Handles unsigned comparisons.
  else if (cmp_type.starts_with("u")) {
    if (cmp_type == "ult") {
      icmp_result = (u_lhs < u_rhs);
    } else if (cmp_type == "ule") {
      icmp_result = (u_lhs <= u_rhs);
    } else if (cmp_type == "ugt") {
      icmp_result = (u_lhs > u_rhs);
    } else if (cmp_type == "uge") {
      icmp_result = (u_lhs >= u_rhs);
    } else {
      if (isVerboseMode()) {
        llvm::errs() << "[neura-interpreter]  └─ Unsupported unsigned "
                        "comparison type: "
                     << cmp_type << "\n";
      }
      return false;
    }
  } else {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ Unsupported comparison type: "
                   << cmp_type << "\n";
    }
    return false;
  }

  bool final_predicate = lhs.predicate && rhs.predicate && pred;
  float result_value = icmp_result ? 1.0f : 0.0f;

  PredicatedData result;
  result.value = result_value;
  result.predicate = final_predicate;
  result.is_vector = false;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  │  └─ Comparison result : "
                 << (icmp_result ? "true" : "false") << "\n";
    llvm::outs() << "[neura-interpreter]  └─ Result               : value = "
                 << result_value << ", [pred = " << final_predicate << "]\n";
  }

  value_to_predicated_data_map[op.getResult()] = result;
  return true;
}

/**
 * @brief Handles the execution of a Neura logical OR operation (neura.or)
 *        for scalar boolean values.
 *
 * This function processes Neura's logical OR operations, which take 2-3
 * operands: two scalar boolean inputs (LHS and RHS, represented as floats)
 * and an optional execution predicate. It computes the logical OR of the
 * two operands (true if at least one is non-zero), combines the predicates
 * of all operands (including the optional predicate if present), and stores
 * the result as a boolean scalar (1.0f for true, 0.0f for false) in the
 * value map. Errors are returned for insufficient operands or invalid
 * operand types (e.g., vectors).
 *
 * @param op                             The neura.or operation to handle
 * @param value_to_predicated_data_map   Reference to the map where the
 *                                       logical OR result will be stored,
 *                                       keyed by the operation's result value
 * @return bool                          True if the logical OR is
 * successfully executed; false if there are invalid operands or insufficient
 * inputs
 */
bool handleOrOp(
    neura::OrOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.or (logical OR):\n";
  }

  if (op.getNumOperands() < 2) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ neura.or (logical) expects at "
                      "least two operands\n";
    }
    return false;
  }

  // Retrieves left and right operands.
  auto lhs = value_to_predicated_data_map[op.getOperand(0)];
  auto rhs = value_to_predicated_data_map[op.getOperand(1)];

  if (lhs.is_vector || rhs.is_vector) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ neura.or (logical) requires "
                      "scalar operands\n";
    }
    return false;
  }

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Operands \n";
    llvm::outs() << "[neura-interpreter]  │  ├─ LHS        : value = "
                 << lhs.value
                 << " (boolean: " << (lhs.value != 0.0f ? "true" : "false")
                 << "), [pred = " << lhs.predicate << "]\n";
    llvm::outs() << "[neura-interpreter]  │  └─ RHS        : value = "
                 << rhs.value
                 << " (boolean: " << (rhs.value != 0.0f ? "true" : "false")
                 << "), [pred = " << rhs.predicate << "]\n";
  }

  // Converts operands to boolean (non-zero = true).
  bool lhs_bool = (lhs.value != 0.0f);
  bool rhs_bool = (rhs.value != 0.0f);
  // Logical OR result: true if either operand is true.
  bool result_bool = lhs_bool || rhs_bool;

  // Computes final validity predicate (combines operand predicates and
  // optional predicate).
  bool final_predicate = lhs.predicate && rhs.predicate;
  if (op.getNumOperands() > 2) {
    auto pred = value_to_predicated_data_map[op.getOperand(2)];
    final_predicate = final_predicate && pred.predicate && (pred.value != 0.0f);
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  ├─ Execution Context\n";
      llvm::outs() << "[neura-interpreter]  │  └─ Pred           : value = "
                   << pred.value << ", [pred = " << pred.predicate << "]\n";
    }
  }

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Evaluation\n";
    llvm::outs() << "[neura-interpreter]  │  └─ Logical OR : " << lhs_bool
                 << " || " << rhs_bool << " = " << result_bool << "\n";
  }

  PredicatedData result;
  result.value = result_bool ? 1.0f : 0.0f;
  result.predicate = final_predicate;
  result.is_vector = false;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  └─ Result     : value = "
                 << result.value
                 << " (boolean: " << (result_bool ? "true" : "false")
                 << "), [pred = " << final_predicate << "]\n";
  }

  value_to_predicated_data_map[op.getResult()] = result;
  return true;
}

/**
 * @brief Handles the execution of a Neura base-2 exponential operation
 *        (neura.fexp2) by computing 2 raised to the power of the operand.
 *
 * This function processes Neura's base-2 exponential operations, which take a
 * single floating-point operand. It computes 2 to the power of the operand
 * in single precision and stores the result in the value map. The result's
 * predicate is inherited from the operand's predicate.
 *
 * @param op                             The neura.fexp2 operation to handle
 * @param value_to_predicated_data_map   Reference to the map where the result
 *                                       will be stored, keyed by the
 * operation's result value
 * @return bool                          Always returns true since the
 * operation executes successfully with valid input
 */
bool handleFExp2Op(
    neura::FExp2Op op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  auto input = value_to_predicated_data_map[op.getOperand()];

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.fexp2:\n";
    llvm::outs() << "[neura-interpreter]  ├─ Operand\n";
    llvm::outs() << "[neura-interpreter]  │  └─ Input       : value = "
                 << input.value << ", [pred = " << input.predicate << "]\n";
  }

  PredicatedData result;
  result.value = std::exp2(input.value);
  result.predicate = input.predicate;
  result.is_vector = false;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  └─ Result         : value = "
                 << result.value << ", [pred = " << result.predicate << "]\n";
  }

  value_to_predicated_data_map[op.getResult()] = result;
  return true;
}

/**
 * @brief Handles the execution of a Neura logical NOT operation (neura.not)
 *        by computing the inverse of a boolean input.
 *
 * This function processes Neura's logical NOT operations, which take a single
 * boolean operand (represented as a floating-point value). It converts the
 * input value to an integer (rounded to the nearest whole number), applies
 * the logical NOT operation (inverting true/false), and stores the result as
 * a floating-point value (1.0f for true, 0.0f for false) in the value map.
 * The result's predicate is inherited from the input operand's predicate.
 *
 * @param op                             The neura.not operation to handle
 * @param value_to_predicated_data_map   Reference to the map where the result
 *                                       will be stored, keyed by the
 * operation's result value
 * @return bool                          Always returns true since the
 * operation executes successfully with valid input
 */
bool handleNotOp(
    neura::NotOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  auto input = value_to_predicated_data_map[op.getOperand()];

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.not:\n";
    llvm::outs() << "[neura-interpreter]  ├─ Operand\n";
    llvm::outs() << "[neura-interpreter]  │  └─ Input       : value = "
                 << input.value << ", [pred = " << input.predicate << "]\n";
  }

  // Converts the input floating-point value to an integer (rounded to nearest
  // whole number).
  int64_t inputInt = static_cast<int64_t>(std::round(input.value));
  // Applies logical NOT: 0 (false) becomes 1 (true), non-zero (true) becomes
  // 0 (false).
  int64_t result_int = !inputInt;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Evaluation\n";
    llvm::outs() << "[neura-interpreter]  │  └─ Logical NOT : !" << inputInt;
    llvm::outs() << "\n";
  }

  PredicatedData result;
  result.value = static_cast<float>(result_int);
  result.predicate = input.predicate;
  result.is_vector = false;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  └─ Result         : value = "
                 << result.value << ", [pred = " << result.predicate << "]\n";
  }

  value_to_predicated_data_map[op.getResult()] = result;
  return true;
}

/**
 * @brief Handles the execution of a Neura selection operation (neura.sel)
 *        by choosing between two values based on a condition.
 *
 * This function processes Neura's selection operations, which take exactly
 * three operands: a condition, a value to use if the condition is true, and
 * a value to use if the condition is false. It evaluates the condition
 * (non-zero values with a true predicate are treated as true), selects the
 * corresponding value ("if_true" or "if_false"), and combines the predicate
 * of the condition with the predicate of the chosen value. The result is
 * marked as a vector only if both input values are vectors. Errors are
 * returned if the operand count is not exactly three.
 *
 * @param op                             The neura.sel operation to handle
 * @param value_to_predicated_data_map   Reference to the map where the
 *                                       selection result will be stored,
 *                                       keyed by the operation's result value
 * @return bool                          True if the selection is successfully
 *                                       computed; false if the operand count
 *                                       is invalid
 */
bool handleSelOp(
    neura::SelOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.sel:\n";
  }

  if (op.getNumOperands() != 3) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ neura.sel expects exactly 3 "
                      "operands (cond, if_true, if_false)\n";
    }
    return false;
  }

  auto cond =
      value_to_predicated_data_map[op.getCond()]; /* Condition to evaluate */
  auto if_true =
      value_to_predicated_data_map[op.getIfTrue()]; /* Value if condition is
                                                       true */
  auto if_false =
      value_to_predicated_data_map[op.getIfFalse()]; /* Value if condition is
                                                        false */
  // Evaluates the condition: true if the value is non-zero and its predicate
  // is true.
  bool cond_value = (cond.value != 0.0f) && cond.predicate;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Operands \n";
    llvm::outs() << "[neura-interpreter]  │  ├─ Condition : value = "
                 << cond.value << ", [pred = " << cond.predicate << "]\n";
    llvm::outs() << "[neura-interpreter]  │  ├─ If true   : value = "
                 << if_true.value << ", [pred = " << if_true.predicate << "]\n";
    llvm::outs() << "[neura-interpreter]  │  └─ If false  : value = "
                 << if_false.value << ", [pred = " << if_false.predicate
                 << "]\n";
    llvm::outs() << "[neura-interpreter]  ├─ Evaluation \n";
  }

  PredicatedData result;
  // Prepares the result by selecting the appropriate value based on the
  // condition.
  if (cond_value) {
    result.value = if_true.value;
    result.predicate = if_true.predicate && cond.predicate;
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  │  └─ Condition is true, selecting "
                      "'if_true' branch\n";
    }
  } else {
    result.value = if_false.value;
    result.predicate = if_false.predicate && cond.predicate;
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  │  └─ Condition is false, "
                      "selecting 'if_false' branch\n";
    }
  }

  result.is_vector = if_true.is_vector && if_false.is_vector;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  └─ Result      : value = "
                 << result.value << ", predicate = " << result.predicate
                 << "\n";
  }

  value_to_predicated_data_map[op.getResult()] = result;
  return true;
}

/**
 * @brief Handles the execution of a Neura type conversion operation
 *        (neura.cast) by converting an input value between supported types.
 *
 * This function processes Neura's type conversion operations, which take
 * one or two operands: an input value to convert, and an optional predicate
 * operand. It supports multiple conversion types (e.g., float to integer,
 * integer to boolean) and validates that the input type matches the
 * conversion requirements. The result's predicate is combined with the
 * optional predicate (if present), and the result inherits the input's
 * vector flag. Errors are returned for invalid operand counts, unsupported
 * conversion types, or mismatched input types.
 *
 * @param op                             The neura.cast operation to handle
 * @param value_to_predicated_data_map   Reference to the map where the
 *                                       converted result will be stored,
 *                                       keyed by the operation's result value
 * @return bool                          True if the conversion is
 * successfully computed; false if operands are invalid, the type is
 * unsupported, or the input type does not match the conversion
 */
bool handleCastOp(
    neura::CastOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.cast:\n";
  }
  if (op.getOperation()->getNumOperands() != 1) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ neura.cast expects 1 operand\n";
    }
    return false;
  }

  auto input = value_to_predicated_data_map[op.getOperand()];
  std::string cast_type = op.getCastType().str();

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Operand\n";
    llvm::outs() << "[neura-interpreter]  │  └─ Input  : value = "
                 << input.value << ", [pred = " << input.predicate << "]\n";
  }

  bool final_predicate = input.predicate;
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Execution Context\n";
    llvm::outs() << "[neura-interpreter]  ├─ Cast type : " << cast_type << "\n";
  }

  float result_value = 0.0f;
  auto input_type = op.getOperand().getType();
  // Handles specific conversion types with input type validation.
  if (cast_type == "f2i") {
    if (!input_type.isF32()) {
      if (isVerboseMode()) {
        llvm::errs()
            << "[neura-interpreter]  └─ Cast type 'f2i' requires f32 input\n";
      }
      return false;
    }
    int64_t int_value = static_cast<int64_t>(std::round(input.value));
    result_value = static_cast<float>(int_value);
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  │  └─ Converting float to integer "
                   << input.value << " -> " << int_value << "\n";
    }

  } else if (cast_type == "i2f") {
    if (!input_type.isInteger()) {
      if (isVerboseMode()) {
        llvm::errs() << "[neura-interpreter]  └─ Cast type 'i2f' requires "
                        "integer input\n";
      }
      return false;
    }
    int64_t int_value = static_cast<int64_t>(input.value);
    result_value = static_cast<float>(int_value);
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  │  └─ Converting integer to float "
                   << int_value << " -> " << result_value << "\n";
    }
  } else if (cast_type == "bool2i" || cast_type == "bool2f") {
    if (!input_type.isInteger(1)) {
      if (isVerboseMode()) {
        llvm::errs() << "[neura-interpreter]  └─ Cast type '" << cast_type
                     << "' requires i1 (boolean) input\n";
      }
      return false;
    }
    bool bool_value = (input.value != 0.0f);
    result_value = bool_value ? 1.0f : 0.0f;
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  │  └─ Converting boolean to number "
                   << (bool_value ? "true" : "false") << " -> " << result_value
                   << "\n";
    }
  } else if (cast_type == "i2bool" || cast_type == "f2bool") {
    if (!input_type.isInteger() && !input_type.isF32()) {
      if (isVerboseMode()) {
        llvm::errs() << "[neura-interpreter]  └─ Cast type '" << cast_type
                     << "' requires integer or f32 input\n";
      }
      return false;
    }
    bool bool_value = (input.value != 0.0f);
    result_value = bool_value ? 1.0f : 0.0f;
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  │  └─ Converting number to boolean "
                   << input.value << " -> " << (bool_value ? "true" : "false")
                   << " (stored as " << result_value << ")\n";
    }
  } else {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ Unsupported cast type: "
                   << cast_type << "\n";
    }
    return false;
  }

  PredicatedData result;
  result.value = result_value;
  result.predicate = final_predicate;
  result.is_vector = input.is_vector;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  └─ Result    : value = "
                 << result_value << ", [pred = " << final_predicate << "]\n";
  }

  value_to_predicated_data_map[op.getResult()] = result;
  return true;
}

/**
 * @brief Handles the execution of a Neura Get Element Pointer operation
 *        (neura.gep) by computing a memory address from a base address
 *        and one or more indices.
 *
 * This function processes Neura's GEP operations, which calculate a target
 * memory address by adding an offset to a base address. The offset is
 * computed using multi-dimensional indices and corresponding strides
 * (step sizes between elements in each dimension). The operation takes
 * one or more operands: a base address, optional indices (one per dimension),
 * and an optional predicate operand (if present, it must be the last one).
 * The "strides" attribute specifies the stride for each dimension, which
 * determines how much to multiply each index by when calculating the offset.
 *
 * The operation validates operand counts, extracts and applies the optional
 * predicate, computes the total offset as the sum of (index * stride) for
 * each dimension, combines the predicates of the base address and the
 * optional predicate, and produces the final address (base + offset) with
 * the combined predicate.
 *
 * @param op                             The neura.gep operation to handle
 * @param value_to_predicated_data_map   Reference to the map storing
 *                                       predicated data for values (base
 *                                       address, indices, predicate)
 * @return bool                          True if the address is successfully
 *                                       computed; false if operands are
 *                                       invalid, strides are missing, or
 *                                       indices do not match the strides
 */
bool handleGEPOp(
    neura::GEP op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.gep:\n";
  }

  if (op.getOperation()->getNumOperands() < 1) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ neura.gep expects at least 1 "
                      "operand (base address)\n";
    }
    return false;
  }

  auto base_val = value_to_predicated_data_map[op.getOperand(0)];
  size_t base_addr = static_cast<size_t>(base_val.value);
  bool final_predicate = base_val.predicate;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Base address: value = "
                 << base_addr << ", [pred = " << base_val.predicate << "]\n";
  }

  unsigned num_operands = op.getOperation()->getNumOperands();
  bool has_predicate = false;
  unsigned index_count = num_operands - 1;

  if (num_operands > 1) {
    auto last_operand_type = op.getOperand(num_operands - 1).getType();
    if (last_operand_type.isInteger(1)) {
      has_predicate = true;
      index_count -= 1;
    }
  }

  auto strides_attr = op->getAttrOfType<mlir::ArrayAttr>("strides");
  if (!strides_attr) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ neura.gep requires 'strides' "
                      "attribute\n";
    }
    return false;
  }

  // Converts strides attribute to a vector of size_t (scaling factors for
  // indices).
  std::vector<size_t> strides;
  for (auto s : strides_attr) {
    auto int_attr = mlir::dyn_cast<mlir::IntegerAttr>(s);
    if (!int_attr) {
      if (isVerboseMode()) {
        llvm::errs() << "[neura-interpreter]  └─ Invalid type in 'strides' "
                        "attribute (expected integer)\n";
      }
      return false;
    }
    strides.push_back(static_cast<size_t>(int_attr.getInt()));
  }

  if (index_count != strides.size()) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ GEP index count (" << index_count
                   << ") mismatch with strides size (" << strides.size()
                   << ")\n";
    }
    return false;
  }

  // Calculates total offset by scaling each index with its stride and
  // summing.
  size_t offset = 0;
  for (unsigned i = 0; i < index_count; ++i) {
    auto idx_val = value_to_predicated_data_map[op.getOperand(i + 1)];
    if (!idx_val.predicate) {
      if (isVerboseMode()) {
        llvm::errs() << "[neura-interpreter]  └─ GEP index " << i
                     << " has false predicate\n";
      }
      return false;
    }

    size_t idx = static_cast<size_t>(idx_val.value);
    offset += idx * strides[i];
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  ├─ Index " << i
                   << ": value = " << idx << ", stride = " << strides[i]
                   << ", cumulative offset = " << offset << "\n";
    }
  }

  if (has_predicate) {
    auto pred_val =
        value_to_predicated_data_map[op.getOperand(num_operands - 1)];
    final_predicate =
        final_predicate && pred_val.predicate && (pred_val.value != 0.0f);
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  └─ Predicate operand: value = "
                   << pred_val.value << ", [pred = " << pred_val.predicate
                   << "]\n";
    }
  }

  size_t final_addr = base_addr + offset;

  PredicatedData result;
  result.value = static_cast<float>(final_addr);
  result.predicate = final_predicate;
  result.is_vector = false;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  └─ Final GEP result: base = "
                 << base_addr << ", total offset = " << offset
                 << ", final address = " << final_addr
                 << ", [pred = " << final_predicate << "]\n";
  }

  value_to_predicated_data_map[op.getResult()] = result;
  return true;
}

/**
 * @brief Handles the execution of a Neura unconditional branch operation
 *        (neura.br) by transferring control to a target block.
 *
 * This function processes Neura's unconditional branch operations, which
 * always transfer control flow to a specified target block. It validates
 * that the target block exists, checks that the number of branch arguments
 * matches the target block's parameters, and copies the argument values to
 * the target's parameters. Finally, it updates the current block and the
 * last visited block to reflect the control transfer.
 *
 * @param op                             The neura.br operation to handle
 * @param value_to_predicated_data_map   Reference to the map storing branch
 *                                       arguments and where target parameters
 *                                       will be updated
 * @param current_block                  Reference to the current block;
 *                                       updated to the target block after
 *                                       the branch
 * @param last_visited_block             Reference to the last visited block;
 *                                       updated to the previous current block
 *                                       after the branch
 * @return bool                          True if the branch is successfully
 *                                       executed; false if the target block
 *                                       is invalid or argument/parameter
 *                                       counts mismatch
 */
bool handleBrOp(
    neura::Br op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map,
    Block *&current_block, Block *&last_visited_block) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.br:\n";
  }

  // Gets the target block of the unconditional branch.
  Block *dest_block = op.getDest();
  if (!dest_block) {
    if (isVerboseMode()) {
      llvm::errs()
          << "[neura-interpreter]  └─ neura.br: Target block is null\n";
    }
    return false;
  }

  // Retrieves all successor blocks of the current block.
  auto current_succs_range = current_block->getSuccessors();
  std::vector<Block *> succ_blocks(current_succs_range.begin(),
                                   current_succs_range.end());

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Block Information\n";
    llvm::outs() << "[neura-interpreter]  │  ├─ Current block    : Block@"
                 << current_block << "\n";
    llvm::outs() << "[neura-interpreter]  │  ├─ Successor blocks : \n";
    for (unsigned int i = 0; i < succ_blocks.size(); ++i) {
      if (i < succ_blocks.size() - 1)
        llvm::outs() << "[neura-interpreter]  │  │  ├─ [" << i << "] Block@"
                     << succ_blocks[i] << "\n";
      else
        llvm::outs() << "[neura-interpreter]  │  │  └─ [" << i << "] Block@"
                     << succ_blocks[i] << "\n";
    }
    llvm::outs() << "[neura-interpreter]  │  └─ Target block : Block@"
                 << dest_block << "\n";
    llvm::outs() << "[neura-interpreter]  ├─ Pass Arguments\n";
  }

  // Gets branch arguments and target block parameters.
  const auto &args = op.getArgs();
  const auto &dest_params = dest_block->getArguments();

  if (args.size() != dest_params.size()) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ neura.br: Argument count "
                      "mismatch (passed "
                   << args.size() << ", target expects " << dest_params.size()
                   << ")\n";
    }
    return false;
  }

  // Copies argument values to target block parameters in the value map.
  for (size_t i = 0; i < args.size(); ++i) {
    Value dest_param = dest_params[i];
    Value src_arg = args[i];

    if (!value_to_predicated_data_map.count(src_arg)) {
      if (isVerboseMode()) {
        llvm::errs() << "[neura-interpreter]  └─ neura.br: Argument " << i
                     << " (source value) not found in value map\n";
      }
      return false;
    }

    // Transfers argument value to target parameter.
    value_to_predicated_data_map[dest_param] =
        value_to_predicated_data_map[src_arg];
    if (isVerboseMode() && i < dest_params.size() - 1) {
      llvm::outs() << "[neura-interpreter]  │  ├─ Param[" << i << "]: value = "
                   << value_to_predicated_data_map[src_arg].value << "\n";
    } else if (isVerboseMode() && i == dest_params.size() - 1) {
      llvm::outs() << "[neura-interpreter]  │  └─ Param[" << i << "]: value = "
                   << value_to_predicated_data_map[src_arg].value << "\n";
    }
  }

  // Updates control flow state: last visited = previous current block;
  // current = target block.
  last_visited_block = current_block;
  current_block = dest_block;
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  └─ Control Transfer\n";
    llvm::outs() << "[neura-interpreter]     └─ Jump successfully to Block@ "
                 << dest_block << "\n";
  }
  return true;
}

/**
 * @brief Handles the execution of a Neura conditional branch operation
 *        (neura.cond_br) by transferring control to one of two target
 *        blocks based on a boolean condition.
 *
 * This function processes Neura's conditional branch operations, which
 * direct control flow to either a "true" target block or a "false" target
 * block depending on the value of a boolean condition. It validates the
 * operands (one mandatory condition and one optional predicate), checks
 * that the condition is a boolean (i1 type), and computes the final
 * predicate to determine if the branch is valid. If valid, it selects the
 * target block based on the condition’s value, copies the branch arguments
 * to the target block’s parameters, and updates the current block and last
 * visited block to reflect the control transfer.
 *
 * @param op                             The neura.cond_br operation to handle
 * @param value_to_predicated_data_map   Reference to the map storing values
 *                                       (including the condition and optional
 *                                       predicate)
 * @param current_block                  Reference to the current block;
 *                                       updated to the target block after
 *                                       the branch
 * @param last_visited_block             Reference to the last visited block;
 *                                       updated to the previous current block
 *                                       after the branch
 * @return bool                          True if the branch is successfully
 *                                       executed; false if operands are
 * invalid, values are missing, types mismatch, or the predicate is invalid
 */
bool handleCondBrOp(
    neura::CondBr op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map,
    Block *&current_block, Block *&last_visited_block) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.cond_br:\n";
  }

  if (op.getNumOperands() < 1 || op.getNumOperands() > 2) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ neura.cond_br expects 1 or 2 "
                      "operands (condition + optional predicate)\n";
    }
    return false;
  }

  auto cond_value = op.getCondition();
  if (!value_to_predicated_data_map.count(cond_value)) {
    if (isVerboseMode()) {
      llvm::errs()
          << "[neura-interpreter]  └─ cond_br: condition value not found in "
             "value_to_predicated_data_map! (SSA name missing)\n";
    }
    return false;
  }
  auto cond_data = value_to_predicated_data_map[op.getCondition()];

  if (!op.getCondition().getType().isInteger(1)) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ neura.cond_br: condition must "
                      "be of type i1 (boolean)\n";
    }
    return false;
  }

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Operand\n";
    llvm::outs() << "[neura-interpreter]  │  └─ Condition     : value = "
                 << cond_data.value << ", [pred = " << cond_data.predicate
                 << "]\n";
  }

  // Computes final predicate (combines condition's predicate and optional
  // predicate operand).
  bool final_predicate = cond_data.predicate;
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Execution Context\n";
  }

  // Retrieves successor blocks (targets of the conditional branch).
  auto current_succs_range = current_block->getSuccessors();
  std::vector<Block *> succ_blocks(current_succs_range.begin(),
                                   current_succs_range.end());

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Block Information\n";
    llvm::outs() << "[neura-interpreter]  │  └─ Current block : Block@"
                 << current_block << "\n";
    llvm::outs() << "[neura-interpreter]  ├─ Branch Targets\n";
    for (unsigned int i = 0; i < succ_blocks.size(); ++i) {
      if (i < succ_blocks.size() - 1) {
        llvm::outs() << "[neura-interpreter]  │  ├─ True block    : Block@"
                     << succ_blocks[i] << "\n";
      } else {
        llvm::outs() << "[neura-interpreter]  │  └─ False block   : Block@"
                     << succ_blocks[i] << "\n";
      }
    }
  }

  if (!final_predicate) {
    llvm::errs() << "[neura-interpreter]  └─ neura.cond_br: condition or "
                    "predicate is invalid\n";
    return false;
  }

  // Determines target block based on condition value (non-zero = true
  // branch).
  bool is_true_branch = (cond_data.value != 0.0f);
  Block *target_block = is_true_branch ? op.getTrueDest() : op.getFalseDest();
  const auto &branch_args =
      is_true_branch ? op.getTrueArgs() : op.getFalseArgs();
  const auto &target_params = target_block->getArguments();

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Evaluation\n";
    llvm::outs() << "[neura-interpreter]  │  └─ Condition is "
                 << (cond_data.value != 0.0f ? "true" : "false")
                 << " → selecting '" << (is_true_branch ? "true" : "false")
                 << "' branch\n";
  }

  if (branch_args.size() != target_params.size()) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ neura.cond_br: argument count "
                      "mismatch for "
                   << (is_true_branch ? "true" : "false")
                   << " branch (expected " << target_params.size() << ", got "
                   << branch_args.size() << ")\n";
    }
    return false;
  }

  // Passes branch arguments to target block parameters (update
  // value_to_predicated_data_map).
  if (!branch_args.empty()) {
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  ├─ Pass Arguments\n";
    }
  }

  for (size_t i = 0; i < branch_args.size(); ++i) {
    value_to_predicated_data_map[target_params[i]] =
        value_to_predicated_data_map[branch_args[i]];
    if (i < branch_args.size() - 1) {
      if (isVerboseMode()) {
        llvm::outs() << "[neura-interpreter]  │  ├─ param[" << i
                     << "]: value = "
                     << value_to_predicated_data_map[branch_args[i]].value
                     << "\n";
      }
    } else {
      if (isVerboseMode()) {
        llvm::outs() << "[neura-interpreter]  │  └─ param[" << i
                     << "]: value = "
                     << value_to_predicated_data_map[branch_args[i]].value
                     << "\n";
      }
    }
  }

  // Updates control flow state: last visited block = previous current block;
  // current block = target.
  last_visited_block = current_block;
  current_block = target_block;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  └─ Control Transfer\n";
    llvm::outs() << "[neura-interpreter]     └─ Jump successfully to Block@"
                 << target_block << "\n";
  }

  return true;
}

/**
 * @brief Handles the execution of a Neura phi_start operation
 * (neura.phi_start), specifically designed for loop initialization with a
 * reserve operand.
 *
 * In control flow mode, phi_start behaves the same as phi: selects input based
 * on the predecessor block.
 *
 * In data flow mode, phi_start has special semantics:
 * - On first execution: selects from init_values (the non-reserve operands)
 * - On subsequent executions: selects the operand with a true predicate
 *
 * @param op                             The neura.phi_start operation to handle
 * @param value_to_predicated_data_map   Reference to the map storing input
 *                                       values and where the result will be
 * stored
 * @param current_block                  [ControlFlow only] The block containing
 *                                       the phi_start operation (nullptr in
 * DataFlow mode)
 * @param last_visited_block             [ControlFlow only] The most recently
 *                                       visited predecessor block (nullptr in
 * DataFlow mode)
 * @return bool                          True if the phi_start is successfully
 *                                       executed; false if validation fails
 */
bool handlePhiStartOp(
    neura::PhiStartOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map,
    Block *current_block = nullptr, Block *last_visited_block = nullptr) {
  // Static map to track if this phi_start has been executed before (for
  // dataflow mode)
  static llvm::DenseMap<Operation *, bool> phi_start_executed;

  if (isVerboseMode()) {
    if (!isDataflowMode()) {
      llvm::outs() << "[neura-interpreter]  Executing neura.phi_start:\n";
    } else {
      llvm::outs()
          << "[neura-interpreter]  Executing neura.phi_start(dataflow):\n";
    }
  }

  // Collects all inputs: reserved operand and init values
  Value reserved = op.getReserved();
  auto init_value = op.getInitValue();

  SmallVector<Value> all_inputs;
  all_inputs.push_back(reserved);
  all_inputs.push_back(init_value);

  size_t input_count = all_inputs.size();
  if (input_count < 2) {
    if (isVerboseMode()) {
      llvm::errs()
          << "[neura-interpreter]  └─ Error: phi_start requires at least "
             "reserved + one init value\n";
    }
    return false;
  }

  PredicatedData selected_input_data;
  bool selection_success = false;

  if (!isDataflowMode()) {
    // ControlFlow mode: same logic as phi - select based on predecessor block.
    if (!current_block || !last_visited_block) {
      if (isVerboseMode()) {
        llvm::errs()
            << "[neura-interpreter]  └─ Error: ControlFlow mode requires "
               "current_block and last_visited_block\n";
      }
      return false;
    }

    auto predecessors_range = current_block->getPredecessors();
    std::vector<Block *> predecessors(predecessors_range.begin(),
                                      predecessors_range.end());
    size_t pred_count = predecessors.size();
    if (pred_count == 0) {
      if (isVerboseMode()) {
        llvm::errs() << "[neura-interpreter]  └─ Error: No predecessors for "
                        "current block\n";
      }
      return false;
    }

    if (input_count != pred_count) {
      if (isVerboseMode()) {
        llvm::errs() << "[neura-interpreter]  └─ Error: Input count ("
                     << input_count << ") != predecessor count (" << pred_count
                     << ")\n";
      }
      return false;
    }

    size_t pred_index = 0;
    bool found = false;
    for (auto pred : predecessors) {
      if (pred == last_visited_block) {
        found = true;
        break;
      }
      ++pred_index;
    }
    if (!found) {
      if (isVerboseMode()) {
        llvm::errs() << "[neura-interpreter]  └─ Error: Last visited block not "
                        "found among predecessors\n";
      }
      return false;
    }

    if (pred_index >= input_count) {
      if (isVerboseMode()) {
        llvm::errs() << "[neura-interpreter]  └─ Error: Predecessor index out "
                        "of bounds\n";
      }
      return false;
    }

    Value selected_input = all_inputs[pred_index];
    if (!value_to_predicated_data_map.count(selected_input)) {
      if (isVerboseMode()) {
        llvm::errs() << "[neura-interpreter]  └─ Error: Selected input not "
                        "found in value map\n";
      }
      return false;
    }
    selected_input_data = value_to_predicated_data_map[selected_input];
    selection_success = true;

    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  ├─ Predecessor blocks ("
                   << pred_count << ")\n";
      for (size_t i = 0; i < pred_count; ++i) {
        llvm::outs() << "[neura-interpreter]  │  "
                     << (i < pred_count - 1 ? "├─" : "└─") << " Block@"
                     << predecessors[i]
                     << (i == pred_index ? " (selected)" : "") << "\n";
      }
    }
  } else {
    // DataFlow mode: special logic for phi_start.
    bool is_first_execution = !phi_start_executed[op.getOperation()];

    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  ├─ Execution state: "
                   << (is_first_execution ? "FIRST" : "SUBSEQUENT") << "\n";
    }

    if (is_first_execution) {
      // First execution: selects from init_values (prefer one with true
      // predicate)
      bool found_valid_init = false;
      auto init_data = value_to_predicated_data_map[init_value];
      if (init_data.predicate) {
        selected_input_data = init_data;
        found_valid_init = true;
        if (isVerboseMode()) {
          llvm::outs() << "[neura-interpreter]  ├─ First execution: Selected "
                          "init value "
                       << "with value = " << init_data.value
                       << ", [pred = " << init_data.predicate << "]\n";
        }
      }

      // If no valid init value found on first execution, this is an error.
      if (!found_valid_init) {
        if (isVerboseMode()) {
          llvm::errs() << "[neura-interpreter]  └─ Error: First execution of "
                          "phi_start requires at least one init value with "
                          "predicate = true\n";
        }
        return false;
      }

      // Mark as executed for subsequent iterations
      phi_start_executed[op.getOperation()] = true;
      selection_success = true;
    } else {
      // Subsequent executions: select the operand with true predicate from ALL
      // inputs.
      bool found_valid_input = false;
      for (size_t i = 0; i < all_inputs.size(); ++i) {
        Value input = all_inputs[i];
        if (!value_to_predicated_data_map.count(input)) {
          continue;
        }
        auto input_data = value_to_predicated_data_map[input];
        if (input_data.predicate) {
          selected_input_data = input_data;
          found_valid_input = true;
          if (isVerboseMode()) {
            llvm::outs()
                << "[neura-interpreter]  ├─ Subsequent execution: Selected "
                   "input["
                << i << "] " << (i == 0 ? "(reserved)" : "(init)")
                << " with value = " << input_data.value
                << ", [pred = " << input_data.predicate << "]\n";
          }
          break;
        }
      }

      // If no valid input found, this is also an error.
      if (!found_valid_input) {
        if (isVerboseMode()) {
          llvm::errs() << "[neura-interpreter]  └─ Error: Subsequent execution "
                          "of phi_start requires at least one operand with "
                          "predicate = true\n";
        }
        return false;
      }

      selection_success = true;
    }

    // Logs input details in dataflow mode.
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  ├─ Input values:\n";
      llvm::outs() << "[neura-interpreter]  │  ├─ Reserved: ";
      if (value_to_predicated_data_map.count(reserved)) {
        auto &data = value_to_predicated_data_map[reserved];
        llvm::outs() << "value = " << data.value
                     << ", [pred = " << data.predicate
                     << ", is_reserve = " << data.is_reserve << "]\n";
      } else {
        llvm::outs() << "(not in map)\n";
      }

      if (value_to_predicated_data_map.count(init_value)) {
        auto &data = value_to_predicated_data_map[init_value];
        llvm::outs() << "value = " << data.value
                     << ", [pred = " << data.predicate << "]\n";
      } else {
        llvm::outs() << "(not in map)\n";
      }
    }
  }

  // Checks for changes
  bool is_updated = false;
  if (value_to_predicated_data_map.count(op.getResult())) {
    auto old_result = value_to_predicated_data_map[op.getResult()];
    is_updated = selected_input_data.isUpdatedComparedTo(old_result);
  } else {
    is_updated = true;
  }

  PredicatedData result = selected_input_data;
  result.is_updated = is_updated;
  result.is_reserve = false;
  value_to_predicated_data_map[op.getResult()] = result;

  if (isVerboseMode()) {
    if (!isDataflowMode()) {
      llvm::outs() << "[neura-interpreter]  └─ Result    : " << op.getResult()
                   << "\n";
      llvm::outs() << "[neura-interpreter]     └─ Value : " << result.value
                   << ", [Pred = " << result.predicate << "]\n";
    } else {
      llvm::outs() << "[neura-interpreter]  └─ Execution "
                   << (selection_success ? "succeeded" : "partially succeeded")
                   << " | Result: value = " << result.value
                   << ", pred = " << result.predicate
                   << ", is_updated = " << result.is_updated << "\n";
    }
  }

  return selection_success;
}

/**
 * @brief Handles the execution of a Neura phi operation (neura.phi),
 *        supporting both control flow and data flow modes.
 *
 * In control flow mode, the phi operation selects its result based on the
 * most recently visited predecessor block. It validates the block
 * relationships and ensures that the number of incoming values matches
 * the number of predecessors.
 *
 * In data flow mode, the phi operation merges inputs by selecting the first
 * input with a true predicate. If no valid input exists, it falls back to
 * the first input with a false predicate. The result is tracked to enable
 * propagation through the data flow network.
 *
 * @param op                             The neura.phi operation to handle
 * @param value_to_predicated_data_map   Reference to the map storing input
 *                                       values and where the result will be
 *                                       stored
 * @param current_block                  [ControlFlow only] The block
 *                                       containing the phi operation
 *                                       (nullptr in DataFlow mode)
 * @param last_visited_block             [ControlFlow only] The most
 * recently visited predecessor block (nullptr in DataFlow mode)
 * @return bool                          True if the phi is successfully
 *                                       executed; false if validation fails
 *                                       in control flow mode (always true
 * in data flow mode)
 */
bool handlePhiOp(
    neura::PhiOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map,
    Block *current_block = nullptr, Block *last_visited_block = nullptr) {
  if (isVerboseMode()) {
    if (!isDataflowMode()) {
      llvm::outs() << "[neura-interpreter]  Executing neura.phi:\n";
    } else {
      llvm::outs() << "[neura-interpreter]  Executing neura.phi(dataflow):\n";
    }
  }

  auto inputs = op.getInputs();
  size_t input_count = inputs.size();
  if (input_count == 0) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ Error: No inputs provided "
                      "(execution failed)\n";
    }
    return false; // No inputs is a failure in both modes.
  }

  // Stores the finally selected input data.
  PredicatedData selected_input_data;
  bool selection_success = false;

  // --------------------------
  // Mode-specific logic: Input selection and validation.
  // --------------------------
  if (!isDataflowMode()) {
    // ControlFlow mode: Validate required block parameters.
    if (!current_block || !last_visited_block) {
      if (isVerboseMode()) {
        llvm::errs() << "[neura-interpreter]  └─ ControlFlow mode requires "
                        "current_block and last_visited_block\n";
      }
      return false;
    }

    // ControlFlow mode: Get predecessors and validate count.
    auto predecessors_range = current_block->getPredecessors();
    std::vector<Block *> predecessors(predecessors_range.begin(),
                                      predecessors_range.end());
    size_t pred_count = predecessors.size();
    if (pred_count == 0) {
      if (isVerboseMode()) {
        llvm::errs() << "[neura-interpreter]  └─ neura.phi: Current block has "
                        "no predecessors\n";
      }
      return false;
    }

    // ControlFlow mode: Validate input count matches predecessor count.
    if (input_count != pred_count) {
      if (isVerboseMode()) {
        llvm::errs() << "[neura-interpreter]  └─ neura.phi: Input count ("
                     << input_count << ") != predecessor count (" << pred_count
                     << ")\n";
      }
      return false;
    }

    // ControlFlow mode: Finds index of last visited block among predecessors.
    size_t pred_index = 0;
    bool found = false;
    for (auto pred : predecessors) {
      if (pred == last_visited_block) {
        found = true;
        break;
      }
      ++pred_index;
    }
    if (!found) {
      if (isVerboseMode()) {
        llvm::errs() << "[neura-interpreter]  └─ neura.phi: Last visited block "
                        "not found in predecessors\n";
      }
      return false;
    }

    // ControlFlow mode: Validates index and retrieves selected input.
    if (pred_index >= input_count) {
      if (isVerboseMode()) {
        llvm::errs() << "[neura-interpreter]  └─ neura.phi: Invalid "
                        "predecessor index ("
                     << pred_index << ")\n";
      }
      return false;
    }
    Value selected_input = inputs[pred_index];
    if (!value_to_predicated_data_map.count(selected_input)) {
      if (isVerboseMode()) {
        llvm::errs() << "[neura-interpreter]  └─ neura.phi: Selected input not "
                        "found in value map\n";
      }
      return false;
    }
    selected_input_data = value_to_predicated_data_map[selected_input];
    selection_success = true;

    // ControlFlow mode: Log predecessor details.
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  ├─ Predecessor blocks ("
                   << pred_count << ")\n";
      for (size_t i = 0; i < pred_count; ++i) {
        if (i < pred_count - 1) {
          llvm::outs() << "[neura-interpreter]  │  ├─ [" << i << "]: "
                       << "Block@" << predecessors[i];
        } else {
          llvm::outs() << "[neura-interpreter]  │  └─ [" << i << "]: "
                       << "Block@" << predecessors[i];
        }
        if (i == pred_index) {
          llvm::outs() << " (→ current path)\n";
        } else {
          llvm::outs() << "\n";
        }
      }
    }

  } else { // DataFlow mode
    // DataFlow mode: Selects first valid input (with true predicate).
    bool found_valid_input = false;
    for (size_t i = 0; i < input_count; ++i) {
      Value input = inputs[i];
      if (!value_to_predicated_data_map.count(input)) {
        if (isVerboseMode()) {
          llvm::outs() << "[neura-interpreter]  ├─ Input [" << i
                       << "] not found, skipping\n";
        }
        continue;
      }
      auto input_data = value_to_predicated_data_map[input];
      if (input_data.predicate) {
        selected_input_data = input_data;
        found_valid_input = true;
        if (isVerboseMode()) {
          llvm::outs() << "[neura-interpreter]  ├─ Selected input [" << i
                       << "] (latest valid)\n";
        }
        break;
      }
    }

    // DataFlow mode: Falls back to the first input with a false predicate if
    // there are no valid inputs.
    if (!found_valid_input) {
      Value first_input = inputs[0];
      if (value_to_predicated_data_map.count(first_input)) {
        auto first_data = value_to_predicated_data_map[first_input];
        selected_input_data.value = first_data.value;
        selected_input_data.is_vector = first_data.is_vector;
        selected_input_data.vector_data = first_data.vector_data;
        selected_input_data.predicate = false;
        if (isVerboseMode()) {
          llvm::outs() << "[neura-interpreter]  ├─ No valid input, using first "
                          "input with pred=false\n";
        }
      } else {
        // Edge case: First input is undefined; initializes default values.
        selected_input_data.value = 0.0f;
        selected_input_data.predicate = false;
        selected_input_data.is_vector = false;
        selected_input_data.vector_data = {};
      }
    }
    selection_success =
        true; // DataFlow mode always considers selection successful.

    // DataFlow mode: Logs input values.
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  ├─ Input values (" << input_count
                   << ")\n";
      for (size_t i = 0; i < input_count; ++i) {
        Value input = inputs[i];
        if (value_to_predicated_data_map.count(input)) {
          auto input_data = value_to_predicated_data_map[input];
          const std::string prefix = (i < input_count - 1) ? "│ ├─" : "│ └─";
          llvm::outs() << "[neura-interpreter]  " << prefix << "[" << i << "]:"
                       << "value = " << input_data.value << ","
                       << "pred = " << input_data.predicate << "\n";
        } else {
          const std::string prefix = (i < input_count - 1) ? "│ ├─" : "│ └─";
          llvm::outs() << "[neura-interpreter]  " << prefix << "[" << i
                       << "]: <undefined>\n";
        }
      }
    }
  }

  // Checks for changes.
  bool is_updated = false;
  if (value_to_predicated_data_map.count(op.getResult())) {
    auto old_result = value_to_predicated_data_map[op.getResult()];
    is_updated = selected_input_data.isUpdatedComparedTo(old_result);
  } else {
    is_updated = true;
  }

  PredicatedData result = selected_input_data;
  result.is_updated = is_updated;
  result.is_reserve = false;
  value_to_predicated_data_map[op.getResult()] = result;

  if (isVerboseMode()) {
    if (!isDataflowMode()) {
      llvm::outs() << "[neura-interpreter]  └─ Result    : " << op.getResult()
                   << "\n";
      llvm::outs() << "[neura-interpreter]     └─ Value : " << result.value
                   << ", [Pred = " << result.predicate << "]\n";
    } else {
      llvm::outs() << "[neura-interpreter]  └─ Execution "
                   << (selection_success ? "succeeded" : "partially succeeded")
                   << " | Result: value = " << result.value
                   << ", pred = " << result.predicate
                   << ", is_updated = " << result.is_updated << "\n";
    }
  }

  return selection_success;
}

/**
 * @brief Handles the execution of a Neura reservation operation
 * (neura.reserve) by creating a placeholder value for future use.
 *
 * The reserve operation allocates a placeholder value with predefined initial
 * properties: a numeric value of 0.0f, a predicate set to false (initially
 * invalid), and the is_reserve flag set to indicate that this value is
 * reserved. It is typically used to allocate a value slot that will be
 * updated later with actual data during execution.
 *
 * @param op                             The neura.reserve operation to handle
 * @param value_to_predicated_data_map   Reference to the map where the
 * reserved placeholder will be stored, keyed by the operation’s result value
 * @return bool                          Always returns true, as reservation
 * is guaranteed to succeed
 */
bool handleReserveOp(
    neura::ReserveOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.reserve:\n";
  }
  Value result = op.getResult();

  auto it = value_to_predicated_data_map.find(result);
  if (it != value_to_predicated_data_map.end()) {
    it->second.is_reserve = true;

    if (isVerboseMode()) {
      llvm::outs()
          << "[neura-interpreter]  └─ Preserving existing placeholder: "
          << result << "\n";
      llvm::outs() << "[neura-interpreter]     ├─ Current value     : "
                   << it->second.value << "\n";
      llvm::outs() << "[neura-interpreter]     ├─ Current predicate : "
                   << it->second.predicate << "\n";
      llvm::outs() << "[neura-interpreter]     └─ Type              : "
                   << result.getType() << "\n";
    }
  } else {
    PredicatedData placeholder;
    placeholder.value = 0.0f; /* Initial value sets to 0.0f. */
    placeholder.predicate =
        false; /* Initially marked as invalid (predicate false). */
    placeholder.is_reserve =
        true; /* Flag to indicate this is a reserved placeholder. */

    value_to_predicated_data_map[result] = placeholder;

    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  └─ Created placeholder  : "
                   << result << "\n";
      llvm::outs() << "[neura-interpreter]     ├─ Initial value     : 0.0f\n";
      llvm::outs() << "[neura-interpreter]     ├─ Initial predicate : false\n";
      llvm::outs() << "[neura-interpreter]     └─ Type              : "
                   << result.getType() << "\n";
    }
  }

  return true;
}

/**
 * @brief Handles the execution of a Neura control move operation
 *        (neura.ctrl_mov), supporting both control flow and data flow modes.
 *
 * This function processes neura.ctrl_mov operations by copying data from a
 * source value to a reserved target placeholder, with behavior determined
 * by the CtrlMovMode parameter:
 * - In control flow mode, the source is unconditionally copied to the target
 *   after validating type matching, ensuring strict consistency. The
 * operation fails on critical validation errors (e.g., missing source/target,
 * type mismatch).
 * - In data flow mode, the copy occurs only if the source predicate is true.
 *   Updates are tracked via the `is_updated` flag, computed by comparing the
 *   new value with the target’s previous state, to propagate changes to
 *   dependent operations.
 *
 * Both modes validate that the source exists in the value map and that the
 * target is a reserved placeholder (created via neura.reserve). Vector and
 * scalar type consistency is preserved, with vector data copied only if
 * the source is a vector.
 *
 * @param op                             The neura.ctrl_mov operation to
 * handle
 * @param value_to_predicated_data_map   Reference to the map storing source
 *                                       and target values along with metadata
 *                                       (value, predicate, type flags)
 * @return bool                          True if the operation succeeds; false
 *                                       only for critical errors (e.g.,
 * invalid target) in control flow mode
 */
bool handleCtrlMovOp(
    neura::CtrlMovOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.ctrl_mov"
                 << (isDataflowMode() ? "(dataflow)" : "") << ":\n";
  }

  Value source = op.getValue();
  Value target = op.getTarget();

  if (!value_to_predicated_data_map.count(source)) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ Error: Source value not found "
                      "in value map\n";
    }
    return false;
  }

  if (!value_to_predicated_data_map.count(target) ||
      !value_to_predicated_data_map[target].is_reserve) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ Error: Target is not a reserve "
                      "placeholder\n";
    }
    return false;
  }

  const auto &source_data = value_to_predicated_data_map[source];
  auto &target_data = value_to_predicated_data_map[target];

  if (!isDataflowMode() && source.getType() != target.getType()) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ Error: Type mismatch (source="
                   << source.getType() << ", target = " << target.getType()
                   << ")\n";
    }
    return false;
  }

  const PredicatedData old_target_data = target_data;
  const bool should_update =
      isDataflowMode() ? (source_data.predicate == 1) : true;

  if (should_update) {
    target_data.value = source_data.value;
    target_data.predicate = source_data.predicate;
    target_data.is_vector = source_data.is_vector;
    if (source_data.is_vector) {
      target_data.vector_data = source_data.vector_data;
    }
  } else if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Skip update: Source predicate "
                    "invalid (pred="
                 << source_data.predicate << ")\n";
  }

  target_data.is_updated = target_data.isUpdatedComparedTo(old_target_data);

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Source: " << source
                 << ", value = " << source_data.value
                 << ", [pred = " << source_data.predicate << "]\n"
                 << "[neura-interpreter]  ├─ Target: " << target
                 << ", value = " << target_data.value
                 << ", [pred = " << target_data.predicate << "]\n"
                 << "[neura-interpreter]  └─ Updated (is_updated = "
                 << target_data.is_updated << ")\n";
  }

  return true;
}

/**
 * @brief Handles the execution of a Neura return operation (neura.return)
 *        by processing and outputting return values.
 *
 * This function processes Neura's return operations, which return zero or
 * more values from a function. It retrieves each return value from the
 * value map, validates its existence, and prints it in a human-readable
 * format in verbose mode. Scalar values are printed directly, while vector
 * values are formatted as a comma-separated list, with elements having an
 * invalid predicate displayed as 0.0f. If no return values are present,
 * the operation indicates a void return.
 *
 * @param op                             The neura.return operation to handle
 * @param value_to_predicated_data_map   Reference to the map storing the
 *                                       return values to be processed
 * @return bool                          True if all return values are
 * successfully processed; false if any value is missing from the value map
 */
bool handleNeuraReturnOp(
    neura::ReturnOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map,
    bool &has_valid_result) {
  has_valid_result = false;
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.return:\n";
  }

  auto return_values = op.getValues();
  // Handles void return (no values).
  if (return_values.empty()) {
    // Nothing to wait on, so a void return terminates on its first firing.
    has_valid_result = true;
    llvm::outs() << "[neura-interpreter]  → Output: (void)\n";
    return true;
  }

  // Collects and validates return values from the value map.
  std::vector<PredicatedData> results;
  for (Value val : return_values) {
    has_valid_result = true;
    if (!value_to_predicated_data_map.count(val)) {
      llvm::errs()
          << "[neura-interpreter]  └─ Return value not found in value map\n";
      return false;
    }
    results.push_back(value_to_predicated_data_map[val]);
    if (!value_to_predicated_data_map[val].predicate) {
      has_valid_result = false;
      break; // If any return value is invalid, do not terminate.
    }
  }

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Return values:\n";
    for (size_t i = 0; i < results.size(); ++i) {
      const auto &data = results[i];
      // Prints vector values with predicate check (0.0f if predicate is
      // false).
      if (data.is_vector) {
        llvm::outs() << "[neura-interpreter]  │  └─ vector = [";
        for (size_t j = 0; j < data.vector_data.size(); ++j) {
          float val = data.predicate ? data.vector_data[j] : 0.0f;
          llvm::outs() << llvm::format("%.6f", val);
          if (j != data.vector_data.size() - 1)
            llvm::outs() << ", ";
        }
        llvm::outs() << "]";
      } else {
        // Prints scalar value with predicate check (0.0f if predicate is
        // false).
        float val = data.predicate ? data.value : 0.0f;
        llvm::outs() << "[neura-interpreter]  │  └─"
                     << llvm::format("%.6f", val);
      }
      llvm::outs() << ", [pred = " << data.predicate << "]\n";
    }
    llvm::outs()
        << "[neura-interpreter]  └─ Execution terminated successfully\n";
  }

  return true;
}

/**
 * @brief Handles the execution of a Neura conditional grant operation
 *        (neura.grant_predicate) by updating a value's predicate based on
 *        a new condition.
 *
 * This function processes Neura's grant_predicate operations, which take
 * exactly two operands: a source value and a new predicate value. It updates
 * the source's predicate to be the logical AND of the source's original
 * predicate, the new predicate's validity, and whether the new predicate
 * value is non-zero (true). The numeric value is retained, while the
 * computed predicate is applied. Errors are returned for invalid operand
 * counts or missing operands in the value map.
 *
 * @param op                             The neura.grant_predicate operation
 * to handle
 * @param value_to_predicated_data_map   Reference to the map where the
 * updated result will be stored, keyed by the operation's result value
 * @return bool                          True if the operation is successfully
 *                                       executed; false if operands are
 * invalid or missing from the value map
 */
bool handleGrantPredicateOp(
    neura::GrantPredicateOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.grant_predicate:\n";
  }

  if (op.getOperation()->getNumOperands() != 2) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ neura.grant_predicate expects "
                      "exactly 2 operands (value, new_predicate)\n";
    }
    return false;
  }

  if (!value_to_predicated_data_map.count(op.getValue()) ||
      !value_to_predicated_data_map.count(op.getPredicate())) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ Error: Source or new predicate "
                      "not found in value_to_predicated_data_map\n";
    }
    return false;
  }

  auto source = value_to_predicated_data_map[op.getValue()];
  auto new_pred = value_to_predicated_data_map[op.getPredicate()];

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Operand\n";
    llvm::outs() << "[neura-interpreter]  │  ├─ Source: value = "
                 << source.value << ", [pred = " << source.predicate << "]\n";
    llvm::outs() << "[neura-interpreter]  │  └─ New predicate: value = "
                 << new_pred.value << ", [pred = " << new_pred.predicate
                 << "]\n";
  }
  // Evaluates new predicate (non-zero value = true) and computes combined
  // result predicate.
  bool is_new_pred_true = (new_pred.value != 0.0f);
  bool result_predicate =
      source.predicate && new_pred.predicate && is_new_pred_true;

  PredicatedData result = source;
  result.predicate = result_predicate;
  result.is_vector = source.is_vector;

  if (isVerboseMode()) {
    std::string grant_status =
        result_predicate ? "Granted access" : "Denied access (predicate false)";
    llvm::outs() << "[neura-interpreter]  ├─ " << grant_status << "\n";
    llvm::outs() << "[neura-interpreter]  └─ Result: value = " << result.value
                 << ", [pred = " << result_predicate << "]\n";
  }

  value_to_predicated_data_map[op.getResult()] = result;
  return true;
}

/**
 * @brief Handles the execution of a Neura one-time grant operation
 *        (neura.grant_once) by granting validity to a value exactly once.
 *
 * This function processes Neura's grant_once operations, which take either
 * a source value operand or a constant value attribute (but not both). It
 * grants validity (sets predicate to true) on the first execution, and denies
 * validity (sets predicate to false) on all subsequent executions. The
 * numeric value is retained, while the one-time predicate is applied. Errors
 * are returned for invalid operand/attribute combinations or unsupported
 * constant types.
 *
 * @param op                             The neura.grant_once operation to
 * handle
 * @param value_to_predicated_data_map   Reference to the map where the result
 *                                       will be stored, keyed by the
 * operation's result value
 * @return bool                          True if the operation is successfully
 *                                       executed; false for invalid inputs
 *                                       or unsupported types
 */
bool handleGrantOnceOp(
    neura::GrantOnceOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.grant_once:\n";
  }
  // Checks if either a value operand or constant attribute is provided.
  bool has_value = op.getValue() != nullptr;
  bool has_constant = op.getConstantValue().has_value();

  if (has_value == has_constant) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ grant_once requires exactly one "
                      "of (value operand, constant_value attribute)\n";
    }
    return false;
  }

  PredicatedData source;
  if (has_value) {
    Value input_value = op.getValue();
    if (!value_to_predicated_data_map.count(input_value)) {
      if (isVerboseMode()) {
        llvm::errs() << "[neura-interpreter]  └─ Source value not found in "
                        "value_to_predicated_data_map\n";
      }
      return false;
    }
    source = value_to_predicated_data_map[input_value];

    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  ├─ Operand\n";
      llvm::outs() << "[neura-interpreter]  │  └─ Source value: "
                   << source.value << ", [pred = " << source.predicate << "]\n";
    }
  } else {
    // Extracts and converts constant value from attribute.
    Attribute constant_attr = op.getConstantValue().value();
    if (auto int_attr = mlir::dyn_cast<IntegerAttr>(constant_attr)) {
      source.value = int_attr.getInt();
      source.predicate = false;
      source.is_vector = false;

    } else if (auto float_attr = mlir::dyn_cast<FloatAttr>(constant_attr)) {
      source.value = float_attr.getValueAsDouble();
      source.predicate = false;
      source.is_vector = false;
    } else {
      if (isVerboseMode()) {
        llvm::errs()
            << "[neura-interpreter]  └─ Unsupported constant_value type\n";
      }
      return false;
    }

    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  ├─ Constant value: " << source.value
                   << "\n";
    }
  }
  // Tracks if this operation has already granted access (static to persist
  // across calls).
  static llvm::DenseMap<Operation *, bool> granted;
  bool has_granted = granted[op.getOperation()];
  bool result_predicate = !has_granted;

  if (!has_granted) {
    granted[op.getOperation()] = true;
    if (isVerboseMode()) {
      llvm::outs()
          << "[neura-interpreter]  ├─ First access - granting predicate\n";
    }
  } else {
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  ├─ Subsequent access - denying "
                      "predicate\n";
    }
  }

  PredicatedData result = source;
  result.predicate = result_predicate;
  result.is_vector = source.is_vector;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  └─ Result: value = " << result.value
                 << ", [pred = " << result_predicate << "]\n";
  }

  value_to_predicated_data_map[op.getResult()] = result;
  return true;
}

/**
 * @brief Handles the execution of a Neura unconditional grant operation
 *        (neura.grant_always) by unconditionally validating a value's
 * predicate.
 *
 * This function processes Neura's grant_always operations, which take exactly
 * one operand (a source value) and return a copy of that value with its
 * predicate set to true, regardless of the original predicate. It effectively
 * "grants" validity unconditionally. Errors are returned if the operand count
 * is not exactly one.
 *
 * @param op                             The neura.grant_always operation to
 * handle
 * @param value_to_predicated_data_map   Reference to the map where the
 * granted result will be stored, keyed by the operation's result value
 * @return bool                          True if the operation is successfully
 *                                       executed; false if the operand count
 *                                       is invalid
 */
bool handleGrantAlwaysOp(
    neura::GrantAlwaysOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.grant_always:\n";
  }

  if (op.getOperation()->getNumOperands() != 1) {
    if (isVerboseMode()) {
      llvm::errs() << "[neura-interpreter]  └─ neura.grant_always expects "
                      "exactly 1 operand (value)\n";
    }
    return false;
  }

  auto source = value_to_predicated_data_map[op.getValue()];
  // Sets the result predicate to true unconditionally.
  bool result_predicate = true;
  PredicatedData result = source;
  result.predicate = result_predicate;
  result.is_vector = source.is_vector;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ Operand\n";
    llvm::outs() << "[neura-interpreter]  │  └─ Source value: " << source.value
                 << ", [pred = " << source.predicate << "]\n";
    llvm::outs()
        << "[neura-interpreter]  ├─ Granting predicate unconditionally\n";
    llvm::outs() << "[neura-interpreter]  └─ Result: value = " << result.value
                 << ", [pred = " << result_predicate << "]\n";
  }

  value_to_predicated_data_map[op.getResult()] = result;
  return true;
}


/**
 * @brief Handles the execution of a Neura yield operation (neura.yield),
 *        the mandatory region terminator for neura.kernel and neura.fused_op.
 *
 * neura.yield marks the end of a kernel region. In the mapped IR, it carries
 * no operands and no results (the kernel is void — output is written via
 * neura.store). It is a no-op for the interpreter: actual function termination
 * is signaled by neura.return_void, not by neura.yield.
 *
 * @param op     The neura.yield operation to handle
 * @return bool  Always true; this operation cannot fail
 */
bool handleYieldOp(neura::YieldOp op) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.yield\n";
  }
  return true;
}

/**
 * @brief Resolves the element that a configured (memref base + constants)
 * neura.load/neura.store accesses on its current firing, and advances the
 * op's firing count. The k-th firing accesses element constants[k] of the
 * kernel input buffer bound to `address`. The dynamic-address and
 * absolute-address forms are not implemented and are rejected.
 *
 * @param op        The neura.load or neura.store being executed
 * @param address   The op's address operand (null if absent)
 * @param op_name   Op name for diagnostics
 * @param offset    Out param: the accessed element offset
 * @param firing    Out param: the zero-based index of this firing
 * @return int64_t* The accessed element, or nullptr (with a diagnostic) on
 * failure
 */
int64_t *resolveConfiguredElement(Operation *op, Value address,
                                  StringRef op_name, int64_t &offset,
                                  int &firing) {
  auto constants = op->getAttrOfType<DenseI64ArrayAttr>("constants");
  if (!address || !constants) {
    llvm::errs() << "[neura-interpreter]  " << op_name
                 << ": only the memref + constants form is implemented\n";
    return nullptr;
  }

  if (!current_kernel_memory_map ||
      !current_kernel_memory_map->count(address)) {
    llvm::errs() << "[neura-interpreter]  " << op_name
                 << ": address operand is not a bound kernel memref input\n";
    return nullptr;
  }

  int &firing_count = current_op_firing_count[op];
  if (firing_count >= static_cast<int>(constants.size())) {
    llvm::errs() << "[neura-interpreter]  " << op_name
                 << ": fired more times than its constants array has "
                    "entries\n";
    return nullptr;
  }

  firing = firing_count++;
  offset = constants[firing];
  MemoryBuffer &buffer = (*current_kernel_memory_map)[address];
  if (offset < 0 || static_cast<size_t>(offset) >= buffer.size()) {
    llvm::errs() << "[neura-interpreter]  " << op_name << ": offset " << offset
                 << " is out of bounds for a " << buffer.size()
                 << "-element buffer\n";
    return nullptr;
  }
  return &buffer[offset];
}

/**
 * @brief Handles the configured form of neura.load (memref base +
 * constants), which reads one kernel input element per firing.
 *
 * @param op                             The neura.load operation to handle
 * @param value_to_predicated_data_map   Reference to the map where the
 * loaded value will be stored
 * @return bool                          True on success; false otherwise
 */
bool handleLoadOp(
    neura::LoadOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.load:\n";
  }

  int64_t offset = 0;
  int firing = 0;
  int64_t *element =
      resolveConfiguredElement(op, op.getAddr(), "neura.load", offset, firing);
  if (!element) {
    return false;
  }

  PredicatedData result;
  result.value = static_cast<float>(*element);
  result.predicate = true;
  result.is_vector = false;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  └─ Loaded element " << offset
                 << " (firing #" << firing << ") = " << result.value << "\n";
  }

  value_to_predicated_data_map[op.getResult()] = result;
  return true;
}

/**
 * @brief Handles the configured form of neura.store (memref base +
 * constants), which writes one kernel input element per firing.
 *
 * @param op                             The neura.store operation to handle
 * @param value_to_predicated_data_map   Reference to the map holding the
 * value to store
 * @return bool                          True on success; false otherwise
 */
bool handleStoreOp(
    neura::StoreOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.store:\n";
  }

  int64_t offset = 0;
  int firing = 0;
  // In this form the only operand is the address, so getValue() is wrong.
  if (op->hasAttr("lhs_value")) {
    llvm::errs() << "[neura-interpreter]  neura.store: the folded-value "
                    "(lhs_value) form is not supported\n";
    return false;
  }
  int64_t *element =
      resolveConfiguredElement(op, op.getAddr(), "neura.store", offset, firing);
  if (!element) {
    return false;
  }

  // Like VectorCGRA's STR_CONST, a store whose value is invalid does not
  // write memory, but it still uses up its constants[k] slot.
  const PredicatedData &value = value_to_predicated_data_map[op.getValue()];
  if (!value.predicate) {
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  └─ Skipped element " << offset
                   << " (firing #" << firing << "): predicate is false\n";
    }
    return true;
  }

  *element = static_cast<int64_t>(value.value);

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  └─ Stored element " << offset
                 << " (firing #" << firing << ") = " << *element << "\n";
  }
  return true;
}

/**
 * @brief Resolves neura.mac's stationary multiplicand the same way as
 * GenerateCodePass's encodeConfiguredOperands: evaluates the enclosing
 * kernel's kernel_metadata.template.stationary.map at the MAC's
 * placement {x, y} and reads that element (row-major) of the stationary
 * kernel input. The interpreter runs the unmapped kernel form, so the Tile
 * coordinates come from placement instead of mapping_locs.
 *
 * @param op          The neura.mac operation being resolved
 * @param out_value   Out param: the resolved element, on success
 * @return bool       False (with a diagnostic) if the metadata, placement,
 * or map does not resolve to an in-bounds element
 */
bool resolveStationaryValue(neura::MacOp op, int64_t &out_value) {
  if (!current_kernel) {
    llvm::errs() << "[neura-interpreter]  neura.mac: not inside a kernel\n";
    return false;
  }

  auto metadata =
      current_kernel->getAttrOfType<DictionaryAttr>("kernel_metadata");
  auto template_metadata =
      metadata ? metadata.getAs<DictionaryAttr>("template") : DictionaryAttr{};
  auto stationary = template_metadata
                        ? template_metadata.getAs<DictionaryAttr>("stationary")
                        : DictionaryAttr{};
  auto kernel_input_attr = stationary
                               ? stationary.getAs<IntegerAttr>("kernel_input")
                               : IntegerAttr{};
  auto map_attr =
      stationary ? stationary.getAs<AffineMapAttr>("map") : AffineMapAttr{};
  if (!kernel_input_attr || !map_attr) {
    llvm::errs() << "[neura-interpreter]  neura.mac: kernel is missing "
                    "kernel_metadata.template.stationary\n";
    return false;
  }

  auto placement = op->getAttrOfType<DictionaryAttr>("placement");
  auto x_attr = placement ? placement.getAs<IntegerAttr>("x") : IntegerAttr{};
  auto y_attr = placement ? placement.getAs<IntegerAttr>("y") : IntegerAttr{};
  if (!x_attr || !y_attr) {
    llvm::errs()
        << "[neura-interpreter]  neura.mac: missing placement = {x, y}\n";
    return false;
  }

  int64_t kernel_input_index = kernel_input_attr.getInt();
  auto inputs = current_kernel.getInputs();
  if (kernel_input_index < 0 ||
      static_cast<size_t>(kernel_input_index) >= inputs.size()) {
    llvm::errs() << "[neura-interpreter]  neura.mac: stationary kernel_input "
                    "index out of range\n";
    return false;
  }

  auto memref_type = dyn_cast<MemRefType>(inputs[kernel_input_index].getType());
  if (!memref_type) {
    llvm::errs() << "[neura-interpreter]  neura.mac: stationary kernel_input "
                    "is not a memref\n";
    return false;
  }

  Value stationary_block_arg =
      current_kernel.getBody().front().getArgument(kernel_input_index);
  if (!current_kernel_memory_map ||
      !current_kernel_memory_map->count(stationary_block_arg)) {
    llvm::errs() << "[neura-interpreter]  neura.mac: stationary memref has no "
                    "bound buffer\n";
    return false;
  }
  MemoryBuffer &buffer = (*current_kernel_memory_map)[stationary_block_arg];

  AffineMap map = map_attr.getValue();
  if (map.getNumDims() != 2 || map.getNumSymbols() != 0) {
    llvm::errs() << "[neura-interpreter]  neura.mac: stationary map must have "
                    "two dimensions (x, y) and no symbols\n";
    return false;
  }

  Type index_type = IndexType::get(op->getContext());
  SmallVector<Attribute> indices;
  if (failed(map.constantFold({IntegerAttr::get(index_type, x_attr.getInt()),
                               IntegerAttr::get(index_type, y_attr.getInt())},
                              indices)) ||
      indices.size() != static_cast<size_t>(memref_type.getRank())) {
    llvm::errs() << "[neura-interpreter]  neura.mac: stationary map failed to "
                    "resolve placement ("
                 << x_attr.getInt() << ", " << y_attr.getInt() << ")\n";
    return false;
  }

  int64_t offset = 0;
  for (auto [attribute, size] : llvm::zip(indices, memref_type.getShape())) {
    auto index = dyn_cast<IntegerAttr>(attribute);
    if (!index || index.getInt() < 0 || index.getInt() >= size) {
      llvm::errs() << "[neura-interpreter]  neura.mac: stationary element is "
                      "outside its memref\n";
      return false;
    }
    offset = offset * size + index.getInt();
  }

  out_value = buffer[offset];
  return true;
}

/**
 * @brief Handles neura.mac: result = input0 * stationary + input1 and
 * forwarded = input0. An absent input1 counts as 0.
 *
 * @param op                             The neura.mac operation to handle
 * @param value_to_predicated_data_map   Reference to the map holding the
 * operands and receiving both results
 * @return bool                          True on success; false otherwise
 */
bool handleMacOp(
    neura::MacOp op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Executing neura.mac:\n";
  }

  PredicatedData input0 = value_to_predicated_data_map[op.getInput0()];
  float input1_value = 0.0f;
  bool input1_predicate = true;
  if (Value input1 = op.getInput1()) {
    input1_value = value_to_predicated_data_map[input1].value;
    input1_predicate = value_to_predicated_data_map[input1].predicate;
  }

  int64_t stationary_value = 0;
  if (!resolveStationaryValue(op, stationary_value)) {
    return false;
  }

  PredicatedData result;
  result.value =
      input0.value * static_cast<float>(stationary_value) + input1_value;
  result.predicate = input0.predicate && input1_predicate;
  result.is_vector = false;

  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  ├─ input0 = " << input0.value
                 << ", stationary = " << stationary_value
                 << ", input1 = " << input1_value << "\n";
    llvm::outs() << "[neura-interpreter]  └─ result = " << result.value
                 << ", forwarded = " << input0.value << "\n";
  }

  value_to_predicated_data_map[op.getResult()] = result;
  value_to_predicated_data_map[op.getForwarded()] = input0;
  return true;
}

/**
 * @brief Generic operation handling function that unifies type checking for
 * both execution modes
 *
 * Processes core logic for all operation types and returns handling results.
 * This function abstracts the common operation processing logic while
 * accommodating mode-specific requirements through optional parameters for
 * control flow information.
 *
 * @param op                              The operation to process
 * @param value_to_predicated_data_map    Reference to map storing predicated
 * data for values
 * @param current_block                   Pointer to current block (control
 * flow mode only)
 * @param last_visited_block              Pointer to previously visited block
 * (control flow mode only)
 * @return OperationHandleResult          Structure containing processing
 * status and control flags
 */
OperationHandleResult handleOperation(
    Operation *op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map,
    Block **current_block = nullptr, Block **last_visited_block = nullptr) {
  OperationHandleResult result{true, false, false};

  if (auto const_op = dyn_cast<mlir::arith::ConstantOp>(op)) {
    result.success =
        handleArithConstantOp(const_op, value_to_predicated_data_map);
  } else if (auto const_op = dyn_cast<neura::ConstantOp>(op)) {
    result.success =
        handleNeuraConstantOp(const_op, value_to_predicated_data_map);
  } else if (auto mov_op = dyn_cast<neura::DataMovOp>(op)) {
    value_to_predicated_data_map[mov_op.getResult()] =
        value_to_predicated_data_map[mov_op.getOperand()];
  } else if (auto add_op = dyn_cast<neura::AddOp>(op)) {
    result.success = handleAddOp(add_op, value_to_predicated_data_map);
  } else if (auto sub_op = dyn_cast<neura::SubOp>(op)) {
    result.success = handleSubOp(sub_op, value_to_predicated_data_map);
  } else if (auto fadd_op = dyn_cast<neura::FAddOp>(op)) {
    result.success = handleFAddOp(fadd_op, value_to_predicated_data_map);
  } else if (auto fsub_op = dyn_cast<neura::FSubOp>(op)) {
    result.success = handleFSubOp(fsub_op, value_to_predicated_data_map);
  } else if (auto fmul_op = dyn_cast<neura::FMulOp>(op)) {
    result.success = handleFMulOp(fmul_op, value_to_predicated_data_map);
  } else if (auto fdiv_op = dyn_cast<neura::FDivOp>(op)) {
    result.success = handleFDivOp(fdiv_op, value_to_predicated_data_map);
  } else if (auto fmax_op = dyn_cast<neura::FMaxOp>(op)) {
    result.success = handleFMaxOp(fmax_op, value_to_predicated_data_map);
  } else if (auto fmin_op = dyn_cast<neura::FMinOp>(op)) {
    result.success = handleFMinOp(fmin_op, value_to_predicated_data_map);
  } else if (auto vfmul_op = dyn_cast<neura::VFMulOp>(op)) {
    result.success = handleVFMulOp(vfmul_op, value_to_predicated_data_map);
  } else if (auto fadd_fadd_op = dyn_cast<neura::FAddFAddOp>(op)) {
    result.success =
        handleFAddFAddOp(fadd_fadd_op, value_to_predicated_data_map);
  } else if (auto fmul_fadd_op = dyn_cast<neura::FMulFAddOp>(op)) {
    result.success =
        handleFMulFAddOp(fmul_fadd_op, value_to_predicated_data_map);
  } else if (auto ret_op = dyn_cast<func::ReturnOp>(op)) {
    bool has_valid_result = false;
    result.success = handleFuncReturnOp(ret_op, value_to_predicated_data_map,
                                        has_valid_result);
    if (isDataflowMode()) {
      result.is_terminated = has_valid_result;
    } else {
      result.is_terminated = true;
    }
  } else if (auto fcmp_op = dyn_cast<neura::FCmpOp>(op)) {
    result.success = handleFCmpOp(fcmp_op, value_to_predicated_data_map);
  } else if (auto icmp_op = dyn_cast<neura::ICmpOp>(op)) {
    result.success = handleICmpOp(icmp_op, value_to_predicated_data_map);
  } else if (auto or_op = dyn_cast<neura::OrOp>(op)) {
    result.success = handleOrOp(or_op, value_to_predicated_data_map);
  } else if (auto fexp2_op = dyn_cast<neura::FExp2Op>(op)) {
    result.success = handleFExp2Op(fexp2_op, value_to_predicated_data_map);
  } else if (auto not_op = dyn_cast<neura::NotOp>(op)) {
    result.success = handleNotOp(not_op, value_to_predicated_data_map);
  } else if (auto sel_op = dyn_cast<neura::SelOp>(op)) {
    result.success = handleSelOp(sel_op, value_to_predicated_data_map);
  } else if (auto cast_op = dyn_cast<neura::CastOp>(op)) {
    result.success = handleCastOp(cast_op, value_to_predicated_data_map);
  } else if (auto gep_op = dyn_cast<neura::GEP>(op)) {
    result.success = handleGEPOp(gep_op, value_to_predicated_data_map);
  } else if (auto br_op = dyn_cast<neura::Br>(op)) {
    // Branch operations only need block handling in control flow mode.
    if (current_block && last_visited_block) {
      result.success = handleBrOp(br_op, value_to_predicated_data_map,
                                  *current_block, *last_visited_block);
      result.is_branch = true; // Marks as branch to reset index.
    } else {
      result.success = false;
    }
  } else if (auto cond_br_op = dyn_cast<neura::CondBr>(op)) {
    if (current_block && last_visited_block) {
      result.success = handleCondBrOp(cond_br_op, value_to_predicated_data_map,
                                      *current_block, *last_visited_block);
      result.is_branch = true;
    } else {
      result.success = false;
    }
  } else if (auto phi_op = dyn_cast<neura::PhiOp>(op)) {
    // Phi operations need block information in control flow mode, but not in
    // data flow.
    if (current_block && last_visited_block) {
      result.success = handlePhiOp(phi_op, value_to_predicated_data_map,
                                   *current_block, *last_visited_block);
    } else {
      result.success = handlePhiOp(phi_op, value_to_predicated_data_map);
    }
  } else if (auto phi_start_op = dyn_cast<neura::PhiStartOp>(op)) {
    // PhiStart operations need block information in control flow mode, but
    // not in data flow.
    if (current_block && last_visited_block) {
      result.success =
          handlePhiStartOp(phi_start_op, value_to_predicated_data_map,
                           *current_block, *last_visited_block);
    } else {
      result.success =
          handlePhiStartOp(phi_start_op, value_to_predicated_data_map);
    }
  } else if (auto reserve_op = dyn_cast<neura::ReserveOp>(op)) {
    result.success = handleReserveOp(reserve_op, value_to_predicated_data_map);
  } else if (auto ctrl_mov_op = dyn_cast<neura::CtrlMovOp>(op)) {
    result.success = handleCtrlMovOp(ctrl_mov_op, value_to_predicated_data_map);
  } else if (auto return_op = dyn_cast<neura::ReturnOp>(op)) {
    bool has_valid_result = false;
    result.success = handleNeuraReturnOp(
        return_op, value_to_predicated_data_map, has_valid_result);
    if (isDataflowMode()) {
      result.is_terminated = has_valid_result;
    } else {
      result.is_terminated = true;
    }
  } else if (auto grant_pred_op = dyn_cast<neura::GrantPredicateOp>(op)) {
    result.success =
        handleGrantPredicateOp(grant_pred_op, value_to_predicated_data_map);
  } else if (auto grant_once_op = dyn_cast<neura::GrantOnceOp>(op)) {
    result.success =
        handleGrantOnceOp(grant_once_op, value_to_predicated_data_map);
  } else if (auto grant_always_op = dyn_cast<neura::GrantAlwaysOp>(op)) {
    result.success =
        handleGrantAlwaysOp(grant_always_op, value_to_predicated_data_map);
  } else if (auto yield_op = dyn_cast<neura::YieldOp>(op)) {
    result.success = handleYieldOp(yield_op);
  } else if (auto load_op = dyn_cast<neura::LoadOp>(op)) {
    result.success = handleLoadOp(load_op, value_to_predicated_data_map);
  } else if (auto store_op = dyn_cast<neura::StoreOp>(op)) {
    result.success = handleStoreOp(store_op, value_to_predicated_data_map);
  } else if (auto mac_op = dyn_cast<neura::MacOp>(op)) {
    result.success = handleMacOp(mac_op, value_to_predicated_data_map);
  } else if (auto kernel_op = dyn_cast<neura::KernelOp>(op)) {
    result.success = runKernel(kernel_op, value_to_predicated_data_map);
  } else {
    llvm::errs() << "[neura-interpreter]  Unhandled op: ";
    op->print(llvm::errs());
    llvm::errs() << "\n";
    result.success = false;
  }

  return result;
}

/**
 * @brief Executes a single operation in data flow mode with update
 * propagation
 *
 * Processes the operation using the generic handler, then checks for value
 * updates and propagates changes to dependent operations. This function
 * contains data flow specific logic for dependency management and pending
 * operation queue updates.
 *
 * @param op                              The operation to execute
 * @param value_to_predicated_data_map    Reference to map storing predicated
 * data for valuess
 * @param next_pending_operation_queue    Queue to receive dependent
 * operations needing processing
 * @return bool                           True if operation executed
 * successfully, false otherwise
 */
bool executeOperation(
    Operation *op,
    llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map,
    bool &should_terminate) {
  // Saves current values to detect updates after execution.
  llvm::DenseMap<Value, PredicatedData> old_values;
  for (Value result : op->getResults()) {
    if (value_to_predicated_data_map.count(result)) {
      old_values[result] = value_to_predicated_data_map[result];
    }
  }

  // Special handling for neura.ctrl_mov target updates.
  Value ctrl_mov_target;
  if (auto ctrl_mov_op = dyn_cast<neura::CtrlMovOp>(op)) {
    ctrl_mov_target = ctrl_mov_op.getTarget();
    if (value_to_predicated_data_map.count(ctrl_mov_target)) {
      old_values[ctrl_mov_target] =
          value_to_predicated_data_map[ctrl_mov_target];
    }
  }

  // Processes the operation using the generic handler (no block info needed
  // for data flow).
  auto handle_result = handleOperation(op, value_to_predicated_data_map);
  if (!handle_result.success) {
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  Operation failed, no propagation\n";
    }
    return false;
  }

  if (handle_result.is_terminated) {
    should_terminate = true;
    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  Termination signal received\n";
    }
  }

  for (Value result : op->getResults()) {
    if (!value_to_predicated_data_map.count(result)) {
      continue;
    }

    PredicatedData &new_data = value_to_predicated_data_map[result];
    if (!old_values.count(result) ||
        old_values[result].isUpdatedComparedTo(new_data)) {
      new_data.is_updated = true;

      if (isVerboseMode()) {
        llvm::outs() << "[neura-interpreter]  Result updated: " << result
                     << ", value = " << new_data.value
                     << ", [pred = " << new_data.predicate << "]\n";
      }
    }
  }

  // Special handling for neura.ctrl_mov target updates.
  if (ctrl_mov_target.getImpl() &&
      value_to_predicated_data_map.count(ctrl_mov_target)) {
    PredicatedData &target_data = value_to_predicated_data_map[ctrl_mov_target];

    if (!old_values.count(ctrl_mov_target) ||
        old_values[ctrl_mov_target].isUpdatedComparedTo(target_data)) {
      target_data.is_updated = true;

      if (isVerboseMode()) {
        llvm::outs() << "[neura-interpreter]  CtrlMov target updated: "
                     << ctrl_mov_target << ", value = " << target_data.value
                     << ", [pred = " << target_data.predicate << "]\n";
      }
    }
  }

  return true;
}

/**
 * @brief Collects the values that keep their state across dataflow passes:
 * neura.reserve results, and neura.constant/neura.grant_once results.
 */
void collectPersistentValues(const std::vector<Operation *> &op_seq,
                             llvm::DenseSet<Value> &reserve_values,
                             llvm::DenseSet<Value> &constant_values) {
  for (Operation *op : op_seq) {
    if (auto reserve_op = dyn_cast<neura::ReserveOp>(op)) {
      reserve_values.insert(reserve_op.getResult());
    } else if (isa<neura::ConstantOp, neura::GrantOnceOp>(op)) {
      constant_values.insert(op->getResult(0));
    }
  }
}

/**
 * @brief Prepares values for the next dataflow pass: every value except the
 * reserve and constant values becomes not updated, with a false predicate.
 */
void resetValuesForNextPass(llvm::DenseMap<Value, PredicatedData> &value_map,
                            const llvm::DenseSet<Value> &reserve_values,
                            const llvm::DenseSet<Value> &constant_values) {
  for (auto &entry : value_map) {
    if (reserve_values.count(entry.first) ||
        constant_values.count(entry.first)) {
      continue;
    }
    entry.second.is_updated = false;
    entry.second.predicate = false;
  }
}

/**
 * @brief Runs a block as a dataflow graph for a fixed number of passes. Each
 * pass uses the same schedule as the dataflow loop in run(), but the block
 * ends after `trip_count` passes instead of at a return, because kernel
 * bodies end in neura.yield.
 *
 * @param body         The block to execute
 * @param value_map    Predicated-data map for the block's values
 * @param trip_count   Number of passes (>= 1)
 * @return bool        True if every operation executed successfully
 */
bool runDataflowRegion(Block &body,
                       llvm::DenseMap<Value, PredicatedData> &value_map,
                       int trip_count) {
  std::vector<Operation *> op_seq;
  for (Operation &op : body.getOperations()) {
    op_seq.emplace_back(&op);
  }

  llvm::DenseSet<Value> reserve_values;
  llvm::DenseSet<Value> constant_values;
  collectPersistentValues(op_seq, reserve_values, constant_values);
  // The block's arguments are bound once, before the first pass, so they
  // must stay valid on every pass.
  for (BlockArgument argument : body.getArguments()) {
    constant_values.insert(argument);
  }

  DependencyGraph dependency_graph;
  dependency_graph.build(op_seq);

  for (int pass = 0; pass < trip_count; ++pass) {
    if (pass > 0) {
      resetValuesForNextPass(value_map, reserve_values, constant_values);
      dependency_graph.resetForNextIteration();
    }

    std::vector<Operation *> ready_to_execute_ops =
        dependency_graph.getReadyToExecuteOperations();
    while (!ready_to_execute_ops.empty()) {
      std::vector<Operation *> next_ready_to_execute_ops;
      for (Operation *op : ready_to_execute_ops) {
        // Kernel bodies have no return, so this is never set.
        bool should_terminate = false;
        if (!executeOperation(op, value_map, should_terminate)) {
          return false;
        }

        dependency_graph.updateAfterExecution(op);
        for (Operation *dependent :
             dependency_graph.getReadyToExecuteConsumerOperations(op)) {
          if (dependency_graph.canExecute(dependent) &&
              llvm::find(next_ready_to_execute_ops, dependent) ==
                  next_ready_to_execute_ops.end()) {
            next_ready_to_execute_ops.push_back(dependent);
          }
        }
      }
      ready_to_execute_ops = std::move(next_ready_to_execute_ops);
    }

    if (dependency_graph.hasUnexecutedOperations()) {
      llvm::errs() << "[neura-interpreter]  neura.kernel: some operations "
                      "never became ready to execute\n";
      return false;
    }
  }

  return true;
}

/**
 * @brief Allocates the row-major buffer for a memref-typed kernel input and
 * fills it from the input's --memory-in entry, or with zeros if the input has
 * no entry.
 *
 * @param memref_type   The kernel input's memref type
 * @param input_index   The kernel input index, for diagnostics
 * @param init_values   The input's --memory-in entry, or null
 * @param buffer        Out param: the allocated buffer
 * @return bool         False (with a diagnostic) if the memref type or the
 * entry is not supported
 */
bool allocateMemoryBuffer(MemRefType memref_type, unsigned input_index,
                          const std::vector<int64_t> *init_values,
                          MemoryBuffer &buffer) {
  // Same restriction as the compiler's configured memory operands.
  if (!memref_type.hasStaticShape() || !memref_type.getLayout().isIdentity() ||
      !memref_type.getElementType().isInteger(32)) {
    llvm::errs() << "[neura-interpreter]  neura.kernel: memref inputs must "
                    "be static identity-layout i32 memrefs\n";
    return false;
  }

  buffer.assign(memref_type.getNumElements(), 0);
  if (!init_values) {
    return true;
  }

  if (init_values->size() != buffer.size()) {
    llvm::errs() << "[neura-interpreter]  neura.kernel: --memory-in entry for "
                    "input #"
                 << input_index << " has " << init_values->size()
                 << " elements, expected " << buffer.size() << "\n";
    return false;
  }
  for (auto [index, value] : llvm::enumerate(*init_values)) {
    if (value < INT32_MIN || value > INT32_MAX) {
      llvm::errs() << "[neura-interpreter]  neura.kernel: --memory-in value "
                   << value << " for input #" << input_index
                   << " does not fit in i32\n";
      return false;
    }
    buffer[index] = value;
  }
  return true;
}

/**
 * @brief Derives a kernel's trip count: the length of the constants array of
 * its configured neura.load/neura.store operations, because the k-th firing
 * of such an operation uses constants[k].
 *
 * @param body          The kernel's block
 * @param trip_count    Out param: the trip count, or -1 if the body has no
 * configured load/store
 * @return bool         False if the constants arrays differ in length
 */
bool deriveTripCount(Block &body, int &trip_count) {
  trip_count = -1;
  bool consistent = true;
  body.walk([&](Operation *op) {
    if (!isa<neura::LoadOp, neura::StoreOp>(op)) {
      return;
    }
    auto constants = op->getAttrOfType<DenseI64ArrayAttr>("constants");
    if (!constants) {
      return;
    }
    int count = static_cast<int>(constants.size());
    if (trip_count == -1) {
      trip_count = count;
    } else if (trip_count != count) {
      consistent = false;
    }
  });
  return consistent;
}

/**
 * @brief Prints the final contents of every memref-typed kernel input, in
 * input order. A void kernel has no other output, and one line per buffer
 * does not depend on the order in which parallel stores fire.
 */
void dumpKernelMemory(Block &body,
                      const llvm::DenseMap<Value, MemoryBuffer> &memory_map) {
  for (BlockArgument argument : body.getArguments()) {
    auto it = memory_map.find(argument);
    if (it == memory_map.end()) {
      continue;
    }
    llvm::outs() << "[neura-interpreter]  Final memory[input #"
                 << argument.getArgNumber() << "] = [";
    llvm::interleaveComma(it->second, llvm::outs());
    llvm::outs() << "]\n";
  }
}

/**
 * @brief Writes the final contents of every memref-typed kernel input to
 * `path` as one line of JSON, in the --memory-in format.
 */
bool writeMemoryOutputs(StringRef path, Block &body,
                        const llvm::DenseMap<Value, MemoryBuffer> &memory_map) {
  llvm::json::Object object;
  for (BlockArgument argument : body.getArguments()) {
    auto it = memory_map.find(argument);
    if (it != memory_map.end()) {
      object[std::to_string(argument.getArgNumber())] =
          llvm::json::Array(it->second);
    }
  }

  std::error_code error;
  llvm::raw_fd_ostream out(path, error);
  if (error) {
    llvm::errs() << "[neura-interpreter]  --memory-out: cannot write " << path
                 << ": " << error.message() << "\n";
    return false;
  }
  out << llvm::formatv("{0}", llvm::json::Value(std::move(object))) << "\n";
  return true;
}

/**
 * @brief Executes a neura.kernel: binds its block arguments (a new buffer
 * for each memref input, the caller's value for each scalar input), runs
 * the body for the derived trip count, and prints the final memory.
 *
 * @param kernel            The neura.kernel operation to execute
 * @param outer_value_map   Predicated-data map of the enclosing function,
 * used for scalar inputs
 * @return bool             True on success; false otherwise
 */
bool runKernel(neura::KernelOp kernel,
               llvm::DenseMap<Value, PredicatedData> &outer_value_map) {
  if (isVerboseMode()) {
    llvm::outs() << "[neura-interpreter]  Entering neura.kernel\n";
  }

  if (current_kernel) {
    llvm::errs() << "[neura-interpreter]  neura.kernel: nested kernels are not "
                    "supported\n";
    return false;
  }

  if (kernel.getNumResults() != 0 || !kernel.getIterArgsInit().empty()) {
    llvm::errs() << "[neura-interpreter]  neura.kernel: results and "
                    "iter_args_init are not supported\n";
    return false;
  }

  Block &body = kernel.getBody().front();
  auto inputs = kernel.getInputs();
  if (inputs.size() != body.getNumArguments()) {
    llvm::errs() << "[neura-interpreter]  neura.kernel: inputs() count ("
                 << inputs.size() << ") does not match block argument count ("
                 << body.getNumArguments() << ")\n";
    return false;
  }

  if ((has_memory_in || !memory_out_path.empty()) &&
      ++executed_kernel_count > 1) {
    llvm::errs() << "[neura-interpreter]  --memory-in and --memory-out "
                    "support only one neura.kernel per run\n";
    return false;
  }
  for (const auto &entry : memory_in_values) {
    if (entry.first >= inputs.size() ||
        !isa<MemRefType>(inputs[entry.first].getType())) {
      llvm::errs() << "[neura-interpreter]  neura.kernel: --memory-in entry "
                   << entry.first << " is not a memref input of the kernel\n";
      return false;
    }
  }

  llvm::DenseMap<Value, PredicatedData> kernel_value_map;
  llvm::DenseMap<Value, MemoryBuffer> kernel_memory_map;

  for (auto [input, argument] : llvm::zip(inputs, body.getArguments())) {
    if (auto memref_type = dyn_cast<MemRefType>(input.getType())) {
      auto entry = memory_in_values.find(argument.getArgNumber());
      MemoryBuffer &buffer = kernel_memory_map[argument];
      if (!allocateMemoryBuffer(
              memref_type, argument.getArgNumber(),
              entry == memory_in_values.end() ? nullptr : &entry->second,
              buffer)) {
        return false;
      }
      if (isVerboseMode()) {
        llvm::outs() << "[neura-interpreter]  Bound input #"
                     << argument.getArgNumber() << " to memref buffer ("
                     << buffer.size() << " elements)\n";
      }
      continue;
    }

    // The interpreter does not bind function arguments, so a scalar function
    // argument has no value.
    auto it = outer_value_map.find(input);
    if (it == outer_value_map.end()) {
      llvm::errs() << "[neura-interpreter]  neura.kernel: scalar input #"
                   << argument.getArgNumber() << " has no value\n";
      return false;
    }
    kernel_value_map[argument] = it->second;
  }

  int trip_count = -1;
  if (!deriveTripCount(body, trip_count)) {
    llvm::errs() << "[neura-interpreter]  neura.kernel: load/store constants "
                    "arrays disagree on trip count\n";
    return false;
  }
  if (isVerboseMode()) {
    if (trip_count == -1) {
      llvm::outs() << "[neura-interpreter]  No load/store found in kernel "
                      "body; trip count = 1\n";
    } else {
      llvm::outs() << "[neura-interpreter]  Derived trip count = " << trip_count
                   << " from load/store constants\n";
    }
  }
  if (trip_count == -1) {
    trip_count = 1;
  }

  llvm::DenseMap<Value, MemoryBuffer> *previous_memory_map =
      current_kernel_memory_map;
  neura::KernelOp previous_kernel = current_kernel;
  current_kernel_memory_map = &kernel_memory_map;
  current_kernel = kernel;
  current_op_firing_count.clear();

  // A kernel body is a dataflow graph, so its ops use dataflow semantics even
  // when the enclosing function runs in control-flow mode.
  bool was_dataflow_mode = isDataflowMode();
  setDataflowMode(true);
  bool ok = runDataflowRegion(body, kernel_value_map, trip_count);
  setDataflowMode(was_dataflow_mode);
  if (ok) {
    dumpKernelMemory(body, kernel_memory_map);
    if (!memory_out_path.empty()) {
      ok = writeMemoryOutputs(memory_out_path, body, kernel_memory_map);
    }
  }

  current_kernel_memory_map = previous_memory_map;
  current_kernel = previous_kernel;
  return ok;
}

/**
 * @brief Unified execution entry point supporting both data flow and control
 * flow modes
 *
 * Executes a function using either data flow or control flow semantics based
 * on the specified mode. Data flow mode processes operations when their
 * dependencies are satisfied, while control flow mode follows traditional
 * sequential execution with branch handling.
 *
 * @param func                           The function to execute
 * @param value_to_predicated_data_map   Reference to map storing predicated
 * data for values
 * @return int                           0 if execution completes
 * successfully, 1 on error
 */
int run(func::FuncOp func,
        llvm::DenseMap<Value, PredicatedData> &value_to_predicated_data_map) {
  if (isDataflowMode()) {
    // Data flow mode execution logic
    // Initializes pending operation queue with all operations except return
    // operations.

    std::vector<Operation *> op_seq;
    for (auto &block : func.getBody()) {
      for (auto &op : block.getOperations()) {
        op_seq.emplace_back(&op);
      }
    }

    llvm::DenseSet<Value> reserve_values;
    llvm::DenseSet<Value> constant_values;
    collectPersistentValues(op_seq, reserve_values, constant_values);

    // Tracks operation dependencies with dependency graph.
    DependencyGraph dependency_graph;
    dependency_graph.build(op_seq);
    // Initializes executable operations (no unsatisfied dependencies).
    std::vector<Operation *> ready_to_execute_ops =
        dependency_graph.getReadyToExecuteOperations();

    for (auto *op : ready_to_execute_ops) {
      if (isVerboseMode()) {
        llvm::outs() << "[neura-interpreter]  Initial pending operation: ";
        op->print(llvm::outs());
        llvm::outs() << "\n";
      }
    }

    bool should_terminate = false;
    int topo_level = 0;
    int dfg_count = 0;

    if (isVerboseMode()) {
      llvm::outs() << "[neura-interpreter]  "
                      "----------------------------------------\n";
      llvm::outs() << "[neura-interpreter]  DFG Iteration " << dfg_count
                   << " - Beginning\n";
      llvm::outs() << "[neura-interpreter]  "
                      "----------------------------------------\n";
    }

    while (!ready_to_execute_ops.empty() ||
           dependency_graph.hasUnexecutedOperations()) {
      topo_level++;

      if (isVerboseMode()) {
        llvm::outs() << "[neura-interpreter]  "
                        "----------------------------------------\n";
        llvm::outs() << "[neura-interpreter]  DFG Iteration " << dfg_count
                     << " | Topological Level " << topo_level
                     << " | ready_to_execute_ops "
                     << ready_to_execute_ops.size() << "\n";
      }

      std::vector<Operation *> next_ready_to_execute_ops;

      for (Operation *op : ready_to_execute_ops) {
        if (isVerboseMode()) {
          llvm::outs() << "[neura-interpreter]  "
                          "========================================\n";
          llvm::outs() << "[neura-interpreter]  Executing operation: " << *op
                       << "\n";
        }

        if (!executeOperation(op, value_to_predicated_data_map,
                              should_terminate)) {
          return EXIT_FAILURE;
        }

        // A return ends execution as soon as it fires. It is not ready until
        // every operation that may write memory has run (see
        // DependencyGraph::build), so no write is lost.
        if (should_terminate) {
          if (isVerboseMode()) {
            llvm::outs() << "[neura-interpreter]  "
                            "========================================\n";
            llvm::outs() << "[neura-interpreter]  Execution terminated due to "
                            "valid return\n";
            llvm::outs() << "[neura-interpreter]  "
                            "========================================\n";
          }
          return EXIT_SUCCESS;
        }

        dependency_graph.updateAfterExecution(op);

        for (Operation *dependent :
             dependency_graph.getReadyToExecuteConsumerOperations(op)) {
          if (dependency_graph.canExecute(dependent) &&
              std::find(next_ready_to_execute_ops.begin(),
                        next_ready_to_execute_ops.end(),
                        dependent) == next_ready_to_execute_ops.end()) {
            next_ready_to_execute_ops.push_back(dependent);

            if (isVerboseMode()) {
              llvm::outs()
                  << "[neura-interpreter]  Added dependent consumer op to "
                     "next_ready_to_execute_ops: "
                  << *dependent << "\n";
            }
          }
        }
      }

      ready_to_execute_ops = std::move(next_ready_to_execute_ops);

      // If no operations are executable, reset the dependency graph for the
      // next DFG iteration.
      if (ready_to_execute_ops.empty() &&
          !dependency_graph.hasUnexecutedOperations()) {
        dfg_count++;
        topo_level = 0;
        if (isVerboseMode()) {
          llvm::outs() << "[neura-interpreter]  "
                          "----------------------------------------\n";
          llvm::outs() << "[neura-interpreter]  DFG Iteration " << dfg_count
                       << " - Beginning\n";
          llvm::outs() << "[neura-interpreter]  "
                          "----------------------------------------\n";
        }

        resetValuesForNextPass(value_to_predicated_data_map, reserve_values,
                               constant_values);
        dependency_graph.resetForNextIteration();

        ready_to_execute_ops = dependency_graph.getReadyToExecuteOperations();

        if (isVerboseMode()) {
          llvm::outs() << "[neura-interpreter]  Initial ready operations:\n";
          for (auto *op : ready_to_execute_ops) {
            llvm::outs() << "[neura-interpreter]  │  ";
            op->print(llvm::outs());
            llvm::outs() << "\n";
          }
        }

        continue;
      }
    }
  } else {
    // Control flow mode execution logic
    Block *current_block = &func.getBody().front();
    Block *last_visited_block = nullptr;
    size_t op_index = 0;
    bool is_terminated = false;

    // Main loop: processes operations sequentially through blocks.
    while (!is_terminated && current_block) {
      auto &operations = current_block->getOperations();
      if (op_index >= operations.size())
        break;

      Operation &op = *std::next(operations.begin(), op_index);
      // Processes operation with block information for control flow handling.
      auto handle_result = handleOperation(&op, value_to_predicated_data_map,
                                           &current_block, &last_visited_block);

      if (!handle_result.success) {
        return EXIT_FAILURE;
      }
      if (handle_result.is_terminated) {
        is_terminated = true;
        op_index++;
      } else if (handle_result.is_branch) {
        // Branch operations update current_block; reset index to start of new
        // block.
        op_index = 0;
      } else {
        // Regular operations increment to next operation in block.
        op_index++;
      }
    }
  }

  return EXIT_SUCCESS;
}

/**
 * @brief Reads --memory-in: a JSON object that maps kernel input indices
 * ("0", "1", ...) to the row-major integer contents of those memref inputs.
 */
bool loadMemoryInputs(StringRef path) {
  auto file = llvm::MemoryBuffer::getFile(path);
  if (!file) {
    llvm::errs() << "[neura-interpreter]  --memory-in: cannot read " << path
                 << ": " << file.getError().message() << "\n";
    return false;
  }
  llvm::Expected<llvm::json::Value> parsed =
      llvm::json::parse((*file)->getBuffer());
  if (!parsed) {
    llvm::errs() << "[neura-interpreter]  --memory-in: " << path << ": "
                 << llvm::toString(parsed.takeError()) << "\n";
    return false;
  }

  const llvm::json::Object *object = parsed->getAsObject();
  if (!object) {
    llvm::errs() << "[neura-interpreter]  --memory-in: expected an object "
                    "that maps kernel input indices to arrays of integers\n";
    return false;
  }
  for (const auto &[key, value] : *object) {
    unsigned index = 0;
    const llvm::json::Array *array = value.getAsArray();
    if (StringRef(key).getAsInteger(10, index) || !array) {
      llvm::errs() << "[neura-interpreter]  --memory-in: expected an object "
                      "that maps kernel input indices to arrays of integers\n";
      return false;
    }
    std::vector<int64_t> &elements = memory_in_values[index];
    for (const llvm::json::Value &element : *array) {
      std::optional<int64_t> integer = element.getAsInteger();
      if (!integer) {
        llvm::errs() << "[neura-interpreter]  --memory-in: entry \"" << key
                     << "\" must contain only integers\n";
        return false;
      }
      elements.push_back(*integer);
    }
  }
  has_memory_in = true;
  return true;
}

int main(int argc, char **argv) {
  // Parses command line arguments.
  for (int i = 0; i < argc; ++i) {
    if (std::string(argv[i]) == "--verbose") {
      setVerboseMode(true);
    } else if (std::string(argv[i]) == "--dataflow") {
      setDataflowMode(true);
    } else if (StringRef(argv[i]).starts_with("--memory-in=")) {
      if (!loadMemoryInputs(StringRef(argv[i]).drop_front(12))) {
        return EXIT_FAILURE;
      }
    } else if (StringRef(argv[i]).starts_with("--memory-out=")) {
      memory_out_path = StringRef(argv[i]).drop_front(13).str();
    }
  }

  if (argc < 2) {
    llvm::errs() << "[neura-interpreter]  Usage: neura-interpreter "
                    "<input.mlir> [--verbose] [--dataflow] "
                    "[--memory-in=<file.json>] [--memory-out=<file.json>]\n";
    return EXIT_FAILURE;
  }

  // Initializes MLIR context and dialects.
  DialectRegistry registry;
  registry.insert<neura::NeuraDialect, func::FuncDialect, arith::ArithDialect,
                  mlir::DLTIDialect, mlir::LLVM::LLVMDialect>();

  MLIRContext context;
  context.appendDialectRegistry(registry);

  // Loads and parses input MLIR file.
  llvm::SourceMgr source_mgr;
  auto file_or_err = mlir::openInputFile(argv[1]);
  if (!file_or_err) {
    llvm::errs() << "[neura-interpreter]  Error opening file\n";
    return EXIT_FAILURE;
  }

  source_mgr.AddNewSourceBuffer(std::move(file_or_err), llvm::SMLoc());

  OwningOpRef<ModuleOp> module =
      parseSourceFile<ModuleOp>(source_mgr, &context);
  if (!module) {
    llvm::errs() << "[neura-interpreter]  Failed to parse MLIR input file\n";
    return EXIT_FAILURE;
  }

  // Initializes data structures.
  llvm::DenseMap<Value, PredicatedData> value_to_predicated_data_map;

  for (auto func : module->getOps<func::FuncOp>()) {
    if (run(func, value_to_predicated_data_map)) {
      llvm::errs() << "[neura-interpreter]  Execution failed\n";
      return EXIT_FAILURE;
    }
  }

  return EXIT_SUCCESS;
}