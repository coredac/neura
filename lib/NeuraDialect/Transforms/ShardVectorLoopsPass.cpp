#include "Common/AcceleratorAttrs.h"
#include "NeuraDialect/Architecture/Architecture.h"
#include "NeuraDialect/NeuraAttributes.h"
#include "NeuraDialect/NeuraDialect.h"
#include "NeuraDialect/NeuraOps.h"
#include "NeuraDialect/NeuraPasses.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/LogicalResult.h"
#include <optional>
#include <string>

using namespace mlir;

#define GEN_PASS_DEF_SHARDVECTORLOOPS
#include "NeuraDialect/NeuraPasses.h.inc"

namespace {

// A counted loop in control-flow form:
//   ^header(%index, ...):
//     %next = neura.add(%index, %step)
//     %exit = neura.icmp(%next, %bound)
//     neura.cond_br %exit ... %next ... to ^header
struct CountedLoop {
  BlockArgument index;
  neura::AddOp next;
  neura::ICmpOp exit_compare;
  // Array arguments of the function that this loop indexes with %index or
  // %next.
  SmallVector<BlockArgument, 2> indexed_args;
  bool has_vector_op = false;
};

std::optional<int64_t> getIntegerConstant(Value value) {
  auto constant = value.getDefiningOp<neura::ConstantOp>();
  if (!constant) {
    return std::nullopt;
  }
  auto integer = dyn_cast<IntegerAttr>(constant.getValue());
  if (!integer) {
    return std::nullopt;
  }
  return integer.getInt();
}

// Returns the value a branch terminator passes to `argument` of `successor`.
Value getIncomingValue(Operation *terminator, Block *successor,
                       unsigned argument) {
  if (auto br = dyn_cast<neura::Br>(terminator)) {
    return br.getArgs()[argument];
  }
  auto cond_br = cast<neura::CondBr>(terminator);
  if (cond_br.getTrueDest() == successor) {
    return cond_br.getTrueArgs()[argument];
  }
  return cond_br.getFalseArgs()[argument];
}

bool blockHasVectorOp(Block &block) {
  for (Operation &op : block) {
    for (Type type : op.getResultTypes()) {
      if (isa<VectorType>(type)) {
        return true;
      }
    }
  }
  return false;
}

// Finds the counted loops whose index addresses an array argument of the
// function. Only these loops iterate over the elements that are divided
// among the shards.
// TODO: Supports dynamic loops, whose bound is only known at run time (e.g.
// i < n, where n is an argument).
SmallVector<CountedLoop, 2> findArrayLoops(func::FuncOp func) {
  SmallVector<CountedLoop, 2> loops;
  Block &entry = func.getBody().front();
  for (Block &header : func.getBody()) {
    if (&header == &entry) {
      continue;
    }
    for (BlockArgument index : header.getArguments()) {
      if (!index.getType().isInteger()) {
        continue;
      }
      CountedLoop loop;
      loop.index = index;
      for (Block *pred : header.getPredecessors()) {
        Value incoming = getIncomingValue(pred->getTerminator(), &header,
                                          index.getArgNumber());
        auto add = incoming.getDefiningOp<neura::AddOp>();
        if (add && add.getLhs() == index && add.getRhs() &&
            getIntegerConstant(add.getRhs())) {
          loop.next = add;
        }
      }
      if (!loop.next) {
        continue;
      }
      for (Value counter : {Value(index), Value(loop.next.getResult())}) {
        for (Operation *user : counter.getUsers()) {
          if (auto compare = dyn_cast<neura::ICmpOp>(user)) {
            if (compare.getLhs() == counter && compare.getRhs() &&
                getIntegerConstant(compare.getRhs())) {
              loop.exit_compare = compare;
            }
          } else if (auto gep = dyn_cast<neura::GEP>(user)) {
            auto base = dyn_cast_or_null<BlockArgument>(gep.getBase());
            if (base && base.getOwner() == &entry &&
                !llvm::is_contained(loop.indexed_args, base)) {
              loop.indexed_args.push_back(base);
            }
          }
        }
      }
      if (!loop.exit_compare || loop.indexed_args.empty()) {
        continue;
      }
      loop.has_vector_op = blockHasVectorOp(header);
      loops.push_back(loop);
    }
  }
  return loops;
}

bool isArrayElement(neura::GEP gep, Value index) {
  auto base = dyn_cast_or_null<BlockArgument>(gep.getBase());
  return base && base.getOwner()->isEntryBlock() &&
         gep.getIndices().size() == 1 && gep.getIndices().front() == index &&
         llvm::none_of(gep.getResult().getUsers(),
                       [](Operation *user) { return isa<neura::GEP>(user); });
}

// The loop index restarts from 0 on every shard, so it may only step the loop,
// end it, or index an array argument directly. The pass cannot keep the meaning
// of any other use, e.g. y[i] = x[i + 1], where the last iteration reads an
// element of the next shard.
LogicalResult checkIndexUses(CountedLoop &loop) {
  auto reject = [](Operation *user) {
    return user->emitError()
           << "shard-vector-loops only supports a loop index that is used to "
              "step the loop, to end it, or directly as an array index";
  };
  for (Operation *user : loop.index.getUsers()) {
    if (user == loop.next.getOperation() ||
        user == loop.exit_compare.getOperation()) {
      continue;
    }
    auto gep = dyn_cast<neura::GEP>(user);
    if (!gep || !isArrayElement(gep, loop.index)) {
      return reject(user);
    }
  }
  for (Operation *user : loop.next->getUsers()) {
    if (user != loop.exit_compare.getOperation() &&
        !isa<neura::Br, neura::CondBr>(user)) {
      return reject(user);
    }
  }
  return success();
}

// Returns the element count shared by all vector types in the function, or
// nullopt when the function has no vector type.
FailureOr<std::optional<int64_t>> findVectorFactor(func::FuncOp func) {
  std::optional<int64_t> factor;
  bool mixed = false;
  auto visit = [&](Type type) {
    auto vector = dyn_cast<VectorType>(type);
    if (!vector) {
      return;
    }
    int64_t width = vector.getNumElements();
    if (factor && *factor != width) {
      mixed = true;
    }
    factor = width;
  };
  for (Block &block : func.getBody()) {
    for (BlockArgument argument : block.getArguments()) {
      visit(argument.getType());
    }
    for (Operation &op : block) {
      for (Type type : op.getResultTypes()) {
        visit(type);
      }
    }
  }
  if (mixed) {
    return func.emitError()
           << "shard-vector-loops expects one vectorization factor per "
              "kernel, found vector types of different widths";
  }
  return factor;
}

Type narrowVectorType(Type type, int64_t num_shards) {
  auto vector = dyn_cast<VectorType>(type);
  if (!vector) {
    return type;
  }
  return VectorType::get({vector.getNumElements() / num_shards},
                         vector.getElementType());
}

LogicalResult narrowVectorTypes(func::FuncOp func, int64_t num_shards) {
  for (Block &block : func.getBody()) {
    for (BlockArgument argument : block.getArguments()) {
      argument.setType(narrowVectorType(argument.getType(), num_shards));
    }
    for (Operation &op : block) {
      if (auto constant = dyn_cast<neura::ConstantOp>(op)) {
        if (auto dense = dyn_cast<DenseElementsAttr>(constant.getValue())) {
          if (!dense.isSplat()) {
            return op.emitError()
                   << "shard-vector-loops only handles vector constants "
                      "whose elements are all equal";
          }
          constant.setValueAttr(dense.resizeSplat(
              cast<ShapedType>(narrowVectorType(dense.getType(), num_shards))));
        }
      }
      for (OpResult result : op.getResults()) {
        result.setType(narrowVectorType(result.getType(), num_shards));
      }
    }
  }
  return success();
}

class OperandDivider {
public:
  explicit OperandDivider(int64_t divisor) : divisor_(divisor) {}

  // Replaces the integer constant feeding `operand` by that constant divided
  // by the divisor. Other users of the original constant keep its value.
  LogicalResult divide(OpOperand &operand, StringRef what) {
    auto constant = operand.get().getDefiningOp<neura::ConstantOp>();
    int64_t value = cast<IntegerAttr>(constant.getValue()).getInt();
    if (value % divisor_ != 0) {
      return operand.getOwner()->emitError()
             << "shard-vector-loops cannot divide the " << what << " "
             << value << " by " << divisor_ << " shards";
    }
    Value &divided = divided_[constant.getOperation()];
    if (!divided) {
      OpBuilder builder(constant);
      Type type = constant.getResult().getType();
      divided = builder
                    .create<neura::ConstantOp>(
                        constant.getLoc(), type,
                        builder.getIntegerAttr(type, value / divisor_))
                    .getResult();
      replaced_.insert(constant.getOperation());
    }
    operand.set(divided);
    return success();
  }

  void eraseUnusedOriginals() {
    for (Operation *constant : replaced_) {
      if (constant->use_empty()) {
        constant->erase();
      }
    }
  }

private:
  int64_t divisor_;
  // Loops often share one constant (two loops over the same array compare
  // against the same bound), and they keep sharing the divided one.
  llvm::DenseMap<Operation *, Value> divided_;
  llvm::SmallPtrSet<Operation *, 4> replaced_;
};

LogicalResult shardFunction(func::FuncOp func, int vector_lanes) {
  if (func.getBody().empty()) {
    return success();
  }
  FailureOr<std::optional<int64_t>> vector_factor = findVectorFactor(func);
  if (failed(vector_factor)) {
    return failure();
  }
  if (!*vector_factor) {
    return success();
  }
  // TODO: Supports vectorization factors that are not a multiple of
  // vector_lanes (e.g. a factor of 6 or 2 with 4 lanes).
  if (**vector_factor % vector_lanes != 0) {
    return func.emitError()
           << "vectorization factor " << **vector_factor
           << " is not a multiple of the " << vector_lanes
           << " lanes of a function unit (vector_lanes in the architecture "
              "spec)";
  }
  int64_t num_shards = **vector_factor / vector_lanes;
  if (num_shards == 1) {
    return success();
  }

  SmallVector<CountedLoop, 2> loops = findArrayLoops(func);
  if (loops.empty()) {
    return func.emitError() << "shard-vector-loops found no counted loop "
                               "that indexes an array argument";
  }

  OperandDivider divider(num_shards);
  std::optional<int64_t> elements_per_shard;
  llvm::SmallPtrSet<Value, 4> sharded_args;
  for (CountedLoop &loop : loops) {
    if (failed(checkIndexUses(loop))) {
      return failure();
    }
    int64_t bound = *getIntegerConstant(loop.exit_compare.getRhs());
    if (elements_per_shard && *elements_per_shard != bound / num_shards) {
      return loop.exit_compare.emitError()
             << "shard-vector-loops expects every loop of the kernel to "
                "cover the same number of elements";
    }
    elements_per_shard = bound / num_shards;
    // TODO: Rejects a loop in which an iteration uses the result of an earlier
    // iteration (e.g. y[i] = y[i-1] + x[i]). Dividing the arrays of such a
    // loop into shards gives a wrong result.
    if (failed(
            divider.divide(loop.exit_compare->getOpOperand(1), "loop bound"))) {
      return failure();
    }
    if (loop.has_vector_op &&
        failed(divider.divide(loop.next->getOpOperand(1), "loop step"))) {
      return failure();
    }
    sharded_args.insert(loop.indexed_args.begin(), loop.indexed_args.end());
  }
  divider.eraseUnusedOriginals();

  if (failed(narrowVectorTypes(func, num_shards))) {
    return failure();
  }

  Builder builder(func.getContext());
  SmallVector<Attribute, 4> sharded_arg_names;
  for (BlockArgument argument : func.getBody().front().getArguments()) {
    if (sharded_args.contains(argument)) {
      sharded_arg_names.push_back(builder.getStringAttr(
          "arg" + std::to_string(argument.getArgNumber())));
    }
  }
  func->setAttr(
      neura::attr::kShardInfo,
      builder.getDictionaryAttr({
          builder.getNamedAttr(neura::attr::kNumShards,
                               builder.getI64IntegerAttr(num_shards)),
          builder.getNamedAttr(neura::attr::kElementsPerShard,
                               builder.getI64IntegerAttr(*elements_per_shard)),
          builder.getNamedAttr(neura::attr::kVectorLanes,
                               builder.getI64IntegerAttr(vector_lanes)),
          builder.getNamedAttr(neura::attr::kShardedArgs,
                               builder.getArrayAttr(sharded_arg_names)),
      }));
  return success();
}

struct ShardVectorLoopsPass
    : public PassWrapper<ShardVectorLoopsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ShardVectorLoopsPass)

  StringRef getArgument() const override { return "shard-vector-loops"; }
  StringRef getDescription() const override {
    return "Rewrites a kernel wider than one function unit to run on one "
           "shard of its arrays.";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<mlir::neura::NeuraDialect>();
  }

  void runOnOperation() override {
    int vector_lanes = mlir::neura::getArchitecture().getVectorLanes();
    getOperation().walk([&](func::FuncOp func) {
      auto accel_attr =
          func->getAttrOfType<StringAttr>(accel::kAcceleratorAttr);
      if (!accel_attr || accel_attr.getValue() != accel::kNeuraTarget) {
        return;
      }
      if (failed(shardFunction(func, vector_lanes))) {
        signalPassFailure();
      }
    });
  }
};
} // namespace

namespace mlir::neura {
std::unique_ptr<Pass> createShardVectorLoopsPass() {
  return std::make_unique<ShardVectorLoopsPass>();
}
} // namespace mlir::neura
