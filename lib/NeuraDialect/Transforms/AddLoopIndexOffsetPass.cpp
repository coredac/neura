#include "Common/AcceleratorAttrs.h"
#include "NeuraDialect/NeuraAttributes.h"
#include "NeuraDialect/NeuraDialect.h"
#include "NeuraDialect/NeuraOps.h"
#include "NeuraDialect/NeuraPasses.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include <optional>

using namespace mlir;

#define GEN_PASS_DEF_ADDLOOPINDEXOFFSET
#include "NeuraDialect/NeuraPasses.h.inc"

namespace {

Attribute getConstantAttr(Value value) {
  auto constant_op = value.getDefiningOp<neura::ConstantOp>();
  return constant_op ? constant_op.getValue() : Attribute();
}

// Returns the values that the predecessors of the block pass to its argument.
SmallVector<Value> getIncomingValues(BlockArgument arg) {
  Block *block = arg.getOwner();
  unsigned idx = arg.getArgNumber();
  llvm::SmallSetVector<Block *, 2> preds(block->pred_begin(),
                                         block->pred_end());
  SmallVector<Value> values;
  for (Block *pred : preds) {
    Operation *terminator = pred->getTerminator();
    if (auto br = dyn_cast<neura::Br>(terminator)) {
      values.push_back(br.getArgs()[idx]);
    } else if (auto cond_br = dyn_cast<neura::CondBr>(terminator)) {
      if (cond_br.getTrueDest() == block) {
        values.push_back(cond_br.getTrueArgs()[idx]);
      }
      if (cond_br.getFalseDest() == block) {
        values.push_back(cond_br.getFalseArgs()[idx]);
      }
    }
  }
  return values;
}

// Returns the constant that op adds to value, or a null attribute.
Attribute getAddedConstant(Operation *op, Value value) {
  if (!isa_and_nonnull<neura::AddOp, neura::VAddOp>(op) ||
      op->getNumOperands() != 2) {
    return {};
  }
  if (op->getOperand(0) == value) {
    return getConstantAttr(op->getOperand(1));
  }
  if (op->getOperand(1) == value) {
    return getConstantAttr(op->getOperand(0));
  }
  return {};
}

// Checks for <c, c+1, c+2, ...>.
bool countsUpByOne(Attribute attr) {
  auto dense = dyn_cast_or_null<DenseIntElementsAttr>(attr);
  if (!dense || dense.getNumElements() < 2) {
    return false;
  }
  std::optional<APInt> previous;
  for (const APInt &element : dense.getValues<APInt>()) {
    if (previous && element != *previous + 1) {
      return false;
    }
    previous = element;
  }
  return true;
}

// Returns the op that advances arg by the vectorization factor when arg is the
// index of a vectorized loop, either as a scalar (0, 8, 16, ...) or as a
// vector (<0..7>, <8..15>, ...). Returns null otherwise.
Operation *getIndexIncrement(BlockArgument arg, int64_t vectorization_factor) {
  bool is_vector = isa<VectorType>(arg.getType());
  Operation *increment = nullptr;
  for (Value incoming : getIncomingValues(arg)) {
    APInt step;
    Attribute added = getAddedConstant(incoming.getDefiningOp(), arg);
    if (added && matchPattern(added, m_ConstantInt(&step)) &&
        step == vectorization_factor) {
      increment = incoming.getDefiningOp();
    } else if (is_vector && !countsUpByOne(getConstantAttr(incoming))) {
      return nullptr;
    }
  }
  return increment;
}

LogicalResult addLoopIndexOffset(FunctionOpInterface func) {
  Region &body = func.getFunctionBody();
  std::optional<int64_t> vectorization_factor;
  body.walk([&](Operation *op) {
    for (Type type : op->getResultTypes()) {
      if (auto vector = dyn_cast<VectorType>(type)) {
        vectorization_factor = vector.getNumElements();
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  if (!vectorization_factor) {
    return success();
  }

  llvm::SmallPtrSet<Operation *, 4> index_starts;
  for (Block &block : body) {
    if (block.isEntryBlock()) {
      continue;
    }
    for (BlockArgument index : block.getArguments()) {
      Operation *increment = getIndexIncrement(index, *vectorization_factor);
      if (!increment) {
        continue;
      }
      bool is_vector = isa<VectorType>(index.getType());

      SmallVector<OpOperand *> uses;
      for (OpOperand &use : index.getUses()) {
        Operation *user = use.getOwner();
        // Every CGRA runs the same iterations, so the exit test keeps the
        // index without the offset.
        if (user == increment || (!is_vector && isa<neura::ICmpOp>(user))) {
          continue;
        }
        uses.push_back(&use);
      }

      for (Value incoming : getIncomingValues(index)) {
        if (Operation *start = incoming.getDefiningOp(); start != increment) {
          index_starts.insert(start);
        }
      }
      if (uses.empty()) {
        continue;
      }

      OpBuilder builder(&block, block.begin());
      Location loc = index.getLoc();
      Value offset = builder.create<neura::ConstantOp>(
          loc, getElementTypeOrSelf(index.getType()),
          builder.getStringAttr(neura::attr::val::kIndexOffset));
      Value shifted =
          is_vector
              ? builder
                    .create<neura::VAddOp>(loc, index.getType(), index, offset)
                    .getResult()
              : builder
                    .create<neura::AddOp>(loc, index.getType(), index, offset)
                    .getResult();
      for (OpOperand *use : uses) {
        use->set(shifted);
      }
    }
  }

  // The script generator gives every CGRA the first lanes of a vector
  // constant. That is only right when all lanes are equal, or when the offset
  // added above makes up for the difference.
  WalkResult result = body.walk([&](neura::ConstantOp constant_op) {
    auto dense = dyn_cast<DenseElementsAttr>(constant_op.getValue());
    if (!dense || dense.isSplat() || index_starts.contains(constant_op)) {
      return WalkResult::advance();
    }
    constant_op.emitError("a vector constant whose lanes differ is only "
                          "supported as the start of a loop index that "
                          "advances by 1 per element");
    return WalkResult::interrupt();
  });
  return failure(result.wasInterrupted());
}

struct AddLoopIndexOffsetPass
    : public PassWrapper<AddLoopIndexOffsetPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AddLoopIndexOffsetPass)

  StringRef getArgument() const override { return "add-loop-index-offset"; }
  StringRef getDescription() const override {
    return "Adds a per-CGRA offset to the index of vectorized loops.";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<mlir::neura::NeuraDialect>();
  }

  void runOnOperation() override {
    WalkResult result = getOperation().walk([&](FunctionOpInterface func) {
      auto accel_attr =
          func->getAttrOfType<StringAttr>(accel::kAcceleratorAttr);
      if (!accel_attr || accel_attr.getValue() != accel::kNeuraTarget) {
        return WalkResult::advance();
      }
      return WalkResult(addLoopIndexOffset(func));
    });
    if (result.wasInterrupted()) {
      signalPassFailure();
    }
  }
};
} // namespace

namespace mlir::neura {
std::unique_ptr<Pass> createAddLoopIndexOffsetPass() {
  return std::make_unique<AddLoopIndexOffsetPass>();
}
} // namespace mlir::neura
