#include "Common/AcceleratorAttrs.h"
#include "NeuraDialect/NeuraDialect.h"
#include "NeuraDialect/NeuraOps.h"
#include "NeuraDialect/NeuraPasses.h"
#include "NeuraDialect/Util/LoopControlUtils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"
#include <memory>

using namespace mlir;

#define GEN_PASS_DEF_CANONICALIZERETURN
#include "NeuraDialect/NeuraPasses.h.inc"

namespace {
// Return/Yield type attribute values.
constexpr const char *kReturnTypeAttr = "return_type";
constexpr const char *kYieldTypeAttr = "yield_type";
constexpr const char *kReturnTypeVoid = "void";
constexpr const char *kReturnTypeValue = "value";

// Checks if a function is a void function (i.e., has no return values).
static bool isVoidFunction(func::FuncOp func_op) {
  if (func_op.getNumResults() == 0) {
    return true;
  }
  if (func_op.getNumResults() == 1) {
    if (isa<LLVM::LLVMVoidType>(func_op.getResultTypes()[0])) {
      return true;
    }
  }
  return false;
}

// Checks if kernel has any counter.
static bool kernelHasCounter(neura::KernelOp kernel_op) {
  bool has_counter = false;
  kernel_op.walk([&](neura::CounterOp counter_op) {
    has_counter = true;
    return WalkResult::interrupt();
  });
  return has_counter;
}

// Marks empty returns with "is_void" attribute and adds trigger values.
static void processReturns(Region &region, OpBuilder &builder) {
  SmallVector<neura::ReturnOp> empty_returns;

  region.walk([&](neura::ReturnOp ret_op) {
    llvm::errs() << "[ctrl2data] Processing neura.return operation...\n";
    llvm::errs() << ret_op << "\n";
    if (ret_op.getNumOperands() == 0) {
      empty_returns.push_back(ret_op);
    } else {
      llvm::errs() << "[ctrl2data] Marking neura.return with value...\n";
      ret_op->setAttr(kReturnTypeAttr, builder.getStringAttr(kReturnTypeValue));
    }
  });

  for (neura::ReturnOp ret_op : empty_returns) {
    ret_op->setAttr(kReturnTypeAttr, builder.getStringAttr(kReturnTypeVoid));
  }
}

// Converts yields to returns (for kernels without counters).
static void convertYieldsToReturns(neura::KernelOp kernel_op,
                                   OpBuilder &builder) {
  SmallVector<neura::YieldOp> yields_to_convert;

  // Collects all yields in kernel.
  kernel_op.walk(
      [&](neura::YieldOp yield_op) { yields_to_convert.push_back(yield_op); });

  for (neura::YieldOp yield_op : yields_to_convert) {
    llvm::errs() << "[canonicalize]   Converting yield to return: " << yield_op
                 << "\n";

    builder.setInsertionPoint(yield_op);

    if (yield_op.getResults().size() > 0) {
      // Yield with results → return with values
      llvm::errs() << "[canonicalize]     Yield has results\n";
      builder.create<neura::ReturnOp>(yield_op.getLoc(), yield_op.getResults());
    } else {
      // Yield without results → return without operands (empty return)
      llvm::errs() << "[canonicalize]     Yield is void\n";
      builder.create<neura::ReturnOp>(yield_op.getLoc(), ValueRange{});
    }

    yield_op.erase();
  }
}

// Processes neura.yield operations in kernel regions.
static void processYields(neura::KernelOp kernel_op, OpBuilder &builder) {
  // Checks if kernel has counter.
  bool has_counter = kernelHasCounter(kernel_op);

  if (has_counter) {
    // Case 1: kernel has counter -> keep yields, just marks them.
    kernel_op.walk([&](neura::YieldOp yield_op) {
      llvm::errs() << "[canonicalize] Processing neura.yield operation...\n";
      llvm::errs() << yield_op << "\n";

      // yield has results - mark as value type.
      if (yield_op.getResults().size() > 0) {
        llvm::errs() << "[canonicalize] Marking neura.yield with value...\n";
        yield_op->setAttr(kYieldTypeAttr,
                          builder.getStringAttr(kReturnTypeValue));
        return;
      }

      // yield has NO results, marks as "void" type.
      yield_op->setAttr(kYieldTypeAttr, builder.getStringAttr(kReturnTypeVoid));
    });
  } else {
    // Case 2: kernel has NO counter -> converts yields to direct returns.
    llvm::errs()
        << "[canonicalize]    No counter -> converting yields to returns\n";
    convertYieldsToReturns(kernel_op, builder);

    // No marks the returns we converted.
    Region &kernel_region = kernel_op.getBody();
    processReturns(kernel_region, builder);
  }
}

// Returns true if the loop is nested in another loop, that is, if the first
// loop of its chain of sibling loops takes its parent valid signal from a
// neura.loop_control.
static bool isNestedLoop(neura::LoopControlOp loop_control) {
  while (neura::LoopControlOp previous_sibling =
             neura::getLoopOfDoneSignal(loop_control.getParentValid())) {
    loop_control = previous_sibling;
  }
  return loop_control.getParentValid().getDefiningOp<neura::LoopControlOp>();
}

// Returns the outermost loops of the block that no other loop starts from:
// the neura.loop_control operations that are not nested in another loop and
// whose done signal is not the parent valid signal of a sibling loop.
static SmallVector<neura::LoopControlOp>
collectLastOutermostLoops(Block *block) {
  SmallVector<neura::LoopControlOp> outermost_loops;
  DenseSet<Operation *> loops_with_next_sibling;
  for (Operation &op : *block) {
    auto loop_control = dyn_cast<neura::LoopControlOp>(&op);
    if (!loop_control) {
      continue;
    }
    if (neura::LoopControlOp previous_sibling =
            neura::getLoopOfDoneSignal(loop_control.getParentValid())) {
      loops_with_next_sibling.insert(previous_sibling);
    }
    if (!isNestedLoop(loop_control)) {
      outermost_loops.push_back(loop_control);
    }
  }
  llvm::erase_if(outermost_loops, [&](neura::LoopControlOp loop_control) {
    return loops_with_next_sibling.contains(loop_control);
  });
  return outermost_loops;
}

// Creates the trigger of a void return in the entry block, which no branch
// leads to. Returns nullptr after emitting an error if the loop nests of the
// block do not form one chain.
static Value createEntryBlockReturnTrigger(Block *entry_block,
                                           neura::ReturnOp void_ret_op,
                                           OpBuilder &builder) {
  SmallVector<neura::LoopControlOp> last_loops =
      collectLastOutermostLoops(entry_block);
  if (last_loops.size() > 1) {
    void_ret_op.emitError()
        << "void return in a block with " << last_loops.size()
        << " loop nests that no other loop nest starts from is not "
           "supported; only the last loop nest of one chain can trigger the "
           "return";
    return nullptr;
  }

  Location loc = void_ret_op.getLoc();
  builder.setInsertionPoint(void_ret_op);

  // A return ends execution, so in a block with loops it fires when the last
  // loop nest completes. Each loop nest starts from the done signal of the
  // one before it, so the last one completes after all the others.
  if (last_loops.size() == 1) {
    return neura::createLoopDoneSignal(builder, loc,
                                       last_loops.front().getValid());
  }

  // Without a loop the return fires once per invocation, so a one-time grant
  // of true triggers it.
  auto true_value = builder.create<neura::ConstantOp>(
      loc, builder.getI1Type(), builder.getBoolAttr(true));
  return builder
      .create<neura::GrantOnceOp>(loc, builder.getI1Type(),
                                  true_value.getResult())
      .getResult();
}

// Adds a trigger to a void return. Returns false after emitting an error if
// the return cannot be triggered.
static bool processReturnVoidBlock(Block *ret_block,
                                   neura::ReturnOp void_ret_op,
                                   OpBuilder &builder) {
  if (ret_block->isEntryBlock()) {
    Value trigger =
        createEntryBlockReturnTrigger(ret_block, void_ret_op, builder);
    if (!trigger) {
      return false;
    }
    builder.setInsertionPoint(void_ret_op);
    auto new_ret =
        builder.create<neura::ReturnOp>(void_ret_op.getLoc(), trigger);
    new_ret->setAttr(kReturnTypeAttr, builder.getStringAttr(kReturnTypeVoid));
    void_ret_op.erase();
    return true;
  }

  SmallVector<Block *> predecessor_blocks(ret_block->getPredecessors());
  assert(!predecessor_blocks.empty() &&
         "Block with neura.return_void is unreachable.");

  // Seperates predecessor blocks into cond_br and br blocks.
  SmallVector<Block *> cond_br_preds;
  SmallVector<Block *> br_preds;

  for (Block *pred_block : predecessor_blocks) {
    Operation *terminator = pred_block->getTerminator();
    if (isa<neura::CondBr>(terminator)) {
      cond_br_preds.push_back(pred_block);
    } else if (isa<neura::Br>(terminator)) {
      br_preds.push_back(pred_block);
    }
  }

  // Handles br_preds: copies return_void to pred_block, and utilizes a suitable
  // value to trigger it.
  for (Block *pred_block : br_preds) {
    neura::Br br = cast<neura::Br>(pred_block->getTerminator());

    // Finds a suitable trigger value in the predecessor block.
    // In dataflow semantics, even void returns need a value to trigger them.
    // We use the result of the last operation in the predecessor block as the
    // trigger signal.
    Value trigger_value = nullptr;

    // Iterates through operations in reverse order to find the last suitable
    // value.
    for (Operation &op : llvm::reverse(*pred_block)) {
      // Skips the terminator itself.
      if (&op == br) {
        continue;
      }

      // Looks for any suitable value in the predecessor block.
      if (op.getNumResults() > 0) {
        trigger_value = op.getResult(0);
        break;
      }
    }

    if (!trigger_value) {
      assert(false && "No suitable value found in predecessor block.");
    }

    builder.setInsertionPoint(br);
    auto new_ret = builder.create<neura::ReturnOp>(br.getLoc(), trigger_value);
    new_ret->setAttr(kReturnTypeAttr, builder.getStringAttr(kReturnTypeVoid));
    br.erase();
  }

  // If there are no cond_br predecessors, removes the return_void block.
  if (cond_br_preds.empty()) {
    void_ret_op.erase();
    ret_block->erase();
    return true;
  }

  // Handles cond_preds: adds a block argument for the trigger value, and
  // updates each predecessor's terminator to pass the trigger value.
  BlockArgument trigger_arg =
      ret_block->addArgument(builder.getI1Type(), void_ret_op.getLoc());

  // Updates each cond_pred block's terminator to pass the trigger value.
  for (Block *pred_block : cond_br_preds) {
    neura::CondBr cond_br = cast<neura::CondBr>(pred_block->getTerminator());
    Value cond = cond_br.getCondition();
    Value trigger_value = nullptr;

    bool is_true_branch = (cond_br.getTrueDest() == ret_block);
    bool is_false_branch = (cond_br.getFalseDest() == ret_block);

    if (is_true_branch && !is_false_branch) {
      // True branck leads to return_void, uses condition directly.
      trigger_value = cond;
    } else if (!is_true_branch && is_false_branch) {
      // False branch leads to return_void, uses negated condition.
      builder.setInsertionPoint(cond_br);
      Value negated_cond =
          builder.create<neura::NotOp>(cond_br.getLoc(), cond.getType(), cond);
      trigger_value = negated_cond;
    } else {
      assert(false && "Unsupported case: Both branches lead to neura.return.");
    }

    if (trigger_value) {
      SmallVector<Value> true_args(cond_br.getTrueArgs());
      SmallVector<Value> false_args(cond_br.getFalseArgs());

      if (is_true_branch) {
        true_args.push_back(trigger_value);
      }
      if (is_false_branch) {
        false_args.push_back(trigger_value);
      }

      builder.setInsertionPoint(cond_br);
      builder.create<neura::CondBr>(
          cond_br.getLoc(), cond_br.getCondition(), true_args, false_args,
          cond_br.getTrueDest(), cond_br.getFalseDest());
      cond_br.erase();
    }
  }
  // Updates the return_void operation to use the block argument as trigger.
  builder.setInsertionPoint(void_ret_op);
  auto new_ret =
      builder.create<neura::ReturnOp>(void_ret_op.getLoc(), trigger_arg);
  new_ret->setAttr(kReturnTypeAttr, builder.getStringAttr(kReturnTypeVoid));
  void_ret_op.erase();
  return true;
}

// Processes void returns in kernel (same logic as function). Returns false
// if a return cannot be triggered.
static bool processVoidReturnsInKernel(neura::KernelOp kernel_op,
                                       OpBuilder &builder) {
  Region &kernel_region = kernel_op.getBody();

  // Collects all return operations with "void" attribute.
  SmallVector<neura::ReturnOp> ret_void_ops;
  kernel_region.walk([&](neura::ReturnOp ret_op) {
    if (ret_op->hasAttr(kReturnTypeAttr)) {
      if (dyn_cast<StringAttr>(ret_op->getAttr(kReturnTypeAttr)).getValue() ==
          kReturnTypeVoid) {
        ret_void_ops.push_back(ret_op);
      }
    }
  });

  llvm::errs() << "[canonicalize]   Found " << ret_void_ops.size()
               << " void returns in kernel\n";

  // Processes each return_void block.
  for (neura::ReturnOp ret_void_op : ret_void_ops) {
    Block *ret_block = ret_void_op->getBlock();

    if (!processReturnVoidBlock(ret_block, ret_void_op, builder)) {
      return false;
    }
  }
  return true;
}

struct CanonicalizeReturnPass
    : public PassWrapper<CanonicalizeReturnPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CanonicalizeReturnPass)

  StringRef getArgument() const override { return "canonicalize-return"; }
  StringRef getDescription() const override {
    return "Canonicalizes return operations in Neura functions.";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<neura::NeuraDialect, func::FuncDialect>();
  }

  void runOnOperation() override {
    ModuleOp module_op = getOperation();
    OpBuilder builder(module_op.getContext());
    bool has_untriggered_return = false;

    // Processes all functions.
    module_op.walk([&](func::FuncOp func_op) {
      // Checks for neura accelerator attribute.
      auto accel_attr =
          func_op->getAttrOfType<StringAttr>(accel::kAcceleratorAttr);
      if (!accel_attr) {
        return;
      }

      Region &region = func_op.getBody();
      if (region.empty()) {
        return;
      }

      // Step 1: Marks empty returns with "void" attribute.
      processReturns(region, builder);

      if (!isVoidFunction(func_op)) {
        llvm::errs() << "[ctrl2data] Function is not void, no further action "
                        "needed.\n";
        return;
      }

      // Step 2: Collects all return operations with "is_void" attribute.
      SmallVector<neura::ReturnOp> ret_void_ops;
      region.walk([&](neura::ReturnOp ret_op) {
        if (ret_op->hasAttr(kReturnTypeAttr)) {
          if (dyn_cast<StringAttr>(ret_op->getAttr(kReturnTypeAttr))
                  .getValue() == kReturnTypeVoid) {
            ret_void_ops.push_back(ret_op);
          }
        }
      });

      // Step 3: Processes each return_void block.
      for (neura::ReturnOp ret_void_op : ret_void_ops) {
        Block *ret_block = ret_void_op->getBlock();

        if (!processReturnVoidBlock(ret_block, ret_void_op, builder)) {
          has_untriggered_return = true;
          return;
        }
      }
    });

    // Processes all neura.kernel operations.
    // There are two cases to handle:
    // 1) kernel with counters - the return process is triggered by the counter.
    // 2) kernel without counters - same logic as function return.
    module_op.walk([&](neura::KernelOp kernel_op) {
      auto accel_attr =
          kernel_op->getAttrOfType<StringAttr>(accel::kAcceleratorAttr);
      if (!accel_attr) {
        return;
      }

      // Step 1: Processes yields.
      processYields(kernel_op, builder);

      // Step 2: If yields are converted to returns, processes void returns.
      bool has_counter = kernelHasCounter(kernel_op);
      if (!has_counter) {
        llvm::errs() << "[canonicalize] Processing void returns in kernel\n";
        if (!processVoidReturnsInKernel(kernel_op, builder)) {
          has_untriggered_return = true;
        }
      }
    });

    if (has_untriggered_return) {
      signalPassFailure();
    }
  }
};
} // namespace

std::unique_ptr<Pass> mlir::neura::createCanonicalizeReturnPass() {
  return std::make_unique<CanonicalizeReturnPass>();
}