#include "Common/AcceleratorAttrs.h"
#include "Conversion/NeuraConversionPasses.h"
#include "NeuraDialect/NeuraDialect.h"
#include "NeuraDialect/NeuraOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace {

// Returns true if the operation is a function or a neura.kernel that is
// assigned to the neura accelerator.
bool isAcceleratedByNeura(Operation *op) {
  if (!isa<FunctionOpInterface, neura::KernelOp>(op)) {
    return false;
  }
  auto target = op->getAttrOfType<StringAttr>(accel::kAcceleratorAttr);
  return target && target.getValue() == accel::kNeuraTarget;
}

// Returns true if the operation has to be in the neura dialect once the
// lowering is done. func.return and memref.alloc are exempt: pipelines that do
// not run lower-llvm-to-neura keep func.return, lower-memref-to-neura has no
// pattern for memref.alloc, and the later passes accept both.
bool needsLoweringToNeura(Operation *op) {
  if (isa<func::ReturnOp, memref::AllocOp>(op)) {
    return false;
  }
  return op->getName().getDialectNamespace() !=
         neura::NeuraDialect::getDialectNamespace();
}

struct VerifyLoweringToNeuraPass
    : public PassWrapper<VerifyLoweringToNeuraPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VerifyLoweringToNeuraPass)

  StringRef getArgument() const override { return "verify-lowering-to-neura"; }
  StringRef getDescription() const override {
    return "Verify that accelerated regions hold only Neura operations";
  }

  void runOnOperation() override {
    getOperation()->walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (!isAcceleratedByNeura(op)) {
        return WalkResult::advance();
      }
      // Reports every operation, in the order of the IR, so that one run lists
      // all the missing lowerings.
      op->walk<WalkOrder::PreOrder>([&](Operation *nested_op) {
        if (nested_op != op && needsLoweringToNeura(nested_op)) {
          nested_op->emitOpError("was not lowered to the neura dialect");
          signalPassFailure();
        }
      });
      // The walk above already covered the operations nested in this one.
      return WalkResult::skip();
    });
  }
};
} // namespace

namespace mlir {
std::unique_ptr<Pass> createVerifyLoweringToNeuraPass() {
  return std::make_unique<VerifyLoweringToNeuraPass>();
}
} // namespace mlir
