#include "Common/AcceleratorAttrs.h"
#include "Conversion/LoweringExemptOps.h"
#include "Conversion/NeuraConversionPasses.h"
#include "NeuraDialect/NeuraDialect.h"
#include "NeuraDialect/NeuraOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/STLExtras.h"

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
// lowering is done, that is, if it is neither a neura operation nor one of the
// exempt operations.
bool needsLoweringToNeura(Operation *op) {
  OperationName name = op->getName();
  return name.getDialectNamespace() !=
             neura::NeuraDialect::getDialectNamespace() &&
         !llvm::is_contained(neura::kOpsExemptFromLoweringToNeura,
                             name.getStringRef());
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
