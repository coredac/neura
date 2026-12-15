#include "Conversion/AcceleratedRegion.h"
#include "Conversion/NeuraConversionPasses.h"
#include "NeuraDialect/NeuraDialect.h"
#include "NeuraDialect/NeuraOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Rewrite/FrozenRewritePatternSet.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace {

struct MathExp2ToNeuraFExp2 : public OpRewritePattern<math::Exp2Op> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(math::Exp2Op op,
                                PatternRewriter &rewriter) const override {
    // Converts math Exp2Op to Neura FExp2Op.
    rewriter.replaceOpWithNewOp<neura::FExp2Op>(op, op.getType(),
                                                op.getOperand());
    return success();
  }
};

struct LowerMathToNeuraPass
    : public PassWrapper<LowerMathToNeuraPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerMathToNeuraPass)

  StringRef getArgument() const override { return "lower-math-to-neura"; }
  StringRef getDescription() const override {
    return "Lower math dialect operations to Neura dialect operations";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<mlir::neura::NeuraDialect>();
  }

  void runOnOperation() override {
    RewritePatternSet owned_patterns(&getContext());
    owned_patterns.add<MathExp2ToNeuraFExp2>(&getContext());
    FrozenRewritePatternSet patterns(std::move(owned_patterns));

    getOperation()->walk([&](Operation *op) {
      if (!neura::isAcceleratedByNeura(op)) {
        return;
      }
      for (Region &region : op->getRegions()) {
        if (failed(applyPatternsGreedily(region, patterns))) {
          signalPassFailure();
        }
      }
    });
  }
};
} // namespace

std::unique_ptr<mlir::Pass> mlir::createLowerMathToNeuraPass() {
  return std::make_unique<LowerMathToNeuraPass>();
}
