#include "Conversion/AcceleratedRegion.h"
#include "Conversion/NeuraConversionPasses.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Rewrite/FrozenRewritePatternSet.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;

namespace {

// Rewrites exp(x) as exp2(x * log2(e)).
struct MathExpToExp2 : public OpRewritePattern<math::ExpOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(math::ExpOp op,
                                PatternRewriter &rewriter) const override {
    Type type = op.getType();
    auto float_type = dyn_cast<FloatType>(getElementTypeOrSelf(type));
    auto shaped_type = dyn_cast<ShapedType>(type);
    if (!float_type || (shaped_type && !shaped_type.hasStaticShape())) {
      return rewriter.notifyMatchFailure(
          op, "expected a float or a statically shaped container of floats");
    }

    // Rounds log2(e) to the precision of the operand.
    llvm::APFloat log2_e(llvm::numbers::log2e);
    bool loses_info = false;
    log2_e.convert(float_type.getFloatSemantics(),
                   llvm::APFloat::rmNearestTiesToEven, &loses_info);
    TypedAttr log2_e_attr;
    if (shaped_type) {
      log2_e_attr = DenseElementsAttr::get(shaped_type, log2_e);
    } else {
      log2_e_attr = FloatAttr::get(float_type, log2_e);
    }

    Location loc = op.getLoc();
    Value log2_e_value = rewriter.create<arith::ConstantOp>(loc, log2_e_attr);
    Value scaled = rewriter.create<arith::MulFOp>(
        loc, op.getOperand(), log2_e_value, op.getFastmath());
    rewriter.replaceOpWithNewOp<math::Exp2Op>(op, scaled, op.getFastmath());
    return success();
  }
};

struct RewriteMathExpToExp2Pass
    : public PassWrapper<RewriteMathExpToExp2Pass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RewriteMathExpToExp2Pass)

  StringRef getArgument() const override { return "rewrite-math-exp-to-exp2"; }
  StringRef getDescription() const override {
    return "Rewrite math.exp as math.exp2 of the operand times log2(e)";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, math::MathDialect>();
  }

  void runOnOperation() override {
    RewritePatternSet owned_patterns(&getContext());
    owned_patterns.add<MathExpToExp2>(&getContext());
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

std::unique_ptr<mlir::Pass> mlir::createRewriteMathExpToExp2Pass() {
  return std::make_unique<RewriteMathExpToExp2Pass>();
}
