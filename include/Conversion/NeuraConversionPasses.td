// NeuraConversionPasses.td - Passes for Neura dialect conversion

#ifndef NEURA_CONVERSION_PASSES_TD
#define NEURA_CONVERSION_PASSES_TD

include "mlir/Pass/PassBase.td"

//=========================================================//
// Neura conversion passes.
//=========================================================//
def RewriteMathExpToExp2 : Pass<"rewrite-math-exp-to-exp2", "ModuleOp"> {
  let summary = "Rewrite math.exp as math.exp2 of the operand times log2(e)";
  let description = [{
    Rewrites math.exp x as math.exp2 (x * log2(e)) in the functions and
    neura.kernel operations assigned to the neura accelerator, so that the
    fexp2 function unit serves both operations. It runs before
    lower-arith-to-neura and lower-math-to-neura, which lower the
    multiplication and the math.exp2.

    The product x * log2(e) is rounded before it is used as the exponent, so
    the result is less accurate than math.exp for large |x|. With an exactly
    rounded exp2, the error in f32 is at most 1.3 ulp for |x| <= 1, 7.9 ulp for
    |x| <= 10 and 64 ulp over the whole range that does not overflow.
  }];
  let constructor = "mlir::createRewriteMathExpToExp2Pass()";
}

def LowerArithToNeura : Pass<"lower-arith-to-neura", "FuncOp"> {
  let summary = "Lower arith to Neura dialect";
  let description =
      [{Lower arith dialect operations to Neura dialect operations.}];
  let constructor = "mlir::createLowerArithToNeuraPass()";
}

def LowerMathToNeura : Pass<"lower-math-to-neura", "ModuleOp"> {
  let summary = "Lower math to Neura dialect";
  let description = [{
    Lowers math dialect operations to Neura dialect operations in the
    functions and neura.kernel operations assigned to the neura accelerator.
    math.exp2 is the only operation it lowers.
  }];
  let constructor = "mlir::createLowerMathToNeuraPass()";
}

def LowerLlvmToNeura : Pass<"lower-llvm-to-neura", "ModuleOp"> {
  let summary = "Lower LLVM to Neura dialect";
  let description = [{Lower LLVM operations to Neura dialect operations.}];
  let constructor = "mlir::createLowerLlvmToNeuraPass()";
}

def LowerMemRefToNeura : Pass<"lower-memref-to-neura", "ModuleOp"> {
  let summary = "Lower MemRef to Neura dialect";
  let description = [{Lower MemRef operations to Neura dialect operations.}];
  let constructor = "mlir::createLowerMemRefToNeuraPass()";
}

def LowerBuiltinToNeura : Pass<"lower-builtin-to-neura", "ModuleOp"> {
  let summary = "Lower Builtin to Neura dialect";
  let description = [{Lower Builtin operations to Neura dialect operations.}];
  let constructor = "mlir::createLowerBuiltinToNeuraPass()";
}

def LowerTorchToNeura : Pass<"lower-torch-to-neura", "ModuleOp"> {
  let summary = "Lower torch frontend marker ops to Neura dialect";
  let description = [{
    Rewrites the opaque frontend marker operation "torch.neura.gather"
    (produced by the PyTorch custom op and stripped of torch types by the
    Python bridge) into the native neura.gather operation. This is a dedicated
    lowering route that bypasses the linalg pipeline used by generic ops.
  }];
  let constructor = "mlir::createLowerTorchToNeuraPass()";
  let dependentDialects = ["mlir::neura::NeuraDialect"];
}

def LowerAffineToNeura : Pass<"lower-affine-to-neura", "func::FuncOp"> {
  let summary =
      "Lower Affine perfect nested loops to Neura loop_control operations";
  let description = [{
    Converts perfectly nested affine.for loops directly to Neura dialect using 
    loop_control operations, avoiding the need to flatten to LLVM IR first.
    This preserves loop structure information for better optimization on 
    dataflow architectures. Loops with the same parent run in program order:
    each one after the first starts from the done signal of the loop before
    it, the negated valid signal of that neura.loop_control granted by itself.
  }];
  let constructor = "mlir::createLowerAffineToNeuraPass()";
  let dependentDialects = ["mlir::neura::NeuraDialect",
                           "mlir::affine::AffineDialect"];
}

def ExpandMemrefCopy : Pass<"expand-memref-copy", "ModuleOp"> {
  let summary = "Expand memref.copy into an explicit nested affine.for loop";
  let description = [{
    Rewrites memref.copy(src, dst) into a nested affine.for loop that loads
    from src and stores to dst element by element. Bufferization commonly
    leaves a trailing memref.copy (e.g. via -buffer-results-to-out-params)
    that no Neura lowering pass understands; this lets it flow through the
    same affine-loop-based path (--lower-affine-to-neura) as the rest of a
    kernel body instead of needing dedicated support for memref.copy itself.
  }];
  let constructor = "mlir::createExpandMemrefCopyPass()";
  let dependentDialects = ["mlir::affine::AffineDialect"];
}

def VerifyLoweringToNeura : Pass<"verify-lowering-to-neura", "ModuleOp"> {
  let summary = "Verify that accelerated regions hold only Neura operations";
  let description = [{
    Fails with an error for every operation outside the Neura dialect that is
    inside a function or a neura.kernel assigned to the neura accelerator. The
    lower-*-to-neura passes leave an operation in place when they have no
    pattern for it, so this pass is run after the last of them to name the
    operations that have no lowering. The operations listed in
    Conversion/LoweringExemptOps.h are not reported, because the passes that
    follow accept them. It does not change the IR.
  }];
  let constructor = "mlir::createVerifyLoweringToNeuraPass()";
}

#endif // NEURA_CONVERSION_PASSES_TD
