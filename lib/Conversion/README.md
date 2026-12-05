# Conversion passes

The passes in this directory convert operations of other dialects to the Neura
dialect, and check the result. They are declared in
`include/Conversion/NeuraConversionPasses.td`.

| Option | What it does |
| --- | --- |
| `--lower-affine-to-neura` | Lowers perfectly nested `affine.for` loops to Neura `loop_control` operations |
| `--lower-arith-to-neura` | Lowers `arith` operations |
| `--lower-memref-to-neura` | Lowers `memref.load`, `memref.store` and `memref.alloca` |
| `--lower-builtin-to-neura` | Lowers `builtin.unrealized_conversion_cast` |
| `--lower-llvm-to-neura` | Lowers LLVM dialect operations, and `func.return` |
| `--lower-torch-to-neura` | Lowers torch frontend marker operations |
| `--expand-memref-copy` | Expands `memref.copy` into a nested `affine.for` loop |
| `--verify-lowering-to-neura` | Reports the operations that were not lowered |

## Operations without a lowering

A lowering pass rewrites the operations it has a pattern for and leaves every
other operation in place. It does not fail when it has no pattern, because
another lowering pass may still handle the operation. An operation that no
pass handles therefore stays in the IR.

## Verifying the lowering

`--verify-lowering-to-neura` runs after the last lowering pass of a pipeline.
It looks at every function and `neura.kernel` with `accelerator = "neura"` and
reports each operation inside that is outside the Neura dialect. It reports
all of them in one run, in the order of the IR, and does not change the IR.
The `neura-conversion` pipeline runs it right after `lower-llvm-to-neura`.

From the repository root:

```sh
mlir-neura-opt test/Conversion/verify_lowering/unlowered_op.mlir \
  --assign-accelerator --lower-arith-to-neura --lower-builtin-to-neura \
  --lower-llvm-to-neura --verify-lowering-to-neura
```

exits with status 1. Its output includes these errors, each followed by a note
that shows the operation:

```text
test/Conversion/verify_lowering/unlowered_op.mlir:14:8: error: 'math.exp' op was not lowered to the neura dialect
test/Conversion/verify_lowering/unlowered_op.mlir:15:8: error: 'math.floor' op was not lowered to the neura dialect
test/Conversion/verify_lowering/unlowered_op.mlir:26:10: error: 'math.sqrt' op was not lowered to the neura dialect
```

Code outside the accelerated functions and kernels is not checked.

## Exempt operations

A few operations may stay outside the Neura dialect, because the passes that
follow accept them. The pass does not report them. The list is
`kOpsExemptFromLoweringToNeura` in `include/Conversion/LoweringExemptOps.h`.

| Operation | Why it is exempt |
| --- | --- |
| `func.return` | Only `--lower-llvm-to-neura` converts it to `neura.return`, and some pipelines do not run that pass |
| `memref.alloc` | No pass has a lowering pattern for it |

## When the pass reports an operation

- Add a pattern for the operation to the lowering pass of its dialect, with a
  test under `test/Conversion`.
- Exempt an operation only if every pass that runs after the lowering accepts
  it. Add its name to `kOpsExemptFromLoweringToNeura`, a row to the table
  above, and a case to `test/Conversion/verify_lowering/exempt_ops.mlir`.
