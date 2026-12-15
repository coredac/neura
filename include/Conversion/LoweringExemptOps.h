// LoweringExemptOps.h - Operations that may stay outside the Neura dialect

#ifndef NEURA_LOWERING_EXEMPT_OPS_H
#define NEURA_LOWERING_EXEMPT_OPS_H

#include "llvm/ADT/StringRef.h"

namespace mlir {
namespace neura {

// Names of the operations outside the neura dialect that may stay in a
// function or neura.kernel assigned to the neura accelerator after the
// lower-*-to-neura passes. verify-lowering-to-neura does not report them.
// lib/Conversion/README.md lists them with the reason for each and has to be
// updated together with this list.
constexpr llvm::StringLiteral kOpsExemptFromLoweringToNeura[] = {
    // Stays in pipelines that do not run lower-llvm-to-neura, which is the
    // pass that converts it to neura.return.
    "func.return",
    // Has no lowering pattern in any pass.
    "memref.alloc",
};

} // namespace neura
} // namespace mlir

#endif // NEURA_LOWERING_EXEMPT_OPS_H
