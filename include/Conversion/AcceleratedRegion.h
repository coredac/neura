// AcceleratedRegion.h - Regions that the conversion passes lower to Neura

#ifndef NEURA_ACCELERATED_REGION_H
#define NEURA_ACCELERATED_REGION_H

#include "Common/AcceleratorAttrs.h"
#include "NeuraDialect/NeuraOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/Interfaces/FunctionInterfaces.h"

namespace mlir {
namespace neura {

// Returns true if the operation is a function or a neura.kernel that is
// assigned to the neura accelerator.
inline bool isAcceleratedByNeura(Operation *op) {
  if (!isa<FunctionOpInterface, KernelOp>(op)) {
    return false;
  }
  auto target = op->getAttrOfType<StringAttr>(accel::kAcceleratorAttr);
  return target && target.getValue() == accel::kNeuraTarget;
}

} // namespace neura
} // namespace mlir

#endif // NEURA_ACCELERATED_REGION_H
