#ifndef NEURA_LOOP_CONTROL_UTILS_H
#define NEURA_LOOP_CONTROL_UTILS_H

#include "NeuraDialect/NeuraOps.h"
#include "mlir/IR/Builders.h"

namespace mlir {
namespace neura {

// Creates the done signal of a loop at the insertion point of the builder and
// returns it. The done signal is the negated valid signal of the
// neura.loop_control granted by itself, so it is valid only once the loop has
// completed.
inline Value createLoopDoneSignal(OpBuilder &builder, Location loc,
                                  Value valid) {
  auto loop_exit = builder.create<NotOp>(loc, valid.getType(), valid);
  return builder
      .create<GrantPredicateOp>(loc, valid.getType(), loop_exit.getResult(),
                                loop_exit.getResult())
      .getResult();
}

// Returns the neura.loop_control whose done signal the value is, or a null
// operation if createLoopDoneSignal did not create the value.
inline LoopControlOp getLoopOfDoneSignal(Value value) {
  auto grant = value.getDefiningOp<GrantPredicateOp>();
  if (!grant || grant.getValue() != grant.getPredicate()) {
    return nullptr;
  }
  auto loop_exit = grant.getValue().getDefiningOp<NotOp>();
  if (!loop_exit) {
    return nullptr;
  }
  auto loop_control = loop_exit.getInput().getDefiningOp<LoopControlOp>();
  if (!loop_control || loop_exit.getInput() != loop_control.getValid()) {
    return nullptr;
  }
  return loop_control;
}

} // namespace neura
} // namespace mlir

#endif // NEURA_LOOP_CONTROL_UTILS_H
