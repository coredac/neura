get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)

add_subdirectory(ArithToNeura)
add_subdirectory(MathToNeura)
add_subdirectory(MathExpToExp2)
add_subdirectory(AffineToNeura)
add_subdirectory(LlvmToNeura)
add_subdirectory(MemRefToNeura)
add_subdirectory(BuiltinToNeura)
add_subdirectory(TorchToNeura)
add_subdirectory(MemrefCopyExpand)
add_subdirectory(VerifyLoweringToNeura)

add_library(MLIRNeuraConversion INTERFACE)

add_dependencies(MLIRNeuraConversion MLIRNeuraConversionIncGen)

target_link_libraries(MLIRNeuraConversion INTERFACE
  MLIRIR
  MLIRPass
  MLIRSupport
  MLIRTransforms
  MLIRNeura
  MLIRNeuraArithToNeuraPass
  MLIRNeuraMathToNeuraPass
  MLIRNeuraMathExpToExp2Pass
  MLIRNeuraAffineToNeuraPass
  MLIRNeuraLlvmToNeuraPass
  MLIRNeuraMemRefToNeuraPass
  MLIRNeuraBuiltinToNeuraPass
  MLIRNeuraTorchToNeuraPass
  MLIRNeuraMemrefCopyExpandPass
  MLIRNeuraVerifyLoweringToNeuraPass
  ${dialect_libs}
)