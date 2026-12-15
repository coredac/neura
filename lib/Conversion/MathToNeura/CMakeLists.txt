include_directories(${CMAKE_CURRENT_BINARY_DIR})

add_mlir_conversion_library(MLIRNeuraMathToNeuraPass
  MathToNeuraPass.cpp

  DEPENDS
  MLIRNeuraConversionIncGen

  LINK_LIBS PUBLIC
    MLIRIR
    MLIRMathDialect
    MLIRPass
    MLIRSupport
    MLIRTransforms
    MLIRNeura
)
