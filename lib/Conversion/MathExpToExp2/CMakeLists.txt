include_directories(${CMAKE_CURRENT_BINARY_DIR})

add_mlir_conversion_library(MLIRNeuraMathExpToExp2Pass
  RewriteMathExpToExp2Pass.cpp

  DEPENDS
  MLIRNeuraConversionIncGen

  LINK_LIBS PUBLIC
    MLIRIR
    MLIRArithDialect
    MLIRMathDialect
    MLIRPass
    MLIRSupport
    MLIRTransforms
    MLIRNeura
)
