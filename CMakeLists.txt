cmake_minimum_required(VERSION 3.14)
project(NeuralNetFromScratch CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Build with optimizations by default (training is math-heavy)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Show warnings
add_compile_options(-Wall -Wextra -Wpedantic)

# Core library: all the neural network code lives here
add_library(nn_core
  src/Matrix.cpp
  src/Activations.cpp
  src/MnistLoader.cpp
  src/Layer.cpp
  src/Network.cpp
  src/Loss.cpp
  src/Trainer.cpp
  src/ModelIO.cpp
)
target_include_directories(nn_core PUBLIC include)

# Main program
add_executable(nn_app src/main.cpp)
target_link_libraries(nn_app PRIVATE nn_core)

# Unit tests with GoogleTest
include(FetchContent)
FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG        v1.15.2
  GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(googletest)

enable_testing()
add_executable(unit_tests
  tests/test_matrix.cpp
  tests/test_mnist_loader.cpp
  tests/test_network.cpp
  tests/test_training.cpp
  tests/test_modelio.cpp
)
target_link_libraries(unit_tests PRIVATE nn_core GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(unit_tests)