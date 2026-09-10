cmake_minimum_required(VERSION 3.20)

project(msurv LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3")

include(CTest)
enable_testing()

add_library(msurv_quant
    src/quant.cpp
)

target_include_directories(msurv_quant PUBLIC include)

target_compile_options(msurv_quant PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    -Wconversion
    -Wsign-conversion
)

add_library(msurv_bridge SHARED
    src/bridge.cpp
)

target_link_libraries(msurv_bridge PRIVATE msurv_quant)
set_target_properties(msurv_bridge PROPERTIES OUTPUT_NAME msurv_quant)

add_executable(test_quant tests/test_quant.cpp)
target_link_libraries(test_quant PRIVATE msurv_quant)
target_compile_options(test_quant PRIVATE -Wall -Wextra -Wpedantic)

add_executable(bench_quant bench/bench_quant.cpp)
target_link_libraries(bench_quant PRIVATE msurv_quant)
target_compile_options(bench_quant PRIVATE -Wall -Wextra -Wpedantic)

add_test(NAME test_quant COMMAND test_quant)
