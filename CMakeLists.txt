cmake_minimum_required(VERSION 3.16)
project(MaxwellCurlPPR LANGUAGES CXX)

add_executable(quadratic src/quadratic.cpp)
target_compile_features(quadratic PRIVATE cxx_std_17)
target_include_directories(quadratic PRIVATE include)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(quadratic PRIVATE -Wall -Wextra -Wpedantic)
endif()

find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    target_link_libraries(quadratic PRIVATE OpenMP::OpenMP_CXX)
endif()

include(CTest)
if(BUILD_TESTING)
    find_package(Python3 3.8 REQUIRED COMPONENTS Interpreter)
    add_test(NAME quadratic_both_families
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/reproduce.py"
                --executable $<TARGET_FILE:quadratic> --levels 2
                --output "${CMAKE_CURRENT_BINARY_DIR}/smoke")
endif()
