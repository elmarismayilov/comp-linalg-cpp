cmake_minimum_required(VERSION 3.16)
project(comp_linalg LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Eigen3 REQUIRED NO_MODULE)

add_library(comp_linalg
    src/triangular.cpp
)

target_include_directories(comp_linalg PUBLIC include)
target_link_libraries(comp_linalg PUBLIC Eigen3::Eigen)

add_executable(run_tests
    tests/test_triangular.cpp
)
target_link_libraries(run_tests PRIVATE comp_linalg)