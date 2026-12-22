cmake_minimum_required(VERSION 3.16)
project(comp_linalg LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Eigen3 REQUIRED NO_MODULE)

add_library(comp_linalg
    src/triangular.cpp
    src/lu.cpp
)

target_include_directories(comp_linalg PUBLIC include)
target_link_libraries(comp_linalg PUBLIC Eigen3::Eigen)

add_executable(test_triangular tests/test_triangular.cpp)
target_link_libraries(test_triangular PRIVATE comp_linalg)

add_executable(test_lu tests/test_lu.cpp)
target_link_libraries(test_lu PRIVATE comp_linalg)