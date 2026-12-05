cmake_minimum_required(VERSION 3.20)
project(forge_host_checks LANGUAGES CXX)
enable_testing()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
get_filename_component(root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
add_subdirectory("${root}/external/googletest" googletest EXCLUDE_FROM_ALL)
add_executable(forge_host_checks
  "${root}/taichi/common/json.cpp"
  "${root}/tests/cpp/common/json_test.cpp"
  "${root}/taichi/program/primitive_workspace.cpp"
  "${root}/tests/cpp/program/primitive_workspace_test.cpp")
target_include_directories(forge_host_checks PRIVATE "${root}")
target_link_libraries(forge_host_checks PRIVATE gtest_main)
include(GoogleTest)
gtest_discover_tests(forge_host_checks)
