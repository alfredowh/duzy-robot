cmake_minimum_required(VERSION 3.16)
project(m3t_port_tracker CXX)

# Path to the M3T folder inside a clone of https://github.com/DLR-RM/3DObjectTracking
set(M3T_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../3DObjectTracking/M3T" CACHE PATH "Path to M3T")

# Build only the M3T library (not its examples/tests)
set(USE_AZURE_KINECT OFF CACHE BOOL "" FORCE)
set(USE_REALSENSE OFF CACHE BOOL "" FORCE)
set(USE_GTEST OFF CACHE BOOL "" FORCE)
add_subdirectory(${M3T_DIR} m3t_build EXCLUDE_FROM_ALL)

set(CMAKE_CXX_STANDARD 17)
if (NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif ()

add_executable(m3t_port_tracker src/main.cpp)
target_link_libraries(m3t_port_tracker PRIVATE m3t)
