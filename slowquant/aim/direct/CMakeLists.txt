cmake_minimum_required(VERSION 3.16)
project(slowquant_aim_direct LANGUAGES C)

option(AIM_DIRECT "Build optional direct libaim 0.0.1 C17 bridge" OFF)

if(NOT AIM_DIRECT)
    message(STATUS "SlowQuant AIM_DIRECT is OFF (default); skipping direct libaim bridge build.")
    return()
endif()

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

add_library(slowquant_aim_direct SHARED
    amalgamation/aim.c
    slowquant_aim_bridge.c
)
target_include_directories(slowquant_aim_direct PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/amalgamation
)
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(slowquant_aim_direct PRIVATE -O2 -ffp-contract=off)
endif()
target_link_libraries(slowquant_aim_direct PRIVATE m pthread)
