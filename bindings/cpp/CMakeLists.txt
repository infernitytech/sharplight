# Sharplight C++ bindings (docs/cpp.md): a header-only C++17 library over the C API of Sharplight.Native.
#
#   add_subdirectory(path/to/sharplight/bindings/cpp)        # or FetchContent; SHARPLIGHT_ROOT = an unpacked C API package
#   target_link_libraries(app PRIVATE sharplight::cpp)
#
# The C API package (sharplight-c-<version>-<rid>: include/sharplight.h, lib/) is found through SHARPLIGHT_ROOT (CMake variable or
# environment), or SHARPLIGHT_LIBRARY (the folder with the library, as for the Rust and Python bindings) with the header of this
# repository. Copy lib/ next to your executable when you ship it (docs/c-api.md, "Build and files").
cmake_minimum_required(VERSION 3.16)
project(sharplight_cpp LANGUAGES CXX)

set(SHARPLIGHT_ROOT "$ENV{SHARPLIGHT_ROOT}" CACHE PATH "An unpacked Sharplight C API package (include/, lib/)")

find_path(SHARPLIGHT_C_INCLUDE_DIR sharplight.h
    HINTS "${SHARPLIGHT_ROOT}/include" "${CMAKE_CURRENT_LIST_DIR}/../../src/Sharplight.Native/include"
    NO_CMAKE_FIND_ROOT_PATH)
find_library(SHARPLIGHT_C_LIBRARY NAMES Sharplight.Native
    HINTS "${SHARPLIGHT_ROOT}/lib" "$ENV{SHARPLIGHT_LIBRARY}"
    NO_CMAKE_FIND_ROOT_PATH)
if(NOT SHARPLIGHT_C_INCLUDE_DIR OR NOT SHARPLIGHT_C_LIBRARY)
    message(FATAL_ERROR "Sharplight C API not found: set SHARPLIGHT_ROOT to an unpacked sharplight-c package (include/, lib/) "
                        "or SHARPLIGHT_LIBRARY to the folder with the library")
endif()
get_filename_component(SHARPLIGHT_C_LIBRARY_DIR "${SHARPLIGHT_C_LIBRARY}" DIRECTORY)

# The C library (on Windows SHARPLIGHT_C_LIBRARY is the import library Sharplight.Native.lib).
add_library(sharplight_native UNKNOWN IMPORTED GLOBAL)
set_target_properties(sharplight_native PROPERTIES
    IMPORTED_LOCATION "${SHARPLIGHT_C_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${SHARPLIGHT_C_INCLUDE_DIR}")
add_library(sharplight::native ALIAS sharplight_native)

find_package(Threads REQUIRED)
add_library(sharplight_cpp INTERFACE)
target_include_directories(sharplight_cpp INTERFACE "$<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/include>")
target_link_libraries(sharplight_cpp INTERFACE sharplight::native Threads::Threads)
target_compile_features(sharplight_cpp INTERFACE cxx_std_17)
add_library(sharplight::cpp ALIAS sharplight_cpp)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(SHARPLIGHT_CPP_TOP_LEVEL ON)
else()
    set(SHARPLIGHT_CPP_TOP_LEVEL OFF)
endif()
option(SHARPLIGHT_CPP_BUILD_TESTS "Build the tests of the C++ bindings" ${SHARPLIGHT_CPP_TOP_LEVEL})
option(SHARPLIGHT_CPP_BUILD_EXAMPLES "Build the examples of the C++ bindings" ${SHARPLIGHT_CPP_TOP_LEVEL})

function(sharplight_cpp_executable name source)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE sharplight::cpp)
    if(MSVC)
        target_compile_options(${name} PRIVATE /W4 /WX /permissive-)
    else()
        target_compile_options(${name} PRIVATE -Wall -Wextra -Wpedantic -Werror -Wshadow -Wconversion -Wno-sign-conversion)
    endif()
    # Run from the build tree against the package's lib/ (Windows: copy the DLLs next to the executable instead).
    set_target_properties(${name} PROPERTIES BUILD_RPATH "${SHARPLIGHT_C_LIBRARY_DIR}")
endfunction()

if(SHARPLIGHT_CPP_BUILD_TESTS)
    enable_testing()
    sharplight_cpp_executable(sharplight_tests tests/library_tests.cpp)
    add_test(NAME sharplight_tests COMMAND sharplight_tests)
endif()
if(SHARPLIGHT_CPP_BUILD_EXAMPLES)
    sharplight_cpp_executable(sharplight_chat examples/chat.cpp)
endif()
