# Sharplight C++ bindings (docs/cpp.md): a header-only C++17 library over the C API of Sharplight.Native.
#
#   add_subdirectory(path/to/sharplight/bindings/cpp)        # or FetchContent; SHARPLIGHT_ROOT = an unpacked C API package
#   target_link_libraries(app PRIVATE sharplight::cpp)
#
# The C API package (sharplight-c-<version>-<rid>: include/sharplight.h, lib/) is found through SHARPLIGHT_ROOT (CMake variable or
# environment), or SHARPLIGHT_LIBRARY (the folder with the library, as for the Rust and Python bindings) with the header of this
# repository. Copy lib/ next to your executable when you ship it (sharplight_copy_runtime(target); docs/c-api.md, "Build and files").
# The package itself has the headers and a CMake config too (find_package(Sharplight), cmake/SharplightConfig.cmake): no checkout needed.
cmake_minimum_required(VERSION 3.16)
project(sharplight_cpp LANGUAGES CXX)

set(SHARPLIGHT_ROOT "$ENV{SHARPLIGHT_ROOT}" CACHE PATH "An unpacked Sharplight C API package (include/, lib/)")
# ON: the targets, headers and run-time files come from the package's CMake config (find_package(Sharplight), lib/cmake/Sharplight;
# CMAKE_PREFIX_PATH, Sharplight_DIR or SHARPLIGHT_ROOT): checks what the package ships. OFF: this checkout's headers over the package's
# library (development of the bindings).
option(SHARPLIGHT_CPP_FROM_PACKAGE "Use the headers and CMake config of the C API package instead of this checkout's" OFF)

if(SHARPLIGHT_CPP_FROM_PACKAGE)
    find_package(Sharplight CONFIG REQUIRED HINTS "${SHARPLIGHT_ROOT}")
    message(STATUS "Sharplight C++ bindings from the package: ${Sharplight_DIR}")
else()
    find_path(SHARPLIGHT_C_INCLUDE_DIR sharplight.h
        HINTS "${SHARPLIGHT_ROOT}/include" "${CMAKE_CURRENT_LIST_DIR}/../../src/Sharplight.Native/include"
        NO_CMAKE_FIND_ROOT_PATH)
    # Windows: the import library Sharplight.Native.lib (the DLL is next to it).
    find_library(SHARPLIGHT_C_LIBRARY NAMES Sharplight.Native
        HINTS "${SHARPLIGHT_ROOT}/lib" "$ENV{SHARPLIGHT_LIBRARY}"
        NO_CMAKE_FIND_ROOT_PATH)
    if(NOT SHARPLIGHT_C_INCLUDE_DIR OR NOT SHARPLIGHT_C_LIBRARY)
        message(FATAL_ERROR "Sharplight C API not found: set SHARPLIGHT_ROOT to an unpacked sharplight-c package (include/, lib/) "
                            "or SHARPLIGHT_LIBRARY to the folder with the library")
    endif()
    get_filename_component(Sharplight_LIBRARY_DIR "${SHARPLIGHT_C_LIBRARY}" DIRECTORY)

    add_library(sharplight_native SHARED IMPORTED GLOBAL)
    set_target_properties(sharplight_native PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${SHARPLIGHT_C_INCLUDE_DIR}")
    if(WIN32)
        set_target_properties(sharplight_native PROPERTIES
            IMPORTED_IMPLIB "${SHARPLIGHT_C_LIBRARY}"
            IMPORTED_LOCATION "${Sharplight_LIBRARY_DIR}/Sharplight.Native.dll")
    else()
        set_target_properties(sharplight_native PROPERTIES IMPORTED_LOCATION "${SHARPLIGHT_C_LIBRARY}")
        if(NOT APPLE)
            # No SONAME on Linux / Android: linked by path, executables would record the absolute path; -lSharplight.Native instead.
            set_target_properties(sharplight_native PROPERTIES IMPORTED_NO_SONAME TRUE)
        endif()
    endif()
    add_library(sharplight::native ALIAS sharplight_native)

    find_package(Threads REQUIRED)
    add_library(sharplight_cpp INTERFACE)
    target_include_directories(sharplight_cpp INTERFACE "$<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/include>")
    target_link_libraries(sharplight_cpp INTERFACE sharplight::native Threads::Threads)
    target_compile_features(sharplight_cpp INTERFACE cxx_std_17)
    add_library(sharplight::cpp ALIAS sharplight_cpp)

    # As the package config's sharplight_copy_runtime: lib/ but import libraries and folders, next to the executable.
    file(GLOB _sharplight_files LIST_DIRECTORIES false "${Sharplight_LIBRARY_DIR}/*")
    set(Sharplight_RUNTIME_FILES "")
    foreach(_sharplight_file IN LISTS _sharplight_files)
        if(NOT _sharplight_file MATCHES "\\.lib$")
            list(APPEND Sharplight_RUNTIME_FILES "${_sharplight_file}")
        endif()
    endforeach()
    set_property(GLOBAL PROPERTY SHARPLIGHT_RUNTIME_FILES "${Sharplight_RUNTIME_FILES}")
    function(sharplight_copy_runtime target)
        # A global property: the function may be called from another directory scope than the one that found the package.
        get_property(_files GLOBAL PROPERTY SHARPLIGHT_RUNTIME_FILES)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${_files} "$<TARGET_FILE_DIR:${target}>"
            VERBATIM)
    endfunction()
endif()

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
        target_compile_options(${name} PRIVATE /W4 /WX /permissive- /utf-8)
    else()
        target_compile_options(${name} PRIVATE -Wall -Wextra -Wpedantic -Werror -Wshadow -Wconversion -Wno-sign-conversion)
    endif()
    # Linux / macOS run from the build tree against lib/ through the build RPATH; Windows finds DLLs next to the executable only.
    set_target_properties(${name} PROPERTIES BUILD_RPATH "${Sharplight_LIBRARY_DIR}")
    if(WIN32)
        sharplight_copy_runtime(${name})
    endif()
endfunction()

if(SHARPLIGHT_CPP_BUILD_TESTS)
    enable_testing()
    sharplight_cpp_executable(sharplight_tests tests/library_tests.cpp)
    add_test(NAME sharplight_tests COMMAND sharplight_tests)
endif()
if(SHARPLIGHT_CPP_BUILD_EXAMPLES)
    sharplight_cpp_executable(sharplight_chat examples/chat.cpp)
endif()
