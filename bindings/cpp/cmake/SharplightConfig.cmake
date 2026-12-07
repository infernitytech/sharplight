# find_package(Sharplight) for an unpacked Sharplight C API package (docs/c-api.md "Distribution", docs/cpp.md). packaging/c-api/package.sh
# puts this file into the package as lib/cmake/Sharplight/SharplightConfig.cmake, next to a SharplightConfigVersion.cmake it writes:
#
#   list(APPEND CMAKE_PREFIX_PATH /path/to/sharplight-c-<version>-<rid>)     # or -DSharplight_DIR=<package>/lib/cmake/Sharplight
#   find_package(Sharplight 0.6 REQUIRED)
#   target_link_libraries(app PRIVATE sharplight::cpp)                     # or sharplight::native for C
#   sharplight_copy_runtime(app)                                           # the package's lib/ next to the executable
#
# Targets:
#   sharplight::native   the C library: include/sharplight.h, lib/ (Windows: Sharplight.Native.dll with the import library
#                        Sharplight.Native.lib)
#   sharplight::cpp      the header-only C++17 bindings (include/sharplight/*.hpp) over sharplight::native and the threads library
# Variables: Sharplight_INCLUDE_DIR (include/), Sharplight_LIBRARY_DIR (lib/), Sharplight_RUNTIME_FILES (what an executable needs next
# to it or on its library path: the library, Slang and, linux-x64 / win-x64, NVRTC with its headers).
# Function: sharplight_copy_runtime(<target>) copies Sharplight_RUNTIME_FILES next to the target's file after each build: required on
# Windows (DLLs are found next to the executable), the shape to ship on every platform. In the build tree, Linux and macOS executables
# also find the library through the build RPATH CMake gives imported shared libraries.
cmake_minimum_required(VERSION 3.16)

if(TARGET sharplight::native)
    return()
endif()

get_filename_component(_sharplight_prefix "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
set(Sharplight_INCLUDE_DIR "${_sharplight_prefix}/include")
set(Sharplight_LIBRARY_DIR "${_sharplight_prefix}/lib")

if(WIN32)
    set(_sharplight_location "${Sharplight_LIBRARY_DIR}/Sharplight.Native.dll")
    set(_sharplight_implib "${Sharplight_LIBRARY_DIR}/Sharplight.Native.lib")
elseif(APPLE)
    set(_sharplight_location "${Sharplight_LIBRARY_DIR}/libSharplight.Native.dylib")
else()
    set(_sharplight_location "${Sharplight_LIBRARY_DIR}/libSharplight.Native.so")
endif()
foreach(_sharplight_file "${Sharplight_INCLUDE_DIR}/sharplight.h" "${Sharplight_INCLUDE_DIR}/sharplight/sharplight.hpp" "${_sharplight_location}"
        ${_sharplight_implib})
    if(NOT EXISTS "${_sharplight_file}")
        set(Sharplight_FOUND FALSE)
        set(Sharplight_NOT_FOUND_MESSAGE "${_sharplight_file} is missing: ${_sharplight_prefix} is not a complete Sharplight C API package for this platform")
        return()
    endif()
endforeach()

add_library(sharplight::native SHARED IMPORTED)
set_target_properties(sharplight::native PROPERTIES
    IMPORTED_LOCATION "${_sharplight_location}"
    INTERFACE_INCLUDE_DIRECTORIES "${Sharplight_INCLUDE_DIR}")
if(WIN32)
    set_target_properties(sharplight::native PROPERTIES IMPORTED_IMPLIB "${_sharplight_implib}")
elseif(NOT APPLE)
    # The Linux / Android library has no SONAME: linked by its path, the executable would record that absolute path (DT_NEEDED) instead
    # of the name the loader looks up next to it or on the RPATH. IMPORTED_NO_SONAME links it as -lSharplight.Native.
    set_target_properties(sharplight::native PROPERTIES IMPORTED_NO_SONAME TRUE)
endif()

include(CMakeFindDependencyMacro)
find_dependency(Threads)
add_library(sharplight::cpp INTERFACE IMPORTED)
set_target_properties(sharplight::cpp PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${Sharplight_INCLUDE_DIR}"
    INTERFACE_LINK_LIBRARIES "sharplight::native;Threads::Threads"
    INTERFACE_COMPILE_FEATURES cxx_std_17)

# Every file of lib/ but the Windows import library (link time only) and this cmake/ folder.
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

unset(_sharplight_file)
unset(_sharplight_files)
unset(_sharplight_location)
unset(_sharplight_implib)
unset(_sharplight_prefix)
set(Sharplight_FOUND TRUE)
