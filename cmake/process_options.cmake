##############################################################################
# This file processes options:
# ENABLE_WARNINGS, ENABLE_NATIVE, ENABLE_OPENMP
# and produces interface libraries:
# lightning_compile_options and lightning_external_libs.
##############################################################################

# Include this file only once
include_guard()

option(PLLGPU_DISABLE_CUDA_SAFETY "Build without CUDA call safety checks" OFF)

if (WIN32)
    # Increasing maximum full-path length allowed.
  message("Setting default path length to 240 characters")
  set(CMAKE_OBJECT_PATH_MAX 240)
endif ()

# Check GCC version
if ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "GNU")
    if (CMAKE_CXX_COMPILER_VERSION VERSION_LESS 10.4)
        message(FATAL_ERROR "GCC version must be at least 10.4")
    endif()
endif()

# Set compile flags and library dependencies
add_library(lightning_compile_options INTERFACE)
add_library(lightning_external_libs INTERFACE)

# C++20 is required.
target_compile_features(lightning_compile_options INTERFACE cxx_std_20)

if(MSVC) # For M_PI
    target_compile_options(lightning_compile_options INTERFACE /D_USE_MATH_DEFINES)
endif()

# Add -fwrapv, -fno-plt in Clang
if ((CMAKE_CXX_COMPILER_ID STREQUAL "Clang") OR (CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM"))
    target_compile_options(lightning_compile_options INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:-fwrapv;-fno-plt>)
# Add -fwrapv, -fno-plt, -pipe in GCC
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(lightning_compile_options INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:-fwrapv;-fno-plt;-pipe>)
endif()

if(ENABLE_CLANG_TIDY)
    if(NOT DEFINED CLANG_TIDY_BINARY)
        set(CLANG_TIDY_BINARY clang-tidy)
    endif()
    message(STATUS "Using CLANG_TIDY_BINARY=${CLANG_TIDY_BINARY}")
    set(LIGHTNING_CLANG_TIDY ${CLANG_TIDY_BINARY};
                             --config-file=${pennylane_lightning_SOURCE_DIR}/pennylane_lightning/.clang-tidy;
                             -extra-arg=-std=c++20;
    )
    # CUDA cleanup and nanobind move wrappers can still call throwing error
    # handlers. Keep exception-escape enabled for builds without Lightning-GPU.
    if("lightning_gpu" IN_LIST PL_BACKEND)
        list(APPEND LIGHTNING_CLANG_TIDY --checks=-bugprone-exception-escape)
    endif()
    # clang-tidy does not see the GCC builtin headers such as omp.h. -idirafter
    # keeps clang's own builtin headers first.
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=include
                        RESULT_VARIABLE _gcc_include_rc
                        OUTPUT_VARIABLE GCC_BUILTIN_INCLUDE_DIR
                        OUTPUT_STRIP_TRAILING_WHITESPACE)
        if(_gcc_include_rc EQUAL 0 AND IS_DIRECTORY "${GCC_BUILTIN_INCLUDE_DIR}")
            list(APPEND LIGHTNING_CLANG_TIDY -extra-arg=-idirafter${GCC_BUILTIN_INCLUDE_DIR})
        endif()
    endif()
endif()

# Sets CXX_CLANG_TIDY on the targets defined in `dir` and in its subdirectories
# under pennylane_lightning/. Dependencies built from source (FetchContent,
# nanobind-static) are left out so that only Lightning code is checked.
function(lightning_set_clang_tidy dir)
    get_property(targets DIRECTORY "${dir}" PROPERTY BUILDSYSTEM_TARGETS)
    foreach(target IN LISTS targets)
        get_target_property(target_type ${target} TYPE)
        if(NOT target MATCHES "^nanobind" AND
           target_type MATCHES "^(STATIC|SHARED|MODULE|OBJECT)_LIBRARY$|^EXECUTABLE$")
            set_target_properties(${target} PROPERTIES CXX_CLANG_TIDY "${LIGHTNING_CLANG_TIDY}")
        endif()
    endforeach()

    set(lightning_dir "${pennylane_lightning_SOURCE_DIR}/pennylane_lightning")
    get_property(subdirs DIRECTORY "${dir}" PROPERTY SUBDIRECTORIES)
    foreach(subdir IN LISTS subdirs)
        cmake_path(IS_PREFIX lightning_dir "${subdir}" NORMALIZE is_lightning_dir)
        if(is_lightning_dir)
            lightning_set_clang_tidy("${subdir}")
        endif()
    endforeach()
endfunction()

if(ENABLE_COVERAGE)
    message(STATUS "ENABLE_COVERAGE is ON.")
    target_compile_options(lightning_compile_options INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:-fprofile-arcs;-ftest-coverage>)
    target_link_libraries(lightning_external_libs INTERFACE gcov)
endif()

if(ENABLE_WARNINGS)
    message(STATUS "ENABLE_WARNINGS is ON.")
    if(MSVC)
        target_compile_options(lightning_compile_options INTERFACE $<$<COMPILE_LANGUAGE:CXX>:/W4;/WX>)
    else()
        target_compile_options(lightning_compile_options INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Werror>)
    endif()
else()
    message(STATUS "ENABLE_WARNINGS is OFF.")
endif()

if(ENABLE_NATIVE)
    message(STATUS "ENABLE_NATIVE is ON. Using -march=native.")
    target_compile_options(lightning_compile_options INTERFACE -march=native)
endif()


if(PLLGPU_DISABLE_CUDA_SAFETY)
    target_compile_options(lightning_compile_options INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-DCUDA_UNSAFE>)
endif()

if(ENABLE_OPENMP)
    message(STATUS "ENABLE_OPENMP is ON.")
    find_package(OpenMP)
    if(NOT OpenMP_CXX_FOUND)
        message(FATAL_ERROR "OpenMP is enabled but not found.\n"
            "Install OpenMP or set ENABLE_OPENMP OFF.")
    endif()
    target_compile_options(lightning_compile_options INTERFACE "-DPL_USE_OMP=1")
    target_link_libraries(lightning_external_libs INTERFACE OpenMP::OpenMP_CXX)
else()
    message(STATUS "ENABLE_OPENMP is OFF.")
endif()

if (UNIX AND (${CMAKE_SYSTEM_PROCESSOR} MATCHES "(AMD64)|(X64)|(x64)|(x86_64)"))
    message(STATUS "ENABLE AVX for X64 on UNIX compatible system.")
    target_compile_options(lightning_compile_options INTERFACE -mavx)
endif()
