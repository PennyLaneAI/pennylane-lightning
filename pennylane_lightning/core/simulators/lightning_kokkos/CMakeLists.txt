cmake_minimum_required(VERSION 3.26)
set(LOGO [=[
░█░░░▀█▀░█▀▀░█░█░▀█▀░█▀█░▀█▀░█▀█░█▀▀░░░░█░█░█▀█░█░█░█░█░█▀█░█▀▀
░█░░░░█░░█░█░█▀█░░█░░█░█░░█░░█░█░█░█░░░░█▀▄░█░█░█▀▄░█▀▄░█░█░▀▀█
░▀▀▀░▀▀▀░▀▀▀░▀░▀░░▀░░▀░▀░▀▀▀░▀░▀░▀▀▀░▀░░▀░▀░▀▀▀░▀░▀░▀░▀░▀▀▀░▀▀▀
]=])
message(${LOGO})

project(lightning_kokkos
    DESCRIPTION "PennyLane Lightning Kokkos C++ Backend."
    LANGUAGES CXX C
)


##########################
## Enforce C++ Standard ##
##########################
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# Ensure the libraries can see additional libs at same level;
# Required for external deps when loading in Python
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
set(CMAKE_SKIP_BUILD_RPATH FALSE)

#########################
## Set Default Options ##
#########################
option(PLKOKKOS_ENABLE_NATIVE "Enable native CPU build tuning" OFF)
option(PLKOKKOS_ENABLE_WARNINGS "Enable warnings" ON)

# Include macro and functions supporting Kokkos libraries.
include("${pennylane_lightning_SOURCE_DIR}/cmake/support_kokkos.cmake")
if(ENABLE_MPI)
    findMPI_LK(lightning_external_libs)
    target_compile_options(lightning_compile_options INTERFACE "-D_ENABLE_PLKOKKOS_MPI=1")
endif()

set(LKOKKOS_FILES   StateVectorKokkos.cpp
                    CACHE INTERNAL "" FORCE)


if(ENABLE_MPI)
    list(APPEND LKOKKOS_FILES StateVectorKokkosMPI.cpp)
endif()             

add_library(lightning_kokkos STATIC ${LKOKKOS_FILES})
target_compile_options(lightning_compile_options INTERFACE "-D_ENABLE_PLKOKKOS=1")
target_compile_definitions(lightning_kokkos PUBLIC "_ENABLE_PLKOKKOS=1")

if("${PL_BACKEND}" STREQUAL "lightning_amdgpu")
    target_compile_definitions(lightning_kokkos PUBLIC "_ENABLE_PLAMDGPU=1")
endif()

FindKokkos(lightning_external_libs)

target_link_libraries(lightning_kokkos PUBLIC  lightning_compile_options
                                            lightning_external_libs
                                            lightning_base
                                            lightning_gates
                                            lightning_utils
                                            lightning_kokkos_utils
                                            lightning_kokkos_gates
                                            )
target_include_directories(lightning_kokkos PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
set_property(TARGET lightning_kokkos PROPERTY POSITION_INDEPENDENT_CODE ON)
if(PLKOKKOS_ENABLE_NATIVE)
    target_compile_options(lightning_kokkos PRIVATE -march=native)
endif()

###############################################################################
# Include subdirectories
###############################################################################
set(COMPONENT_SUBDIRS   algorithms
                        bindings
                        catalyst
                        gates
                        measurements
                        observables
                        utils
                        )

foreach(COMP ${COMPONENT_SUBDIRS})
    add_subdirectory(${COMP})
endforeach()

if("${PL_BACKEND}" STREQUAL "lightning_amdgpu")
    add_library(lightning_amdgpu ALIAS lightning_kokkos)
    add_library(lightning_amdgpu_algorithms ALIAS lightning_kokkos_algorithms)
    add_library(lightning_amdgpu_observables ALIAS lightning_kokkos_observables)
    add_library(lightning_amdgpu_bindings ALIAS lightning_kokkos_bindings)
    add_library(lightning_amdgpu_measurements ALIAS lightning_kokkos_measurements)
endif()

if (BUILD_TESTS)
    enable_testing()
    add_subdirectory("tests")
endif()
