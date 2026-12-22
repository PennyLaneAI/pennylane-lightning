cmake_minimum_required(VERSION 3.26)

project(lightning_base LANGUAGES CXX)

add_library(lightning_base INTERFACE)

target_include_directories(lightning_base INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(lightning_base INTERFACE  lightning_compile_options
                                                lightning_external_libs
                                                lightning_utils
                                                )

set_property(TARGET lightning_base PROPERTY POSITION_INDEPENDENT_CODE ON)

if (BUILD_TESTS AND NOT DEFINED PL_CLIFFISH)
    enable_testing()
    add_subdirectory("tests")
endif()
