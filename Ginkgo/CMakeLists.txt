cmake_minimum_required(VERSION 3.16)

project(gmres_solver LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# A benchmark built at -O0 measures nothing useful, so default to Release for
# single-config generators when the user did not pick a build type.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
                 Debug Release RelWithDebInfo MinSizeRel)
endif()

set(GINKGO_INSTALL_FOLDER "/home/aben-ham/bin/lib/ginkgo")
find_package(Ginkgo REQUIRED PATHS ${GINKGO_INSTALL_FOLDER})

add_executable(gmres_solver main.cpp)
target_link_libraries(gmres_solver Ginkgo::ginkgo)

target_compile_options(gmres_solver PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall;-Wextra>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>
)

# libginkgo lives outside the default loader path, so bake its location into the
# binary; otherwise running it needs LD_LIBRARY_PATH set by hand.
set_target_properties(gmres_solver PROPERTIES
    BUILD_RPATH "${GINKGO_INSTALL_FOLDER}/lib"
    INSTALL_RPATH "${GINKGO_INSTALL_FOLDER}/lib"
)

# The same smoke solves the hand-written builds run, so a regression in any of
# the three shows up the same way. gmres_solver returns 1 when it does not
# converge.
include(CTest)
if(BUILD_TESTING)
    add_test(NAME smoke_symmetric
             COMMAND gmres_solver -n 40 -c 0 -m 20 -i 2000 -r 1e-10 -k 1)
    add_test(NAME smoke_nonsymmetric
             COMMAND gmres_solver -n 40 -c 0.3 -m 20 -i 2000 -r 1e-10 -k 1)
    add_test(NAME smoke_restart_1
             COMMAND gmres_solver -n 20 -c 0.2 -m 1 -i 4000 -r 1e-8 -k 1)
    add_test(NAME smoke_abs_tol
             COMMAND gmres_solver -n 30 -c 0.1 -m 15 -i 2000 -r 0 -a 1e-9 -k 1)
    add_test(NAME smoke_reduce1
             COMMAND gmres_solver -n 40 -c 0.3 -m 20 -i 2000 -r 1e-8 -k 1 -p reduce1)
endif()
