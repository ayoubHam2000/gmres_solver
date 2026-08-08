cmake_minimum_required(VERSION 3.16)
project(gmres3 LANGUAGES CXX)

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

option(GMRES_NATIVE "Build with -march=native (not portable between machines)" OFF)

# Header-only pieces, carried along so IDEs and `make` dependency tracking see them.
set(GMRES_HEADERS
    Accessor.hpp
    CsrMatrix.hpp
    blas_level1.hpp
    blas_level2.hpp
    gmres.hpp
)

add_library(gmres STATIC gmres.cpp ${GMRES_HEADERS})
target_include_directories(gmres PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(gmres_bench main.cpp)
target_link_libraries(gmres_bench PRIVATE gmres)

foreach(tgt gmres gmres_bench)
    target_compile_options(${tgt} PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall;-Wextra;-Wshadow>
        $<$<CXX_COMPILER_ID:MSVC>:/W4>
    )
    if(GMRES_NATIVE)
        target_compile_options(${tgt} PRIVATE
            $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-march=native>
        )
    endif()
endforeach()

# `ctest` runs a few small solves and fails if any of them stops short of its
# tolerance -- gmres_bench returns 1 when it does not converge.
include(CTest)
if(BUILD_TESTING)
    add_test(NAME smoke_symmetric
             COMMAND gmres_bench -n 40 -c 0 -m 20 -i 2000 -r 1e-10 -k 1)
    add_test(NAME smoke_nonsymmetric
             COMMAND gmres_bench -n 40 -c 0.3 -m 20 -i 2000 -r 1e-10 -k 1)
    add_test(NAME smoke_restart_1
             COMMAND gmres_bench -n 20 -c 0.2 -m 1 -i 4000 -r 1e-8 -k 1)
    add_test(NAME smoke_abs_tol
             COMMAND gmres_bench -n 30 -c 0.1 -m 15 -i 2000 -r 0 -a 1e-9 -k 1)
endif()
