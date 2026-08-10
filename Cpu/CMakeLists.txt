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

# f16 storage converts half<->float with F16C where the ISA has it; f16.hpp
# falls back to its software path otherwise (correct, just slower, and still
# quicker than the libgcc call a bare _Float16 cast would emit). F16C is Ivy
# Bridge / Piledriver and later, so this does raise the baseline CPU -- turn it
# off for a build that has to run on anything older.
option(GMRES_F16C "Build with -mf16c for hardware half<->float conversion" ON)
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag(-mf16c GMRES_HAVE_MF16C)

# Header-only pieces, carried along so IDEs and `make` dependency tracking see them.
set(GMRES_HEADERS
    Accessor.hpp
    CsrMatrix.hpp
    packed_storage.hpp
    f16.hpp
    f20.hpp
    blas_level1.hpp
    blas_level2.hpp
    gmres.hpp
)

add_library(gmres STATIC gmres.cpp ${GMRES_HEADERS})
target_include_directories(gmres PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# Storage/arithmetic policy overrides (see the aliases in gmres.hpp), matching
# the GPU tree. Empty leaves the header's own default alone. These are PUBLIC
# because main.cpp reports sizeof() of each of them, so the library and the
# benchmark have to agree -- a mismatch here would be an ODR violation, not
# just a wrong banner.
set(GMRES_AT "" CACHE STRING "arithmetic type override, e.g. double")
set(GMRES_MST "" CACHE STRING "matrix value storage type override, e.g. float")
set(GMRES_BASIS_ST "" CACHE STRING "Krylov basis storage type override, e.g. float, f16 or f20")
set(GMRES_VST "" CACHE STRING "vector storage type override, e.g. double")
foreach(gmres_type AT MST BASIS_ST VST)
    if(GMRES_${gmres_type})
        target_compile_definitions(gmres PUBLIC GMRES_${gmres_type}=${GMRES_${gmres_type}})
        message(STATUS "gmres: GMRES_${gmres_type} = ${GMRES_${gmres_type}}")
    endif()
endforeach()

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
    if(GMRES_F16C AND GMRES_HAVE_MF16C)
        target_compile_options(${tgt} PRIVATE -mf16c)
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
