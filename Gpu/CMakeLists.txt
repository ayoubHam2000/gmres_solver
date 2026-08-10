cmake_minimum_required(VERSION 3.18)

# Which GPU architecture to emit code for.
#
#   auto  ask the driver (the default)
#   keep  whatever CMAKE_CUDA_ARCHITECTURES already says
#   89    an explicit architecture, or a ;-list of them
#
# Detecting this matters more than it looks. CMake seeds
# CMAKE_CUDA_ARCHITECTURES with the *compiler's* default architecture, not the
# machine's, and a mismatch fails silently at build time: the cubin does not
# match the device, so the driver falls back to JIT-compiling the embedded PTX
# -- and that JIT aborts at the first kernel launch whenever the toolkit is
# newer than the driver. CMake's own `native` was also observed guessing low
# here, so ask nvidia-smi directly.
#
# This has to run *before* project(), for a second reason: CMake's own CUDA
# compiler-identification probe (run inside project()/enable_language(CUDA))
# compiles a tiny test file for a hardcoded architecture (compute_52) when no
# -arch is given, with no say from CMAKE_CUDA_ARCHITECTURES. CUDA 13 dropped
# ptxas support for sm_52 entirely, so on a 13.x toolkit project() itself
# fails outright -- before any of the detection logic below gets a chance to
# run. Feeding the probe a real architecture via the CUDAFLAGS env var (which
# CMake's compiler-id step reads) avoids that.
set(GMRES_CUDA_ARCH "auto" CACHE STRING
    "GPU architecture: 'auto' to detect, 'keep' for CMake's default, or e.g. 89")

set(GMRES_DETECTED_ARCH "")
if(GMRES_CUDA_ARCH STREQUAL "auto")
    find_program(GMRES_NVIDIA_SMI nvidia-smi)
    if(GMRES_NVIDIA_SMI)
        execute_process(
            COMMAND ${GMRES_NVIDIA_SMI} --query-gpu=compute_cap --format=csv,noheader
            OUTPUT_VARIABLE GMRES_COMPUTE_CAP
            RESULT_VARIABLE GMRES_SMI_RESULT
            ERROR_QUIET
            OUTPUT_STRIP_TRAILING_WHITESPACE)
        # Multi-GPU machines print one line per device; build for the first.
        if(GMRES_SMI_RESULT EQUAL 0)
            string(REGEX MATCH "([0-9]+)\\.([0-9]+)" GMRES_CC_MATCH "${GMRES_COMPUTE_CAP}")
            if(CMAKE_MATCH_1)
                set(GMRES_DETECTED_ARCH "${CMAKE_MATCH_1}${CMAKE_MATCH_2}")
            endif()
        endif()
    endif()
elseif(NOT GMRES_CUDA_ARCH STREQUAL "keep")
    set(GMRES_DETECTED_ARCH "${GMRES_CUDA_ARCH}")
endif()

# Pick a single architecture to feed the compiler-id probe (a ;-list isn't
# valid for -arch=), falling back to CUDA 13's minimum supported architecture
# when nothing was detected (headless build host, or GMRES_CUDA_ARCH=keep).
set(GMRES_PROBE_ARCH "75")
if(GMRES_DETECTED_ARCH)
    list(GET GMRES_DETECTED_ARCH 0 GMRES_PROBE_ARCH)
endif()

# Guard CMAKE_CUDA_FLAGS before poking CUDAFLAGS: CMAKE_CUDA_FLAGS_INIT also
# reads that same env var, and a stray -arch baked permanently into the
# cached CMAKE_CUDA_FLAGS would conflict with the --generate-code flags
# CMAKE_CUDA_ARCHITECTURES produces for every target. Pre-seeding the cache
# entry here means the later _INIT seeding step is a no-op.
if(NOT DEFINED CACHE{CMAKE_CUDA_FLAGS})
    set(CMAKE_CUDA_FLAGS "" CACHE STRING "Flags used by the CUDA compiler during all build types.")
endif()
set(ENV{CUDAFLAGS} "-arch=sm_${GMRES_PROBE_ARCH}")

project(gmres3_gpu LANGUAGES CXX CUDA)

unset(ENV{CUDAFLAGS})

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(GMRES_CUDA_ARCH STREQUAL "auto")
    if(GMRES_DETECTED_ARCH)
        set(CMAKE_CUDA_ARCHITECTURES "${GMRES_DETECTED_ARCH}")
    else()
        # No driver to ask (build host without a GPU): emit cubins for the
        # common architectures rather than relying on JIT.
        set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89 90)
        message(STATUS "gmres: no GPU detected, building for a default set")
    endif()
elseif(NOT GMRES_CUDA_ARCH STREQUAL "keep")
    set(CMAKE_CUDA_ARCHITECTURES "${GMRES_CUDA_ARCH}")
endif()
message(STATUS "gmres: CUDA architectures = ${CMAKE_CUDA_ARCHITECTURES}")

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
    packed_storage.hpp
    f16.hpp
    f20.hpp
    cuda_utils.cuh
    blas_level1.cuh
    blas_level2.cuh
    gmres.hpp
)

add_library(gmres STATIC gmres.cu ${GMRES_HEADERS})
target_include_directories(gmres PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# Storage/arithmetic policy overrides (see the aliases in gmres.hpp). Empty
# leaves the header's own default alone. These are PUBLIC because main.cpp
# reports sizeof() of each of them, so the library and the benchmark have to
# agree -- a mismatch here would be an ODR violation, not just a wrong banner.
set(GMRES_AT "" CACHE STRING "arithmetic type override, e.g. double")
set(GMRES_MST "" CACHE STRING "matrix value storage type override, e.g. float")
set(GMRES_BASIS_ST "" CACHE STRING "Krylov basis storage type override, e.g. float or f20")
set(GMRES_VST "" CACHE STRING "vector storage type override, e.g. double")
foreach(gmres_type AT MST BASIS_ST VST)
    if(GMRES_${gmres_type})
        target_compile_definitions(gmres PUBLIC GMRES_${gmres_type}=${GMRES_${gmres_type}})
        message(STATUS "gmres: GMRES_${gmres_type} = ${GMRES_${gmres_type}}")
    endif()
endforeach()
# main.cpp is plain C++ and links against the CUDA runtime only through this
# library, so it never needs nvcc.
target_link_libraries(gmres PUBLIC cudart)

add_executable(gmres_bench main.cpp)
target_link_libraries(gmres_bench PRIVATE gmres)

# Host-compiler warnings have to be forwarded through nvcc for the .cu source.
target_compile_options(gmres PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Wshadow>
)
target_compile_options(gmres_bench PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall;-Wextra;-Wshadow>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>
)
if(GMRES_NATIVE)
    target_compile_options(gmres PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-march=native>
    )
    target_compile_options(gmres_bench PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-march=native>
    )
endif()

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
