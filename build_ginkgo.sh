cat ~/ginkgo/build/build_ginkgo.sh 
#!/usr/bin/env bash
set -euo pipefail

# Workarounds for this cluster's EasyBuild module environment:
#  1. XZ/5.2.5 module's liblzma.so.5 is older than what the system cmake/libarchive
#     needs -> strip that one path from LD_LIBRARY_PATH.
#  2. binutils/2.35 module's ld was built expecting AVX-512, which this node's CPU
#     doesn't support -> crashes with SIGILL. Put /usr/bin first on PATH so the
#     system ld is used instead.
export LD_LIBRARY_PATH="$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -v '/XZ/5.2.5-GCCcore-10.2.0/lib' | paste -sd ':')"
export PATH="/usr/bin:$PATH"

cd "$(dirname "$0")"

cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DGINKGO_BUILD_TESTS=OFF \
    -DGINKGO_BUILD_BENCHMARKS=OFF \
    -DGINKGO_BUILD_EXAMPLES=OFF \
    -DGINKGO_BUILD_REFERENCE=ON \
    -DGINKGO_BUILD_OMP=ON \
    -DGINKGO_MIXED_PRECISION=ON \
    -DGINKGO_ENABLE_BFLOAT16=OFF \
    -DGINKGO_BUILD_CUDA=ON \
    -DGINKGO_DOC_GENERATE_EXAMPLES=OFF \
    -DCMAKE_INSTALL_PREFIX=/home/mouad.haikal/ayoub/ginkgo_lib
make -j $SLURM_CPUS_PER_TASK
