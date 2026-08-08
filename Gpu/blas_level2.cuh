#pragma once
#include "Accessor.hpp"
#include "CsrMatrix.hpp"
#include "cuda_utils.cuh"

#include <cmath>
#include <cstddef>
#include <type_traits>

// Level-2 BLAS on the GPU: sparse matrix-vector products in CSR.
//
// Two parallelizations are kept, because CSR SpMV has no single good one:
//
//   scalar  one thread per row. Threads in a warp walk unrelated rows, so the
//           value/index loads are not coalesced -- but with only a handful of
//           nonzeros per row (a 5-point stencil, say) that costs less than
//           leaving 27 of every 32 lanes idle.
//   vector  one warp per row, finished with a shuffle reduction. Consecutive
//           lanes read consecutive nonzeros, which is what makes long rows fast.
//
// The dispatch below picks between them on the average row length.

namespace blas {

namespace detail {

constexpr int kSpmvBlockSize = 128;
constexpr int kWarpSize = 32;
// Below this many nonzeros per row the idle lanes of the vector kernel cost
// more than the lost coalescing of the scalar one.
constexpr std::size_t kVectorRowThreshold = 8;

using cuda::global_index;
using cuda::global_stride;

template <typename T>
__device__ T warp_reduce_sum(T val)
{
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffffu, val, offset);
    return val;
}

// y <- alpha * A * x + beta * y, with `overwrite` selecting the BLAS beta == 0
// path in which y is written without ever being read.
template <typename ValAcc, typename XAcc, typename YAcc, typename IT>
__global__ void csr_spmv_scalar(std::size_t num_rows, const IT *row_ptrs,
                                const IT *col_idxs,
                                typename YAcc::arithmetic_type alpha,
                                ValAcc values, XAcc x,
                                typename YAcc::arithmetic_type beta, YAcc y,
                                bool overwrite)
{
    using T = typename YAcc::arithmetic_type;

    for (std::size_t row = global_index(); row < num_rows; row += global_stride()) {
        T sum{};
        const IT begin = row_ptrs[row];
        const IT end = row_ptrs[row + 1];

        for (IT k = begin; k < end; ++k) {
            sum += values.load(static_cast<std::size_t>(k)) *
                   x.load(static_cast<std::size_t>(col_idxs[k]));
        }

        y.store(row, overwrite ? alpha * sum : alpha * sum + beta * y.load(row));
    }
}

template <typename ValAcc, typename XAcc, typename YAcc, typename IT>
__global__ void csr_spmv_vector(std::size_t num_rows, const IT *row_ptrs,
                                const IT *col_idxs,
                                typename YAcc::arithmetic_type alpha,
                                ValAcc values, XAcc x,
                                typename YAcc::arithmetic_type beta, YAcc y,
                                bool overwrite)
{
    using T = typename YAcc::arithmetic_type;

    const int lane = static_cast<int>(threadIdx.x) % kWarpSize;
    const std::size_t warp_id =
        (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / kWarpSize;
    const std::size_t warp_stride =
        (static_cast<std::size_t>(gridDim.x) * blockDim.x) / kWarpSize;

    for (std::size_t row = warp_id; row < num_rows; row += warp_stride) {
        const IT begin = row_ptrs[row];
        const IT end = row_ptrs[row + 1];

        T sum{};
        for (IT k = begin + lane; k < end; k += kWarpSize) {
            sum += values.load(static_cast<std::size_t>(k)) *
                   x.load(static_cast<std::size_t>(col_idxs[k]));
        }
        sum = warp_reduce_sum(sum);

        if (lane == 0)
            y.store(row, overwrite ? alpha * sum : alpha * sum + beta * y.load(row));
    }
}

// Single launch point for both SpMV flavours; blas_csr_spmv and
// blas_csr_advanced_spmv differ only in the constants they pass.
template <typename ValAcc, typename XAcc, typename YAcc, typename IT>
void launch_csr_spmv(std::size_t num_rows, std::size_t nnz, const IT *row_ptrs,
                     const IT *col_idxs, typename YAcc::arithmetic_type alpha,
                     const ValAcc &values, const XAcc &x,
                     typename YAcc::arithmetic_type beta, const YAcc &y,
                     bool overwrite)
{
    if (num_rows == 0) return;

    const std::size_t per_row = nnz / num_rows;
    if (per_row < kVectorRowThreshold) {
        const int blocks = cuda::grid_for(num_rows, kSpmvBlockSize);
        csr_spmv_scalar<ValAcc, XAcc, YAcc, IT><<<blocks, kSpmvBlockSize>>>(
            num_rows, row_ptrs, col_idxs, alpha, values, x, beta, y, overwrite);
        cuda::check_launch("csr_spmv_scalar");
    } else {
        const int rows_per_block = kSpmvBlockSize / kWarpSize;
        const int blocks = cuda::grid_for(num_rows, rows_per_block);
        csr_spmv_vector<ValAcc, XAcc, YAcc, IT><<<blocks, kSpmvBlockSize>>>(
            num_rows, row_ptrs, col_idxs, alpha, values, x, beta, y, overwrite);
        cuda::check_launch("csr_spmv_vector");
    }
}

} // namespace detail

template <typename ValAcc, typename XAcc, typename YAcc, typename IT>
void blas_csr_spmv(std::size_t num_rows, std::size_t nnz, const IT *row_ptrs,
              const IT *col_idxs, const ValAcc &values, const XAcc &x,
              const YAcc &y) {
    using T = typename YAcc::arithmetic_type;
    static_assert(std::is_same_v<typename ValAcc::arithmetic_type, T>,
                  "matrix and output accessors must share an arithmetic type");
    static_assert(std::is_same_v<typename XAcc::arithmetic_type, T>,
                  "input and output accessors must share an arithmetic type");

    detail::launch_csr_spmv(num_rows, nnz, row_ptrs, col_idxs, T(1), values, x,
                            T(0), y, /*overwrite=*/true);
}

template <typename ValAcc, typename XAcc, typename YAcc, typename IT>
void blas_csr_advanced_spmv(std::size_t num_rows, std::size_t nnz,
                       const IT *row_ptrs, const IT *col_idxs,
                       typename YAcc::arithmetic_type alpha,
                       const ValAcc &values, const XAcc &x,
                       typename YAcc::arithmetic_type beta, const YAcc &y) {
    using T = typename YAcc::arithmetic_type;
    static_assert(std::is_same_v<typename ValAcc::arithmetic_type, T>,
                  "matrix and output accessors must share an arithmetic type");
    static_assert(std::is_same_v<typename XAcc::arithmetic_type, T>,
                  "input and output accessors must share an arithmetic type");

    // BLAS convention: beta == 0 means y is overwritten, not read. y is then
    // allowed to hold uninitialized garbage, and 0 * NaN would be NaN. The flag
    // is uniform across the grid, so the branch inside the kernel never diverges.
    const bool overwrite = (beta == T{});

    detail::launch_csr_spmv(num_rows, nnz, row_ptrs, col_idxs, alpha, values, x,
                            beta, y, overwrite);
}

// ##########################################
// ##########################################

// y <- A * x
template <typename AT, typename MST, typename VST, typename IT = std::size_t>
void spmv(const cuda::DeviceCsrMatrix<MST, IT> &mat, const VST *x, VST *y) {
   blas_csr_spmv(mat.num_rows, mat.nnz, mat.row_ptrs.data(), mat.col_idxs.data(),
            ConstAccessor<MST, AT>{mat.values.data()},
            ConstAccessor<VST, AT>{x}, Accessor<VST, AT>{y});
}


// y←αAx+βy
template <typename AT, typename MST, typename VST, typename IT = std::size_t>
void advanced_spmv(AT alpha, const cuda::DeviceCsrMatrix<MST, IT> &mat,
                   const VST *x, AT beta, VST *y) {
    blas_csr_advanced_spmv(mat.num_rows, mat.nnz, mat.row_ptrs.data(),
                      mat.col_idxs.data(), alpha,
                      ConstAccessor<MST, AT>{mat.values.data()},
                      ConstAccessor<VST, AT>{x}, beta, Accessor<VST, AT>{y});
}

} // namespace blas
