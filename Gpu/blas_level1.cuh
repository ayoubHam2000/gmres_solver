#pragma once
#include "Accessor.hpp"
#include "cuda_utils.cuh"

#include <cmath>
#include <cstddef>
#include <type_traits>

// Level-1 BLAS on the GPU. Same two layers as the CPU version: `blas_*` takes
// accessors and drives the device, the thin wrappers below the divider build the
// accessors from device pointers.
//
// Every entry point here operates on *device* memory and returns only after the
// work it launched is observable: the elementwise kernels are asynchronous (the
// solver's next launch on the same stream is ordered after them), while dot and
// norm2 must synchronize because their result is a host scalar the algorithm
// immediately branches on.

namespace blas {

namespace detail {

constexpr int kBlockSize = 256;
// Bounding the first reduction stage at kBlockSize partials lets a single block
// of kBlockSize threads finish the job in stage two.
constexpr int kMaxReduceBlocks = kBlockSize;

template <typename T>
__device__ T block_reduce_sum(T val)
{
    __shared__ T smem[kBlockSize];
    const int tid = static_cast<int>(threadIdx.x);

    smem[tid] = val;
    __syncthreads();
    for (int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    return smem[0];
}

using cuda::global_index;
using cuda::global_stride;

template <typename XAcc, typename YAcc, typename T>
__global__ void dot_stage1(std::size_t n, XAcc x, YAcc y, T *partial)
{
    T local{};
    for (std::size_t i = global_index(); i < n; i += global_stride())
        local += x.load(i) * y.load(i);

    const T sum = block_reduce_sum(local);
    if (threadIdx.x == 0) partial[blockIdx.x] = sum;
}

template <typename XAcc, typename T>
__global__ void norm2_stage1(std::size_t n, XAcc x, T *partial)
{
    T local{};
    for (std::size_t i = global_index(); i < n; i += global_stride()) {
        const T v = x.load(i);
        local += v * v;
    }

    const T sum = block_reduce_sum(local);
    if (threadIdx.x == 0) partial[blockIdx.x] = sum;
}

template <typename T>
__global__ void reduce_stage2(int count, const T *partial, T *out)
{
    T local{};
    for (int i = static_cast<int>(threadIdx.x); i < count; i += static_cast<int>(blockDim.x))
        local += partial[i];

    const T sum = block_reduce_sum(local);
    if (threadIdx.x == 0) *out = sum;
}

template <typename XAcc, typename YAcc, typename T>
__global__ void axpy_kernel(std::size_t n, T alpha, XAcc x, YAcc y)
{
    for (std::size_t i = global_index(); i < n; i += global_stride())
        y.store(i, y.load(i) + alpha * x.load(i));
}

// --------------------------------------------------------------- batched ops
// The two kernels a block-Gram-Schmidt step is made of: k dot products against
// one vector, and the single update that subtracts all k projections back out.
// Both take the k vectors as one base pointer plus a stride, which is exactly
// how DeviceBasis already lays the Krylov basis out.
//
// grid.y selects the vector, grid.x chunks it. The partials come out laid out
// [vector][chunk] so stage two can give each vector its own block.
template <typename VAcc, typename WAcc, typename T>
__global__ void dot_batch_stage1(std::size_t n, std::size_t stride,
                                 VAcc v, WAcc w, T *partial)
{
    const std::size_t base = static_cast<std::size_t>(blockIdx.y) * stride;
    T local{};
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
        local += v.load(base + i) * w.load(i);

    const T sum = block_reduce_sum(local);
    if (threadIdx.x == 0)
        partial[static_cast<std::size_t>(blockIdx.y) * gridDim.x + blockIdx.x] = sum;
}

template <typename T>
__global__ void reduce_batch_stage2(int count, const T *partial, T *out)
{
    const T *row = partial + static_cast<std::size_t>(blockIdx.x) * count;
    T local{};
    for (int i = static_cast<int>(threadIdx.x); i < count; i += static_cast<int>(blockDim.x))
        local += row[i];

    const T sum = block_reduce_sum(local);
    if (threadIdx.x == 0) out[blockIdx.x] = sum;
}

// w += scale * sum_t alpha[t] * V[t], with alpha already on the device.
//
// One pass over w regardless of k. Done as k separate axpys this is
// k*(read V + read w + write w) = 3kn elements; here it is kn + 2n, so at the
// k ~ 15 a restart of 30 averages it moves under a third of the traffic --
// which is a bigger win than the saved launches.
template <typename VAcc, typename WAcc, typename T>
__global__ void axpy_batch_kernel(std::size_t n, std::size_t stride, int k,
                                  VAcc v, WAcc w, const T *alpha, T scale)
{
    for (std::size_t i = global_index(); i < n; i += global_stride()) {
        T acc{};
        for (int t = 0; t < k; ++t)
            acc += alpha[t] * v.load(static_cast<std::size_t>(t) * stride + i);
        w.store(i, w.load(i) + scale * acc);
    }
}

template <typename XAcc, typename T>
__global__ void scal_kernel(std::size_t n, T alpha, XAcc x)
{
    for (std::size_t i = global_index(); i < n; i += global_stride())
        x.store(i, alpha * x.load(i));
}

template <typename XAcc, typename YAcc>
__global__ void copy_kernel(std::size_t n, XAcc x, YAcc y)
{
    for (std::size_t i = global_index(); i < n; i += global_stride())
        y.store(i, x.load(i));
}

// Scratch space for the two-stage reductions. Allocating it per call would put
// a cudaMalloc on the critical path of every dot product, so it is created once
// and reused; one instance per arithmetic type and per thread.
template <typename T>
struct ReduceWorkspace {
    cuda::DeviceArray<T> partial{kMaxReduceBlocks};
    cuda::DeviceArray<T> result{1};
    cuda::PinnedScalar<T> host_result;
};

template <typename T>
ReduceWorkspace<T> &reduce_workspace()
{
    static thread_local ReduceWorkspace<T> ws;
    return ws;
}

// The batched reduction needs kMaxReduceBlocks partials per vector rather than
// in total, so it cannot share the scratch above. Grown on demand and reused,
// for the same reason: no cudaMalloc on the critical path.
template <typename T>
struct BatchWorkspace {
    cuda::DeviceArray<T> partial;
};

template <typename T>
BatchWorkspace<T> &batch_workspace()
{
    static thread_local BatchWorkspace<T> ws;
    return ws;
}

// Finishes a reduction whose stage-1 partials are already in ws.partial and
// brings the scalar back to the host.
template <typename T>
T finish_reduction(int blocks)
{
    auto &ws = reduce_workspace<T>();
    reduce_stage2<T><<<1, kBlockSize>>>(blocks, ws.partial.data(), ws.result.data());
    cuda::check_launch("reduce_stage2");
    ws.result.to_host(ws.host_result.get(), 1);
    return ws.host_result.value();
}

} // namespace detail

template <typename XAcc, typename YAcc>
typename XAcc::arithmetic_type blas_dot(std::size_t n, const XAcc &x, const YAcc &y)
{
    static_assert(std::is_same_v<typename XAcc::arithmetic_type,
                    typename YAcc::arithmetic_type>);
    using T = typename XAcc::arithmetic_type;

    if (n == 0) return T(0);

    auto &ws = detail::reduce_workspace<T>();
    const int blocks = cuda::grid_for(n, detail::kBlockSize, detail::kMaxReduceBlocks);
    detail::dot_stage1<XAcc, YAcc, T><<<blocks, detail::kBlockSize>>>(n, x, y, ws.partial.data());
    cuda::check_launch("dot_stage1");
    return detail::finish_reduction<T>(blocks);
}


// out[t] = <V[t], w> for t in [0, k), left on the device. Nothing here
// synchronizes: the caller decides when to fetch the k scalars, and a caller
// that only needs them on the device (to feed blas_axpy_batch) never does.
template <typename VAcc, typename WAcc>
void blas_dot_batch(std::size_t n, int k, std::size_t stride,
                    const VAcc &v, const WAcc &w,
                    typename VAcc::arithmetic_type *out)
{
    static_assert(std::is_same_v<typename VAcc::arithmetic_type,
                                 typename WAcc::arithmetic_type>);
    using T = typename VAcc::arithmetic_type;

    if (n == 0 || k <= 0) return;

    const int blocks = cuda::grid_for(n, detail::kBlockSize, detail::kMaxReduceBlocks);
    auto &ws = detail::batch_workspace<T>();
    ws.partial.ensure(static_cast<std::size_t>(k) * blocks);

    detail::dot_batch_stage1<VAcc, WAcc, T>
        <<<dim3(blocks, k), detail::kBlockSize>>>(n, stride, v, w, ws.partial.data());
    cuda::check_launch("dot_batch_stage1");

    detail::reduce_batch_stage2<T>
        <<<k, detail::kBlockSize>>>(blocks, ws.partial.data(), out);
    cuda::check_launch("reduce_batch_stage2");
}

// w += scale * sum_t alpha[t] * V[t]; alpha is a device pointer, typically the
// `out` of the blas_dot_batch just issued, so the coefficients never round-trip
// through the host.
template <typename VAcc, typename WAcc>
void blas_axpy_batch(std::size_t n, int k, std::size_t stride,
                     const VAcc &v, const WAcc &w,
                     const typename WAcc::arithmetic_type *alpha,
                     typename WAcc::arithmetic_type scale)
{
    static_assert(std::is_same_v<typename VAcc::arithmetic_type,
                                 typename WAcc::arithmetic_type>);
    using T = typename WAcc::arithmetic_type;

    if (n == 0 || k <= 0) return;
    const int blocks = cuda::grid_for(n, detail::kBlockSize);
    detail::axpy_batch_kernel<VAcc, WAcc, T>
        <<<blocks, detail::kBlockSize>>>(n, stride, k, v, w, alpha, scale);
    cuda::check_launch("axpy_batch_kernel");
}


template <typename XAcc, typename YAcc>
void blas_axpy(std::size_t n, typename YAcc::arithmetic_type alpha,
          const XAcc &x, const YAcc &y)
{
    static_assert(std::is_same_v<typename XAcc::arithmetic_type,
                                 typename YAcc::arithmetic_type>);
    using T = typename YAcc::arithmetic_type;

    if (n == 0) return;
    const int blocks = cuda::grid_for(n, detail::kBlockSize);
    detail::axpy_kernel<XAcc, YAcc, T><<<blocks, detail::kBlockSize>>>(n, alpha, x, y);
    cuda::check_launch("axpy_kernel");
}


template <typename XAcc>
typename XAcc::arithmetic_type blas_norm2(std::size_t n, const XAcc &x) {
    using T = typename XAcc::arithmetic_type;

    if (n == 0) return T(0);

    auto &ws = detail::reduce_workspace<T>();
    const int blocks = cuda::grid_for(n, detail::kBlockSize, detail::kMaxReduceBlocks);
    detail::norm2_stage1<XAcc, T><<<blocks, detail::kBlockSize>>>(n, x, ws.partial.data());
    cuda::check_launch("norm2_stage1");
    // The square root is one scalar operation on an already-synchronized value;
    // launching a kernel for it would cost more than it saves.
    return std::sqrt(detail::finish_reduction<T>(blocks));
}


template <typename XAcc>
void blas_scal(std::size_t n, typename XAcc::arithmetic_type alpha,
          const XAcc &x)
{
    using T = typename XAcc::arithmetic_type;

    if (n == 0) return;
    const int blocks = cuda::grid_for(n, detail::kBlockSize);
    detail::scal_kernel<XAcc, T><<<blocks, detail::kBlockSize>>>(n, alpha, x);
    cuda::check_launch("scal_kernel");
}


template <typename XAcc, typename YAcc>
void blas_copy(std::size_t n, const XAcc &x, const YAcc &y)
{
    static_assert(std::is_same_v<typename XAcc::arithmetic_type,
                                 typename YAcc::arithmetic_type>);

    if (n == 0) return;
    const int blocks = cuda::grid_for(n, detail::kBlockSize);
    detail::copy_kernel<XAcc, YAcc><<<blocks, detail::kBlockSize>>>(n, x, y);
    cuda::check_launch("copy_kernel");
}

// ##########################################
// ##########################################
// All pointers below are device pointers. The CPU version takes std::vector and
// reads its size(); on the device the length travels separately, so it is the
// first argument everywhere.

// res = x * y
template <typename AT, typename XST, typename YST = XST>
AT dot(std::size_t n, const XST *x, const YST *y) {
    return blas_dot(n, ConstAccessor<XST, AT>{x}, ConstAccessor<YST, AT>{y});
}

// y = alpha * x + y
template <typename AT, typename XST, typename YST = XST>
void axpy(std::size_t n, const XST *x, YST *y, AT alpha) {
    blas_axpy(n, alpha, ConstAccessor<XST, AT>{x}, Accessor<YST, AT>{y});
}

// out[t] = <V[t], w>, t in [0, k). `v` points at V[0] and the vectors are
// `stride` apart; `out` is a device buffer of at least k entries.
template <typename AT, typename VST, typename WST = VST>
void dot_batch(std::size_t n, int k, const VST *v, std::size_t stride,
               const WST *w, AT *out) {
    blas_dot_batch(n, k, stride, ConstAccessor<VST, AT>{v},
                   ConstAccessor<WST, AT>{w}, out);
}

// w += scale * sum_t alpha[t] * V[t]; `alpha` is a device buffer of k entries.
template <typename AT, typename VST, typename WST = VST>
void axpy_batch(std::size_t n, int k, const VST *v, std::size_t stride,
                WST *w, const AT *alpha, AT scale) {
    blas_axpy_batch(n, k, stride, ConstAccessor<VST, AT>{v},
                    Accessor<WST, AT>{w}, alpha, scale);
}

// res = ||x||
template <typename AT, typename XST>
AT norm2(std::size_t n, const XST *x) {
    return blas_norm2(n, ConstAccessor<XST, AT>{x});
}

// x = alpha * x
template <typename AT, typename XST>
void scal(std::size_t n, XST *x, AT alpha) {
    blas_scal(n, alpha, Accessor<XST, AT>{x});
}

// y = x
template <typename AT, typename XST, typename YST = XST>
void copy(std::size_t n, const XST *x, YST *y) {
    blas_copy(n, ConstAccessor<XST, AT>{x}, Accessor<YST, AT>{y});
}

} // namespace blas
