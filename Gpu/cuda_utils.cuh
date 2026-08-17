#pragma once
#include "CsrMatrix.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

// Thin CUDA plumbing shared by the BLAS headers and the solver: error checking,
// an owning device buffer, pinned host scalars for reduction read-back, and the
// device-resident CSR matrix.

#define CUDA_CHECK(expr) ::cuda::detail::check((expr), #expr, __FILE__, __LINE__)

namespace cuda {

namespace detail {
inline void check(cudaError_t err, const char *what, const char *file, int line)
{
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error: ") +
                                 cudaGetErrorString(err) + " (" + what + ") at " +
                                 file + ':' + std::to_string(line));
    }
}
} // namespace detail

// Launch failures are asynchronous; cudaGetLastError picks up the ones that are
// detectable at launch time (bad config, too much shared memory) without paying
// for a synchronization.
inline void check_launch(const char *what)
{
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA launch failed in ") + what +
                                 ": " + cudaGetErrorString(err));
    }
}

// Grid size for a grid-stride kernel: enough blocks to cover n, capped so the
// launch stays small on huge inputs (the stride loop handles the rest).
inline int grid_for(std::size_t n, int block_size, int max_blocks = 65535)
{
    const std::size_t needed = (n + block_size - 1) / static_cast<std::size_t>(block_size);
    return static_cast<int>(std::max<std::size_t>(1, std::min<std::size_t>(needed, max_blocks)));
}

// The matching in-kernel half of grid_for. Computed in std::size_t: the
// built-in blockIdx/blockDim are 32-bit, and n is not.
__device__ inline std::size_t global_index()
{
    return static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ inline std::size_t global_stride()
{
    return static_cast<std::size_t>(gridDim.x) * blockDim.x;
}

// ---------------------------------------------------------------------------
// Owning device buffer. Move-only; no implicit copies, because a hidden
// cudaMemcpy in a copy constructor is exactly the kind of cost that should be
// visible at the call site.
// ---------------------------------------------------------------------------
template <typename T>
class DeviceArray {
public:
    DeviceArray() = default;
    explicit DeviceArray(std::size_t n) { allocate(n); }
    ~DeviceArray() { release(); }

    DeviceArray(const DeviceArray &) = delete;
    DeviceArray &operator=(const DeviceArray &) = delete;

    DeviceArray(DeviceArray &&other) noexcept
        : ptr_(other.ptr_), size_(other.size_)
    {
        other.ptr_ = nullptr;
        other.size_ = 0;
    }

    DeviceArray &operator=(DeviceArray &&other) noexcept
    {
        if (this != &other) {
            release();
            ptr_ = other.ptr_;
            size_ = other.size_;
            other.ptr_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    void allocate(std::size_t n)
    {
        release();
        if (n != 0) {
            void *raw = nullptr;
            CUDA_CHECK(cudaMalloc(&raw, n * sizeof(T)));
            ptr_ = static_cast<T *>(raw);
        }
        size_ = n;
    }

    // Grow-only: reallocating a smaller buffer would just churn.
    void ensure(std::size_t n)
    {
        if (n > size_) allocate(n);
    }

    void from_host(const T *src, std::size_t n)
    {
        if (n == 0) return;
        CUDA_CHECK(cudaMemcpy(ptr_, src, n * sizeof(T), cudaMemcpyHostToDevice));
    }

    void from_host(const std::vector<T> &src)
    {
        ensure(src.size());
        from_host(src.data(), src.size());
    }

    void to_host(T *dst, std::size_t n) const
    {
        if (n == 0) return;
        CUDA_CHECK(cudaMemcpy(dst, ptr_, n * sizeof(T), cudaMemcpyDeviceToHost));
    }

    void to_host(std::vector<T> &dst) const { to_host(dst.data(), dst.size()); }

    void zero()
    {
        if (size_ != 0) CUDA_CHECK(cudaMemset(ptr_, 0, size_ * sizeof(T)));
    }

    T *data() noexcept { return ptr_; }
    const T *data() const noexcept { return ptr_; }
    std::size_t size() const noexcept { return size_; }

private:
    void release() noexcept
    {
        if (ptr_ != nullptr) cudaFree(ptr_);
        ptr_ = nullptr;
        size_ = 0;
    }

    T *ptr_ = nullptr;
    std::size_t size_ = 0;
};

// Page-locked host scalar. Every dot/norm2 ends in a 8-byte device-to-host copy;
// out of pinned memory that copy does not go through a staging buffer.
template <typename T>
class PinnedScalar {
public:
    PinnedScalar()
    {
        void *raw = nullptr;
        CUDA_CHECK(cudaHostAlloc(&raw, sizeof(T), cudaHostAllocDefault));
        ptr_ = static_cast<T *>(raw);
        *ptr_ = T{};
    }
    ~PinnedScalar()
    {
        if (ptr_ != nullptr) cudaFreeHost(ptr_);
    }

    PinnedScalar(const PinnedScalar &) = delete;
    PinnedScalar &operator=(const PinnedScalar &) = delete;

    T *get() noexcept { return ptr_; }
    T value() const noexcept { return *ptr_; }

private:
    T *ptr_ = nullptr;
};

// Page-locked host buffer, the k-element counterpart of PinnedScalar. A batched
// reduction brings back one scalar per basis vector in a single copy, and that
// copy is the solver's synchronization point, so it is worth keeping off the
// staging path too.
template <typename T>
class PinnedArray {
public:
    PinnedArray() = default;
    explicit PinnedArray(std::size_t n) { allocate(n); }
    ~PinnedArray() { release(); }

    PinnedArray(const PinnedArray &) = delete;
    PinnedArray &operator=(const PinnedArray &) = delete;

    void allocate(std::size_t n)
    {
        release();
        if (n != 0) {
            void *raw = nullptr;
            CUDA_CHECK(cudaHostAlloc(&raw, n * sizeof(T), cudaHostAllocDefault));
            ptr_ = static_cast<T *>(raw);
        }
        size_ = n;
    }

    // Grow-only, matching DeviceArray::ensure.
    void ensure(std::size_t n)
    {
        if (n > size_) allocate(n);
    }

    T *data() noexcept { return ptr_; }
    const T *data() const noexcept { return ptr_; }
    T operator[](std::size_t i) const noexcept { return ptr_[i]; }
    std::size_t size() const noexcept { return size_; }

private:
    void release() noexcept
    {
        if (ptr_ != nullptr) cudaFreeHost(ptr_);
        ptr_ = nullptr;
        size_ = 0;
    }

    T *ptr_ = nullptr;
    std::size_t size_ = 0;
};

// ---------------------------------------------------------------------------
// Device-resident CSR matrix, uploaded once from a host CsrMatrix.
// ---------------------------------------------------------------------------
template <typename ST, typename IT>
struct DeviceCsrMatrix {
    std::size_t num_rows{};
    std::size_t num_cols{};
    std::size_t nnz{};
    DeviceArray<IT> row_ptrs;
    DeviceArray<IT> col_idxs;
    DeviceArray<ST> values;

    DeviceCsrMatrix() = default;

    explicit DeviceCsrMatrix(const CsrMatrix<ST, IT> &host) { upload(host); }

    void upload(const CsrMatrix<ST, IT> &host)
    {
        num_rows = host.num_rows;
        num_cols = host.num_cols;
        nnz = host.values.size();
        row_ptrs.allocate(host.row_ptrs.size());
        col_idxs.allocate(host.col_idxs.size());
        values.allocate(host.values.size());
        row_ptrs.from_host(host.row_ptrs.data(), host.row_ptrs.size());
        col_idxs.from_host(host.col_idxs.data(), host.col_idxs.size());
        values.from_host(host.values.data(), host.values.size());
    }
};

} // namespace cuda
