#pragma once
#include <cstddef>

// The accessors are the only place that knows the difference between the
// storage type ST (what sits in memory) and the arithmetic type AT (what the
// kernels compute in). On the GPU the pointer they wrap is a *device* pointer,
// so load/store must be callable from a kernel; everything else is unchanged
// from the CPU version.
#if defined(__CUDACC__)
#define GMRES_HD __host__ __device__
#else
#define GMRES_HD
#endif

template <typename ST, typename AT>
class ConstAccessor {
private:
    const ST *data_;

public:
    using arithmetic_type = AT;
    using storage_type = ST;

    GMRES_HD explicit ConstAccessor(const ST *data) noexcept : data_(data) {}

    GMRES_HD AT load(std::size_t i) const noexcept {
        return static_cast<AT>(this->data_[i]);
    }
};

template <typename ST, typename AT>
class Accessor {
private:
    ST *data_;

public:
    using arithmetic_type = AT;
    using storage_type = ST;

    GMRES_HD explicit Accessor(ST *data) noexcept : data_(data) {}

    GMRES_HD AT load(std::size_t i) const noexcept {
        return static_cast<AT> (this->data_[i]);
    }

    GMRES_HD void store(std::size_t i, const AT val) const noexcept {
        this->data_[i] = static_cast<ST>(val);
    }

    GMRES_HD ConstAccessor<ST, AT> to_const() const noexcept {
        return ConstAccessor<ST, AT>{this->data_};
    }

};
