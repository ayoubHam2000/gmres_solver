#pragma once
#include <cstddef>
#include <type_traits>

#include "f16.hpp"
#include "f20.hpp"
#include "packed_storage.hpp"

/*

std::vector<f20> buf(n);                    // 3n bytes, no padding
Accessor<f20, double> a{buf.data()};
a.store(i, 1.5);
double x = a.load(i);

Accessor<double, double> b{d.data()};       // native path, unchanged

*/

// The accessors are the only place that knows the difference between the
// storage type ST (what sits in memory) and the arithmetic type AT (what the
// BLAS kernels compute in).
//
// A native ST is read with a plain subscript. A packed one (f16, f20) goes
// through its packed_storage specialization -- see packed_storage.hpp for how
// a format registers itself. Nothing below names a format, so a new one costs
// no edit here.

template <typename ST, typename AT>
class ConstAccessor {
    static_assert(!packed_storage<AT>::value,
                  "AT must be a native arithmetic type, never a packed format");

private:
    const ST *data_;

public:
    using arithmetic_type = AT;
    using storage_type    = ST;

    explicit ConstAccessor(const ST *data) noexcept : data_(data) {}

    AT load(std::size_t i) const noexcept {
        if constexpr (packed_storage<ST>::value) {
            return static_cast<AT>(packed_storage<ST>::load(this->data_, i));
        } else {
            return static_cast<AT>(this->data_[i]);
        }
    }
};

template <typename ST, typename AT>
class Accessor {
    static_assert(!packed_storage<AT>::value,
                  "AT must be a native arithmetic type, never a packed format");

private:
    ST *data_;

public:
    using arithmetic_type = AT;
    using storage_type    = ST;

    explicit Accessor(ST *data) noexcept : data_(data) {}

    AT load(std::size_t i) const noexcept {
        if constexpr (packed_storage<ST>::value) {
            return static_cast<AT>(packed_storage<ST>::load(this->data_, i));
        } else {
            return static_cast<AT>(this->data_[i]);
        }
    }

    void store(std::size_t i, const AT val) const noexcept {
        if constexpr (packed_storage<ST>::value) {
            packed_storage<ST>::store(this->data_, i, static_cast<double>(val));
        } else {
            this->data_[i] = static_cast<ST>(val);
        }
    }

    ConstAccessor<ST, AT> to_const() const noexcept {
        return ConstAccessor<ST, AT>{this->data_};
    }
};
