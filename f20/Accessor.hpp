#pragma once
#include <cstddef>
#include <type_traits>

#include "f20.hpp"

// Storage types are native arithmetic types or f20. The arithmetic type AT is
// always native -- f20 is a storage format, never a compute format.
//
// For native ST, load/store are the plain static_cast path. For ST == f20 the
// discarded-branch of `if constexpr` selects the packed path instead, which
// casts the buffer to char* and goes through setf20/getf20. Only one branch is
// ever instantiated, so `data_[i]` is never compiled for f20 (where it would
// not convert to AT anyway).

template <typename ST, typename AT>
class ConstAccessor {
    static_assert(!std::is_same<AT, f20>::value,
                  "AT must be a native arithmetic type, never f20");

private:
    const ST *data_;

public:
    using arithmetic_type = AT;
    using storage_type    = ST;

    explicit ConstAccessor(const ST *data) noexcept : data_(data) {}

    AT load(std::size_t i) const noexcept {
        if constexpr (std::is_same_v<ST, f20>) {
            return static_cast<AT>(
                getf20(reinterpret_cast<const char *>(this->data_), i));
        } else {
            return static_cast<AT>(this->data_[i]);
        }
    }
};

template <typename ST, typename AT>
class Accessor {
    static_assert(!std::is_same<AT, f20>::value,
                  "AT must be a native arithmetic type, never f20");

private:
    ST *data_;

public:
    using arithmetic_type = AT;
    using storage_type    = ST;

    explicit Accessor(ST *data) noexcept : data_(data) {}

    AT load(std::size_t i) const noexcept {
        if constexpr (std::is_same_v<ST, f20>) {
            return static_cast<AT>(
                getf20(reinterpret_cast<const char *>(this->data_), i));
        } else {
            return static_cast<AT>(this->data_[i]);
        }
    }

    void store(std::size_t i, const AT val) const noexcept {
        if constexpr (std::is_same_v<ST, f20>) {
            setf20(reinterpret_cast<char *>(this->data_), i,
                   static_cast<double>(val));
        } else {
            this->data_[i] = static_cast<ST>(val);
        }
    }

    ConstAccessor<ST, AT> to_const() const noexcept {
        return ConstAccessor<ST, AT>{this->data_};
    }
};