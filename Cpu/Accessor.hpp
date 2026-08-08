#pragma once
#include <cstddef>

template <typename ST, typename AT>
class ConstAccessor {
private:
    const ST *data_;
 
public:
    using arithmetic_type = AT;
    using storage_type = ST;
 
    explicit ConstAccessor(const ST *data) noexcept : data_(data) {}
 
    AT load(std::size_t i) const noexcept {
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

    explicit Accessor(ST *data) noexcept : data_(data) {}

    AT load(std::size_t i) const noexcept {
        return static_cast<AT> (this->data_[i]);
    }

    void store(std::size_t i, const AT val) const noexcept {
        this->data_[i] = static_cast<ST>(val);
    }

    ConstAccessor<ST, AT> to_const() const noexcept {
        return ConstAccessor<ST, AT>{this->data_};
    }

};
