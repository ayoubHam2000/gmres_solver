#pragma once
#include "Accessorf20.hpp"
#include <vector>
#include <cmath>
#include <cstddef>

namespace blas {

    template <typename XAcc, typename YAcc>
    typename XAcc::arithmetic_type blas_dot(std::size_t n, const XAcc &x, const YAcc &y)
    {
        static_assert(std::is_same_v<typename XAcc::arithmetic_type,
                        typename YAcc::arithmetic_type>);
        using T = typename XAcc::arithmetic_type;
    
        auto res = T(0);
        for (std::size_t i = 0; i < n; i++) {
            res += x.load(i) * y.load(i);
        }
        return res;
    }
    
    
    template <typename XAcc, typename YAcc>
    void blas_axpy(std::size_t n, typename YAcc::arithmetic_type alpha,
              const XAcc &x, const YAcc &y)
    {
        static_assert(std::is_same_v<typename XAcc::arithmetic_type,
                                     typename YAcc::arithmetic_type>);
        for (std::size_t i = 0; i < n; ++i) {
            y.store(i, y.load(i) + alpha * x.load(i));
        }
    }
    
    
    template <typename XAcc>
    typename XAcc::arithmetic_type blas_norm2(std::size_t n, const XAcc &x) {
        using T = typename XAcc::arithmetic_type;
    
        auto acc = T(0);
        for (std::size_t i = 0; i < n; ++i) {
            acc += x.load(i) * x.load(i);
        }
        return std::sqrt(acc);
    }
    
    
    template <typename XAcc>
    void blas_scal(std::size_t n, typename XAcc::arithmetic_type alpha,
              const XAcc &x)
    {
        for (std::size_t i = 0; i < n; ++i) {
            x.store(i, alpha * x.load(i));
        }
    }
    
    
    template <typename XAcc, typename YAcc>
    void blas_copy(std::size_t n, const XAcc &x, const YAcc &y)
    {
        static_assert(std::is_same_v<typename XAcc::arithmetic_type,
                                     typename YAcc::arithmetic_type>);
    
        for (std::size_t i = 0; i < n; ++i) {
            y.store(i, x.load(i));
        }
    }
    
    // ##########################################
    // ##########################################
    
    // res = x * y
    template <typename AT, typename XST, typename YST = XST>
    AT dot(const std::vector<XST> &x, const std::vector<YST> &y) {
        return blas_dot(x.size(), ConstAccessor<XST, AT>{x.data()}, ConstAccessor<YST, AT>{y.data()});
    }
    
    // y = alpha * x + y
    template <typename AT, typename XST, typename YST = XST>
    void axpy(const std::vector<XST> &x, std::vector<YST> &y, AT alpha) {
        blas_axpy(x.size(), alpha, ConstAccessor<XST, AT>{x.data()}, Accessor<YST, AT>{y.data()});
    }
    
    // res = ||x||
    template <typename AT, typename XST>
    AT norm2(const std::vector<XST> &x) {
        return blas_norm2(x.size(), ConstAccessor<XST, AT>{x.data()});
    }
    
    // x = alpha * x
    template <typename AT, typename XST>
    void scal(std::vector<XST> &x, AT alpha) {
        blas_scal(x.size(), alpha, Accessor<XST, AT>{x.data()});
    }
    
    // y = x
    template <typename AT, typename XST, typename YST = XST>
    void copy(const std::vector<XST> &x, std::vector<YST> &y) {
        blas_copy(x.size(), ConstAccessor<XST, AT>{x.data()}, Accessor<YST, AT>{y.data()});
    }
}
