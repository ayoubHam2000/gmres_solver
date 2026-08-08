#pragma once
#include "Accessorf20.hpp"
#include "CsrMatrix.hpp"
#include <vector>
#include <cmath>
#include <cstddef>

namespace blas {

    template <typename ValAcc, typename XAcc, typename YAcc, typename IT>
    void blas_csr_spmv(std::size_t num_rows, const IT *row_ptrs, const IT *col_idxs,
                  const ValAcc &values, const XAcc &x, const YAcc &y) {
        using T = typename YAcc::arithmetic_type;
        static_assert(std::is_same_v<typename ValAcc::arithmetic_type, T>,
                      "matrix and output accessors must share an arithmetic type");
        static_assert(std::is_same_v<typename XAcc::arithmetic_type, T>,
                      "input and output accessors must share an arithmetic type");
     
        for (std::size_t row = 0; row < num_rows; ++row) {
            T sum{};
            const IT begin = row_ptrs[row];
            const IT end = row_ptrs[row + 1];
     
            for (IT k = begin; k < end; ++k) {
                sum += values.load(static_cast<std::size_t>(k)) *
                       x.load(static_cast<std::size_t>(col_idxs[k]));
            }
     
            y.store(row, sum);
        }
    }
    
    template <typename ValAcc, typename XAcc, typename YAcc, typename IT>
    void blas_csr_advanced_spmv(std::size_t num_rows, const IT *row_ptrs,
                           const IT *col_idxs,
                           typename YAcc::arithmetic_type alpha,
                           const ValAcc &values, const XAcc &x,
                           typename YAcc::arithmetic_type beta, const YAcc &y) {
        using T = typename YAcc::arithmetic_type;
        static_assert(std::is_same_v<typename ValAcc::arithmetic_type, T>,
                      "matrix and output accessors must share an arithmetic type");
        static_assert(std::is_same_v<typename XAcc::arithmetic_type, T>,
                      "input and output accessors must share an arithmetic type");
     
        // BLAS convention: beta == 0 means y is overwritten, not read. y is then
        // allowed to hold uninitialized garbage, and 0 * NaN would be NaN. The
        // test is loop-invariant, so it costs nothing after hoisting.
        const bool overwrite = (beta == T{});
     
        for (std::size_t row = 0; row < num_rows; ++row) {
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
    
    // ##########################################
    // ##########################################
    
    // y <- A * x
    template <typename AT, typename MST, typename VST, typename IT = std::size_t>
    void spmv(const CsrMatrix<MST, IT> &mat, const std::vector<VST> &x,
             std::vector<VST> &y) {
       blas_csr_spmv(mat.num_rows, mat.row_ptrs.data(), mat.col_idxs.data(),
                ConstAccessor<MST, AT>{mat.values.data()},
                ConstAccessor<VST, AT>{x.data()}, Accessor<VST, AT>{y.data()});
    }
    
     
    // y←αAx+βy
    template <typename AT, typename MST, typename VST, typename IT = std::size_t>
    void advanced_spmv(AT alpha, const CsrMatrix<MST, IT> &mat,
                       const std::vector<VST> &x, AT beta, std::vector<VST> &y) {
        blas_csr_advanced_spmv(mat.num_rows, mat.row_ptrs.data(), mat.col_idxs.data(),
                          alpha, ConstAccessor<MST, AT>{mat.values.data()},
                          ConstAccessor<VST, AT>{x.data()}, beta,
                          Accessor<VST, AT>{y.data()});
    }
}
