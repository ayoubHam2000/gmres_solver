#pragma once
#include <vector>

template <typename ST, typename IT>
struct CsrMatrix {
    std::size_t num_rows{};
    std::size_t num_cols{};
    std::vector<IT> row_ptrs;  // size num_rows + 1
    std::vector<IT> col_idxs;  // size nnz
    std::vector<ST> values;    // size nnz
};