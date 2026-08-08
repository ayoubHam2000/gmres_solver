#pragma once
#include <vector>

// Host-side CSR, identical to the CPU version: this is still how the caller
// (main.cpp) hands the matrix over. gmres_solver uploads it once per solve into
// the DeviceCsrMatrix declared in cuda_utils.cuh.
template <typename ST, typename IT>
struct CsrMatrix {
    std::size_t num_rows{};
    std::size_t num_cols{};
    std::vector<IT> row_ptrs;  // size num_rows + 1
    std::vector<IT> col_idxs;  // size nnz
    std::vector<ST> values;    // size nnz
};
