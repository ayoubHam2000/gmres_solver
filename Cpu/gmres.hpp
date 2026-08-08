#pragma once
#include "CsrMatrix.hpp"
#include <cstddef>
#include <vector>
#include "f20.hpp"

// Mixed-precision storage policy. AT is the type every BLAS kernel accumulates
// in; the *ST types are what actually sits in memory. Change them here only --
// gmres.cpp and main.cpp both read these.
using AT = double;       // arithmetic type (all accumulation)
using MST = float;       // matrix value storage
using BasisST = f20;   // Krylov basis storage  (the O(n*m) array)
using VST = double;      // vector storage        (b, x, residual)

using Matrix = CsrMatrix<MST, std::size_t>;
using Vector = std::vector<VST>;

struct Result {
    bool converged = false;
    int iterations = 0;
    double residual = 0.0;       // final true relative residual ||b-Ax|| / ||b||
    double residual_abs = 0.0;   // final true absolute residual ||b-Ax||
};

struct Options {
    int restart = 30;        // Krylov subspace size before restart (GMRES(m))
    int max_iters = 1000;    // total iteration cap across restarts
    // Stopping criteria, checked every restart against the true residual
    // (like Ginkgo's ResidualNorm + AbsoluteResidualNorm): the solve stops
    // as soon as EITHER is satisfied. A tolerance of 0 disables that check;
    // at least one of the two must be positive.
    double rel_tol = 1e-8;   // relative residual: ||b - Ax|| / ||b|| <= rel_tol
    double abs_tol = 0.0;    // absolute residual: ||b - Ax||      <= abs_tol
};

// Solves A x = b in place, starting from the initial guess already in x.
Result gmres_solver(const Matrix &A, const Vector &b, Vector &x,
                    const Options &opts);