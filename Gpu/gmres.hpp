#pragma once
#include "CsrMatrix.hpp"
#include "f16.hpp"
#include "f20.hpp"
#include <cstddef>
#include <vector>

// Mixed-precision storage policy. AT is the type every BLAS kernel accumulates
// in; the *ST types are what actually sits in memory. Change them here only --
// gmres.cu and main.cpp both read these.
//
// Each one can also be overridden at configure time (-DGMRES_BASIS_ST=float and
// friends, see CMakeLists.txt) so that one source tree can be built as several
// accessor variants side by side; bench/collect.sh relies on that to sweep the
// storage policy without editing this file. Unset means "use the default here".
//
// f16 and f20 are valid choices for any of the three *ST types (that is what
// their headers are included for); AT must stay a native arithmetic type, and
// the accessors static_assert that it does.
#ifndef GMRES_AT
#define GMRES_AT double
#endif
#ifndef GMRES_MST
#define GMRES_MST double
#endif
#ifndef GMRES_BASIS_ST
#define GMRES_BASIS_ST double
#endif
#ifndef GMRES_VST
#define GMRES_VST double
#endif

using AT = GMRES_AT;            // arithmetic type (all accumulation)
using MST = GMRES_MST;          // matrix value storage
using BasisST = GMRES_BASIS_ST; // Krylov basis storage  (the O(n*m) array)
using VST = GMRES_VST;          // vector storage        (b, x, residual)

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
//
// A, b and x are ordinary host containers; the solver uploads them, runs every
// BLAS operation on the GPU, and copies the solution back before returning. The
// transfers are therefore part of what a caller times.
Result gmres_solver(const Matrix &A, const Vector &b, Vector &x,
                    const Options &opts);

// Name and compute capability of the device the solver will run on, for the
// benchmark banner. Never null; reports the failure if no device is usable.
const char *gmres_backend_info();
