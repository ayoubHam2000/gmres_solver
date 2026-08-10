#include "gmres.hpp"
#include "blas_level1.hpp"
#include "blas_level2.hpp"
#include <vector>
#include <iostream>
#include <stdexcept>
#include <limits>

Result gmres_solver(const Matrix &A, const Vector &b, Vector &x, const Options &opts) {
    Result res;
    const std::size_t n = A.num_rows;

    // Checks
    if (A.num_rows != A.num_cols)
        throw std::invalid_argument("gmres::solve: matrix must be square");
    if (b.size() != n || x.size() != n)
        throw std::invalid_argument("gmres::solve: vector size mismatch");
    if (opts.restart < 1 || opts.max_iters < 1 ||
        (opts.rel_tol <= 0 && opts.abs_tol <= 0))
        throw std::invalid_argument("gmres::solve: bad options");
    
    //
    const int m = opts.restart;
    const double rel_tol = opts.rel_tol;
    const double abs_tol = opts.abs_tol;

    // Happy-breakdown threshold. In exact arithmetic ||w|| drops to exactly 0
    // once the Krylov space stops growing, but the basis is only stored to
    // BasisST precision, so orthogonalizing against it leaves a residue of
    // order eps(BasisST) * ||w||. Testing against an absolute constant is
    // scale-dependent and testing against 0 never fires, so compare the
    // orthogonalized ||w|| to the ||w|| we started the step with.
    constexpr double breakdown_rel = storage_eps_v<BasisST>;

    auto converged = [&](double residual_abs, double residual_rel) {
        // residual at iteration k
        return residual_abs <= abs_tol || residual_rel <= rel_tol;
    };

    double b_norm = blas::norm2<AT, VST>(b);
    if (b_norm == 0) {
        // b = 0 -> x = 0
        res.converged = true;
        blas::scal<AT, VST>(x, 0); // x = 0
        return res;
    }

    Vector &x_sol = x;
    int iterations = 0;
    double residual_abs = 0;
    double residual_rel = 0;
    auto basis = std::vector<std::vector<BasisST> >(m + 1, std::vector<BasisST>(n)); //  basis(n, m + 1) transpose;
    auto h = std::vector<std::vector<double> >(m + 1, std::vector<double>(m)); //  Hessenberg(m + 1, m);
    std::vector<double> g(m + 1);
    std::vector<double> y(m);
    std::vector<double> cs(m);
    std::vector<double> sn(m);

    //buffer
    // Value-initialized rather than filled with 0: the all-zero-bytes value is
    // +0.0 for a native VST and for a packed one alike, and `0` would not
    // convert to a packed format at all.
    Vector r(b.size());
    std::vector<BasisST> w(b.size());

    while (true)
    {
        // r = b - A * x_sol;
        blas::copy<AT, VST>(b, r);
        blas::advanced_spmv<AT, MST, VST>(-1, A, x_sol, 1, r);

        residual_abs = blas::norm2<AT, VST>(r);
        residual_rel = residual_abs / b_norm;

        if (converged(residual_abs, residual_rel)) {
            res.converged = true;
            break;
        }

        if (iterations == opts.max_iters) {
            res.converged = false;
            break;
        }

        // basis[0] = r / residual_abs
        blas::scal<AT, VST>(r, 1.0 / residual_abs);
        blas::copy<AT, VST, BasisST>(r, basis[0]);

        g[0] = residual_abs;
        int k = 0;
        for (int j = 0; j < m; j++) {
            if (iterations == opts.max_iters)
                break ;
            iterations++;
            
            // w = A * basis[j]
            blas::spmv<AT, MST, BasisST>(A, basis[j], w);
            const double w_norm = blas::norm2<AT, BasisST>(w); // before orthogonalization

            for (int i = 0; i <= j; i++) {
                h[i][j] = blas::dot<AT, BasisST>(basis[i], w);
                blas::axpy<AT, BasisST>(basis[i], w, -h[i][j]); // w = w - h(i, j) * basis[i]
            }
            h[j + 1][j] = blas::norm2<AT, BasisST>(w);

            // Happy breakdown: w lies in the span of the existing basis, i.e.
            // what is left is indistinguishable from rounding noise. Also
            // covers A * basis[j] == 0 exactly (w_norm == 0).
            bool breakdown = (h[j + 1][j] <= breakdown_rel * w_norm);
            if (!breakdown) {
                // basis[j + 1] = w / h(j + 1, j)
                blas::copy<AT, BasisST>(w, basis[j + 1]);
                blas::scal<AT, BasisST>(basis[j + 1], 1.0 / h[j + 1][j]);
            }

            // Apply the previous Givens rotations to the new column ...
            for (int i = 0; i < j; ++i) {
                const double t = cs[i] * h[i][j] + sn[i] * h[i + 1][j];
                h[i + 1][j] = -sn[i] * h[i][j] + cs[i] * h[i + 1][j];
                h[i][j] = t;
            }
            // ... generate the one zeroing h(j+1, j), and update g.
            const double a = h[j][j], bb = h[j + 1][j];
            const double q = std::hypot(a, bb);
            if (q == 0) {
                cs[j] = 1;
                sn[j] = 0;
            } else {
                cs[j] = a / q;
                sn[j] = bb / q;
            }
            h[j][j] = q;
            h[j + 1][j] = 0;
            g[j + 1] = -sn[j] * g[j];
            g[j] = cs[j] * g[j];
            k = j + 1;

            // Givens residual estimate (|g[j+1]| approximates ||b - Ax||);
            // the outer loop verifies it against the true residual before
            // declaring convergence. Break early on either stopping
            // criterion so the true-residual check runs at the restart.
            const double est_abs = std::abs(g[j + 1]);
            if (converged(est_abs, est_abs / b_norm) || breakdown) break;

        }

        // Back-substitute the (k x k) triangular system H y = g.
        for (int i = k - 1; i >= 0; --i) {
            double s = g[i];
            for (int j = i + 1; j < k; ++j)
                s -= h[i][j] * y[j];
            y[i] = h[i][i] != 0 ? s / h[i][i] : 0;
        }
        // x += V(:, 0:k) y
        for (int j = 0; j < k; ++j) {
            blas::axpy<AT, BasisST, VST>(basis[j], x_sol, y[j]); // x_sol = x_sol + y[j] * basis[j]
        }
    }

    res.residual = residual_rel;
    res.residual_abs = residual_abs;
    res.iterations = iterations;
    return res;
}
