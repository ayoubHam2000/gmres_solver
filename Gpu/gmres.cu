#include "gmres.hpp"
#include "blas_level1.cuh"
#include "blas_level2.cuh"
#include "cuda_utils.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// GPU port of the restarted GMRES(m) solver. The algorithm is unchanged from
// the CPU version; what moves is where the vectors live.
//
//   device   everything O(n): the matrix, b, x, the residual r, the Krylov
//            basis, the work vector w. No host copy of any of them exists
//            between the upload and the final read-back.
//   host     everything O(m) or O(m^2): the Hessenberg matrix, the Givens
//            rotations, g and y. Rotating a 30-column Hessenberg matrix is a
//            few hundred flops -- a kernel launch costs more than the work, and
//            the loop is inherently sequential in j.
//
// Some reductions have to cross back to the host, because the algorithm
// branches on them -- and a device-to-host copy is a synchronization, so each
// one stalls the pipeline for the round trip whether or not there was any work
// to overlap. How many there are per Arnoldi step is therefore a design
// decision, not a fixed cost: orthogonalizing by modified Gram-Schmidt needs
// one per basis vector (j+1 of them, each waiting on a dot that at small n is
// far shorter than the wait), while the classical variant used below measures
// every coefficient against the same w and brings all j+1 back in a single
// copy. See the comment on the orthogonalization loop for why that is safe.

namespace {

// One contiguous (m+1) x n allocation instead of m+1 separate ones: the basis
// is the O(n*m) array, and a single cudaMalloc keeps the rows adjacent.
struct DeviceBasis {
    cuda::DeviceArray<BasisST> storage;
    std::size_t n = 0;

    DeviceBasis(std::size_t vectors, std::size_t length)
        : storage(vectors * length), n(length) {}

    BasisST *operator[](std::size_t j) noexcept { return storage.data() + j * n; }
};

} // namespace

const char *gmres_backend_info()
{
    static std::string info = [] {
        int device = 0;
        cudaError_t err = cudaGetDevice(&device);
        if (err != cudaSuccess)
            return std::string("no CUDA device (") + cudaGetErrorString(err) + ')';

        cudaDeviceProp prop{};
        err = cudaGetDeviceProperties(&prop, device);
        if (err != cudaSuccess)
            return std::string("CUDA device ") + std::to_string(device) +
                   " (properties unavailable: " + cudaGetErrorString(err) + ')';

        std::ostringstream os;
        os << prop.name << "  (sm_" << prop.major << prop.minor << ", "
           << prop.multiProcessorCount << " SMs, " << std::fixed
           << std::setprecision(1)
           << static_cast<double>(prop.totalGlobalMem) / (1u << 30) << " GiB)";
        return os.str();
    }();
    return info.c_str();
}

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

    // Reorthogonalization threshold: a Gram-Schmidt pass that leaves w longer
    // than this fraction of what it started at did not cancel enough to have
    // lost orthogonality, so the second pass is skipped. 1/sqrt(2) is the
    // classical choice -- it fires when the projection removed more than half
    // of ||w||^2.
    constexpr double reorth_eta = 0.70710678118654752;

    auto converged = [&](double residual_abs, double residual_rel) {
        // residual at iteration k
        return residual_abs <= abs_tol || residual_rel <= rel_tol;
    };

    // Upload: the matrix, the right-hand side, and the initial guess. From here
    // to the read-back at the bottom nothing but scalars crosses the bus.
    cuda::DeviceCsrMatrix<MST, std::size_t> d_A(A);
    cuda::DeviceArray<VST> d_b(n);
    cuda::DeviceArray<VST> d_x(n);
    d_b.from_host(b.data(), n);
    d_x.from_host(x.data(), n);

    double b_norm = blas::norm2<AT, VST>(n, d_b.data());
    if (b_norm == 0) {
        // b = 0 -> x = 0
        res.converged = true;
        blas::scal<AT, VST>(n, d_x.data(), 0); // x = 0
        d_x.to_host(x.data(), n);
        return res;
    }

    cuda::DeviceArray<VST> &d_x_sol = d_x;
    int iterations = 0;
    double residual_abs = 0;
    double residual_rel = 0;
    DeviceBasis basis(static_cast<std::size_t>(m) + 1, n); //  basis(n, m + 1) transpose;
    auto h = std::vector<std::vector<double> >(m + 1, std::vector<double>(m)); //  Hessenberg(m + 1, m);
    std::vector<double> g(m + 1);
    std::vector<double> y(m);
    std::vector<double> cs(m);
    std::vector<double> sn(m);

    //buffer
    cuda::DeviceArray<VST> d_r(n);
    cuda::DeviceArray<BasisST> d_w(n);
    d_r.zero();
    d_w.zero();

    // The projection coefficients of one Gram-Schmidt pass. They are produced
    // on the device and consumed there by the matching batched axpy, so the
    // only reason they come back at all is the Hessenberg matrix -- which is
    // what makes it a single k-element copy per pass instead of one per vector.
    cuda::DeviceArray<AT> d_coef(static_cast<std::size_t>(m) + 1);
    cuda::PinnedArray<AT> h_coef(static_cast<std::size_t>(m) + 1);

    while (true)
    {
        // r = b - A * x_sol;
        blas::copy<AT, VST>(n, d_b.data(), d_r.data());
        blas::advanced_spmv<AT, MST, VST>(-1, d_A, d_x_sol.data(), 1, d_r.data());

        residual_abs = blas::norm2<AT, VST>(n, d_r.data());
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
        blas::scal<AT, VST>(n, d_r.data(), 1.0 / residual_abs);
        blas::copy<AT, VST, BasisST>(n, d_r.data(), basis[0]);

        g[0] = residual_abs;
        int k = 0;
        for (int j = 0; j < m; j++) {
            if (iterations == opts.max_iters)
                break ;
            iterations++;

            // w = A * basis[j]
            blas::spmv<AT, MST, BasisST>(d_A, basis[j], d_w.data());
            const double w_norm = blas::norm2<AT, BasisST>(n, d_w.data()); // before orthogonalization

            // Orthogonalize w against basis[0..j] by classical Gram-Schmidt,
            // with a second pass only where one is actually needed.
            //
            // Modified Gram-Schmidt is the stabler scheme per pass, but its
            // dots are inherently sequential -- dot i+1 reads the w that axpy i
            // just wrote -- so each is a separate kernel whose scalar the host
            // must wait for. That is j+1 device synchronizations per Arnoldi
            // step, and at sizes where a dot is ~5 us of work behind ~15 us of
            // round trip, the waiting is most of the step.
            //
            // Classical Gram-Schmidt measures every coefficient against the
            // same w, so all j+1 dots collapse into one kernel and one
            // k-scalar copy -- 2 synchronizations per step instead of j+1.
            //
            // What CGS gives up is orthogonality, and only when the projection
            // cancels most of w: if ||w|| barely drops, the coefficients were
            // computed against something close enough to the final w that the
            // pass was as good as MGS's. So test the drop and pay for a second
            // pass only when it is steep (Daniel/Gragg/Kaufman/Stewart). Doing
            // it unconditionally is correct too, but it doubles the fp64 work
            // in the inner loop, which on a consumer GeForce -- fp64 at 1/64
            // rate -- costs more at large n than the synchronizations it saves.
            //
            // Coefficients of the two passes add: w1 = w - V*h1 and
            // w2 = w1 - V*c give w2 = w - V*(h1 + c), so h = h1 + c is the
            // Arnoldi column, exactly what MGS would have produced.
            const int nv = j + 1;
            double w_orth = 0;
            for (int pass = 0; pass < 2; ++pass) {
                blas::dot_batch<AT, BasisST>(n, nv, basis[0], n, d_w.data(),
                                             d_coef.data());
                // The synchronization: k scalars in one copy. The axpy below
                // reads them straight off the device instead of going back.
                d_coef.to_host(h_coef.data(), nv);
                blas::axpy_batch<AT, BasisST>(n, nv, basis[0], n, d_w.data(),
                                              d_coef.data(), AT(-1));
                for (int i = 0; i < nv; ++i)
                    h[i][j] = (pass == 0 ? h_coef[i] : h[i][j] + h_coef[i]);

                const double prev = (pass == 0 ? w_norm : w_orth);
                w_orth = blas::norm2<AT, BasisST>(n, d_w.data());
                if (w_orth > reorth_eta * prev) break;  // pass 1 was enough
            }
            h[j + 1][j] = w_orth;

            // Happy breakdown: w lies in the span of the existing basis, i.e.
            // what is left is indistinguishable from rounding noise. Also
            // covers A * basis[j] == 0 exactly (w_norm == 0).
            bool breakdown = (h[j + 1][j] <= breakdown_rel * w_norm);
            if (!breakdown) {
                // basis[j + 1] = w / h(j + 1, j)
                blas::copy<AT, BasisST>(n, d_w.data(), basis[j + 1]);
                blas::scal<AT, BasisST>(n, basis[j + 1], 1.0 / h[j + 1][j]);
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
        // x += V(:, 0:k) y -- one pass over x for the whole restart, rather
        // than k passes that each re-read and rewrite it.
        if (k > 0) {
            d_coef.from_host(y.data(), static_cast<std::size_t>(k));
            blas::axpy_batch<AT, BasisST, VST>(n, k, basis[0], n, d_x_sol.data(),
                                               d_coef.data(), AT(1));
        }
    }

    // The solve is over; bring x back. cudaMemcpy on the default stream also
    // orders after every kernel launched above, so nothing is still in flight.
    d_x_sol.to_host(x.data(), n);

    res.residual = residual_rel;
    res.residual_abs = residual_abs;
    res.iterations = iterations;
    return res;
}
