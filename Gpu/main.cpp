#include "gmres.hpp"
#include "Accessor.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Config {
    std::size_t grid = 220;      // N = grid * grid unknowns
    double conv = 0.15;          // convection strength (0 => symmetric)
    double shift = 0.05;         // added to the diagonal; larger => easier
    int restart = 30;
    int max_iters = 4000;
    double rel_tol = 1e-15;
    double abs_tol = 0.0;
    int repeat = 3;
    bool csv = false;
};

// ---------------------------------------------------------------------------
// Problem: 2-D convection-diffusion on a grid x grid mesh, 5-point stencil.
//
//   diffusion   -u_xx - u_yy        ->  diagonal 4, each neighbour -1
//   convection  beta * (u_x + u_y)  ->  biases the E/N couplings against the
//                                       W/S ones, so A is NONSYMMETRIC, which
//                                       is the regime GMRES actually exists
//                                       for (CG would not apply here)
//   shift       sigma * I           ->  knob on the conditioning
//
// Column indices are emitted in ascending order within each row.
// ---------------------------------------------------------------------------

// MST and VST are *storage* types: when either is f20 it has no arithmetic
// operators and does not convert to double, exactly so that nothing outside
// the accessor layer can accidentally compute in it. The benchmark's own
// arithmetic is always double, so it goes through the four helpers below --
// the host-side equivalents of a kernel's load/store. For a native storage
// type they compile down to the cast or subscript they replace.

// A single storage-typed value, in and out.
template <typename ST>
ST storage_from(double val)
{
    ST s{};
    Accessor<ST, double>{&s}.store(0, val);
    return s;
}

template <typename ST>
double storage_to(const ST &s)
{
    return ConstAccessor<ST, double>{&s}.load(0);
}

// An element of a Vector, by index.
double vec_get(const Vector &v, std::size_t i)
{
    return ConstAccessor<VST, double>{v.data()}.load(i);
}

void vec_set(Vector &v, std::size_t i, double val)
{
    Accessor<VST, double>{v.data()}.store(i, val);
}

Matrix make_conv_diff(std::size_t g, double beta, double sigma)
{
    const std::size_t N = g * g;
    Matrix A;
    A.num_rows = N;
    A.num_cols = N;
    A.row_ptrs.reserve(N + 1);
    A.col_idxs.reserve(5 * N);
    A.values.reserve(5 * N);
    A.row_ptrs.push_back(0);

    const auto south = storage_from<MST>(-1.0 - beta);
    const auto west = storage_from<MST>(-1.0 - beta);
    const auto diag = storage_from<MST>(4.0 + sigma);
    const auto east = storage_from<MST>(-1.0 + beta);
    const auto north = storage_from<MST>(-1.0 + beta);

    for (std::size_t iy = 0; iy < g; ++iy) {
        for (std::size_t ix = 0; ix < g; ++ix) {
            const std::size_t row = iy * g + ix;
            if (iy > 0)     { A.col_idxs.push_back(row - g); A.values.push_back(south); }
            if (ix > 0)     { A.col_idxs.push_back(row - 1); A.values.push_back(west); }
            A.col_idxs.push_back(row); A.values.push_back(diag);
            if (ix + 1 < g) { A.col_idxs.push_back(row + 1); A.values.push_back(east); }
            if (iy + 1 < g) { A.col_idxs.push_back(row + g); A.values.push_back(north); }
            A.row_ptrs.push_back(A.col_idxs.size());
        }
    }
    return A;
}

// Reference SpMV, done entirely in double and independent of the accessor
// layer, so the verification below cannot be fooled by a bug in blas_level2.
// The result still lands in a Vector, so it carries VST's rounding -- that is
// deliberate: it is the same storage the solver was handed.
Vector ref_spmv(const Matrix &A, const Vector &x)
{
    Vector y(A.num_rows);
    for (std::size_t i = 0; i < A.num_rows; ++i) {
        double s = 0.0;
        for (std::size_t k = A.row_ptrs[i]; k < A.row_ptrs[i + 1]; ++k)
            s += storage_to(A.values[k]) * vec_get(x, A.col_idxs[k]);
        vec_set(y, i, s);
    }
    return y;
}

double ref_norm2(const Vector &v)
{
    double s = 0.0;
    for (std::size_t i = 0; i < v.size(); ++i) {
        const double e = vec_get(v, i);
        s += e * e;
    }
    return std::sqrt(s);
}

// ---------------------------------------------------------------------------
// Argument handling
// ---------------------------------------------------------------------------
[[noreturn]] void usage(const char *argv0, int code)
{
    std::ostream &o = code ? std::cerr : std::cout;
    const Config d;
    o << "usage: " << argv0 << " [options]\n\n"
      << "  -n, --grid N        grid dimension; the system has N*N unknowns (default "
      << d.grid << ")\n"
      << "  -m, --restart M     Krylov subspace size before restart (default "
      << d.restart << ")\n"
      << "  -i, --max-iters K   cap on total Arnoldi steps (default "
      << d.max_iters << ")\n"
      << "  -r, --rel-tol T     relative residual tolerance (default "
      << d.rel_tol << ")\n"
      << "  -a, --abs-tol T     absolute residual tolerance (default "
      << d.abs_tol << ")\n"
      << "  -c, --conv BETA     convection strength; 0 makes A symmetric (default "
      << d.conv << ")\n"
      << "  -s, --shift SIGMA   added to the diagonal; larger converges faster (default "
      << d.shift << ")\n"
      << "  -k, --repeat R      timed repetitions (default " << d.repeat << ")\n"
      << "      --csv           emit one CSV line instead of the report\n"
      << "  -h, --help          this message\n\n"
      << "At least one of --rel-tol / --abs-tol must be positive.\n";
    std::exit(code);
}

// Accepts both "--key value" and "--key=value".
Config parse_args(int argc, char **argv)
{
    Config c;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        std::string inl;
        if (const auto eq = a.find('='); eq != std::string::npos) {
            inl = a.substr(eq + 1);
            a = a.substr(0, eq);
        }

        auto value = [&]() -> std::string {
            if (!inl.empty()) return inl;
            if (i + 1 >= argc) {
                std::cerr << "error: " << a << " requires a value\n";
                usage(argv[0], 2);
            }
            return argv[++i];
        };
        auto as_ull = [&](const std::string &s, const char *what) {
            try {
                const long long v = std::stoll(s);
                if (v <= 0) throw std::out_of_range(what);
                return static_cast<std::size_t>(v);
            } catch (const std::exception &) {
                std::cerr << "error: " << what << " must be a positive integer, got '"
                          << s << "'\n";
                usage(argv[0], 2);
            }
        };
        auto as_double = [&](const std::string &s, const char *what) {
            try {
                return std::stod(s);
            } catch (const std::exception &) {
                std::cerr << "error: " << what << " must be a number, got '" << s
                          << "'\n";
                usage(argv[0], 2);
            }
        };

        if (a == "-n" || a == "--grid")            c.grid = as_ull(value(), "--grid");
        else if (a == "-m" || a == "--restart")    c.restart = static_cast<int>(as_ull(value(), "--restart"));
        else if (a == "-i" || a == "--max-iters")  c.max_iters = static_cast<int>(as_ull(value(), "--max-iters"));
        else if (a == "-r" || a == "--rel-tol")    c.rel_tol = as_double(value(), "--rel-tol");
        else if (a == "-a" || a == "--abs-tol")    c.abs_tol = as_double(value(), "--abs-tol");
        else if (a == "-c" || a == "--conv")       c.conv = as_double(value(), "--conv");
        else if (a == "-s" || a == "--shift")      c.shift = as_double(value(), "--shift");
        else if (a == "-k" || a == "--repeat")     c.repeat = static_cast<int>(as_ull(value(), "--repeat"));
        else if (a == "--csv")                     c.csv = true;
        else if (a == "-h" || a == "--help")       usage(argv[0], 0);
        else {
            std::cerr << "error: unknown option '" << a << "'\n";
            usage(argv[0], 2);
        }
    }
    if (c.rel_tol <= 0 && c.abs_tol <= 0) {
        std::cerr << "error: at least one of --rel-tol / --abs-tol must be positive\n";
        usage(argv[0], 2);
    }
    return c;
}

const char *type_name(std::size_t sz)
{
    return sz == F16_SIZE ? "f16"
         : sz == F20_SIZE ? "f20"
         : sz == sizeof(float) ? "float"
         : sz == sizeof(double) ? "double"
         : "?";
}

} // namespace

int main(int argc, char **argv)
{
    const Config cfg = parse_args(argc, argv);

    // Also creates the CUDA context, so its one-off cost (a few hundred ms)
    // lands here instead of inside the first timed run.
    const char *const backend = gmres_backend_info();

    const Matrix A = make_conv_diff(cfg.grid, cfg.conv, cfg.shift);
    const std::size_t N = A.num_rows;
    const std::size_t nnz = A.values.size();

    // Manufactured solution: pick x*, set b = A x*, so the error is knowable.
    Vector x_exact(N);
    for (std::size_t i = 0; i < N; ++i)
        vec_set(x_exact, i, 1.0 + 0.5 * std::sin(0.01 * static_cast<double>(i)));
    const Vector b = ref_spmv(A, x_exact);
    const double b_norm = ref_norm2(b);

    Options opts;
    opts.restart = cfg.restart;
    opts.max_iters = cfg.max_iters;
    opts.rel_tol = cfg.rel_tol;
    opts.abs_tol = cfg.abs_tol;

    if (!cfg.csv) {
        std::cout << "GMRES(" << cfg.restart << ") benchmark  [CUDA]\n"
                  << "  device      " << backend << "\n"
                  << "  problem     2-D convection-diffusion, " << cfg.grid << " x "
                  << cfg.grid << " grid (beta=" << cfg.conv << ", sigma=" << cfg.shift
                  << ")\n"
                  << "  unknowns    " << N << "\n"
                  << "  nonzeros    " << nnz << "  (" << std::fixed
                  << std::setprecision(2)
                  << static_cast<double>(nnz) / static_cast<double>(N)
                  << " per row)\n"
                  << "  matrix mem  " << std::setprecision(1)
                  << static_cast<double>(nnz * (sizeof(MST) + sizeof(std::size_t))) / (1 << 20)
                  << " MiB\n"
                  << "  basis mem   "
                  << static_cast<double>((static_cast<std::size_t>(cfg.restart) + 1) * N * sizeof(BasisST)) / (1 << 20)
                  << " MiB\n"
                  << "  storage     matrix=" << type_name(sizeof(MST))
                  << "  basis=" << type_name(sizeof(BasisST))
                  << "  vectors=" << type_name(sizeof(VST))
                  << "  arithmetic=" << type_name(sizeof(AT)) << "\n"
                  << "  max_iters   " << cfg.max_iters << "\n"
                  << "  rel_tol     " << std::scientific << std::setprecision(1)
                  << cfg.rel_tol << "\n"
                  << "  abs_tol     " << cfg.abs_tol << "\n\n"
                  << "  run     iters       residual        time (s)   ms/iter\n"
                  << "  ---------------------------------------------------------\n";
    }

    Result res{};
    Vector x;
    double best = std::numeric_limits<double>::infinity();
    double total = 0.0;

    for (int run = 0; run < cfg.repeat; ++run) {
        // Cold start every repetition. VST{} is the all-zero-bytes value for
        // both a native type and f20, so this needs no per-type spelling.
        x.assign(N, VST{});

        const auto t0 = std::chrono::steady_clock::now();
        res = gmres_solver(A, b, x, opts);
        const auto t1 = std::chrono::steady_clock::now();

        const double secs = std::chrono::duration<double>(t1 - t0).count();
        best = std::min(best, secs);
        total += secs;

        if (!cfg.csv) {
            std::cout << "  " << std::setw(3) << (run + 1) << std::setw(10)
                      << res.iterations << "    " << std::scientific
                      << std::setprecision(4) << std::setw(12) << res.residual
                      << std::fixed << std::setprecision(4) << std::setw(14) << secs
                      << std::setprecision(3) << std::setw(10)
                      << (res.iterations ? 1e3 * secs / res.iterations : 0.0) << "\n";
        }
    }

    // Independent check: recompute ||b - Ax|| in double, outside the solver.
    Vector resid = ref_spmv(A, x);
    double err = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        vec_set(resid, i, vec_get(b, i) - vec_get(resid, i));
        err = std::max(err, std::abs(vec_get(x, i) - vec_get(x_exact, i)));
    }
    const double true_abs = ref_norm2(resid);
    const double true_rel = true_abs / b_norm;
    const double mean = total / cfg.repeat;

    if (cfg.csv) {
        std::cout << "grid,unknowns,nnz,restart,iters,converged,residual_rel,"
                     "true_residual_rel,max_err,best_s,mean_s\n"
                  << cfg.grid << ',' << N << ',' << nnz << ',' << cfg.restart << ','
                  << res.iterations << ',' << (res.converged ? 1 : 0) << ','
                  << std::scientific << std::setprecision(6) << res.residual << ','
                  << true_rel << ',' << err << ',' << best << ',' << mean << '\n';
    } else {
        std::cout << "  ---------------------------------------------------------\n\n"
                  << "  converged   " << (res.converged ? "yes" : "NO (hit max_iters)")
                  << "\n"
                  << "  iterations  " << res.iterations << "\n"
                  << "  residual    " << std::scientific << std::setprecision(6)
                  << res.residual << "  relative, as reported by the solver\n"
                  << "              " << true_rel
                  << "  relative, recomputed independently\n"
                  << "              " << true_abs << "  absolute\n"
                  << "  max|x-x*|   " << err << "\n"
                  << "  time        best " << std::fixed << std::setprecision(4)
                  << best << " s,  mean " << mean << " s  over " << cfg.repeat
                  << " run(s)\n"
                  << "              (each run includes uploading A, b and x to "
                     "the device and reading x back)\n";
    }

    return res.converged ? 0 : 1;
}
