// Ginkgo CB-GMRES on the same problem the hand-written solvers in ../ and
// ../Gpu solve, so the three can be compared directly.
//
// The problem generator, the manufactured solution, the CLI and the CSV columns
// are all kept identical to ../Gpu/main.cpp. What differs is only the solver.
//
// ---------------------------------------------------------------------------
// What is and is not comparable
// ---------------------------------------------------------------------------
//
// Matrix values. The hand-written solver stores them as float (MST) and
// accumulates in double (AT). Ginkgo's CbGmres<ValueType> uses ValueType for
// both the arithmetic and the matrix, so the matrix here is double. To keep the
// numbers identical rather than merely similar, every value is still rounded
// through float exactly as ../Gpu/main.cpp does before being widened -- both
// solvers then see the same matrix entries and the same right-hand side.
//
// Memory traffic works out the same anyway, which is what matters for kernels
// this bandwidth-bound:
//
//     hand-written   float value (4) + size_t index (8) = 12 bytes/nnz
//     Ginkgo         double value (8) + int index (4)   = 12 bytes/nnz
//
// Krylov basis. This is the O(n*m) array and the real subject of the
// comparison. --storage selects Ginkgo's compression:
//
//     keep     basis in double  <->  BasisST = double
//     reduce1  basis in float   <->  BasisST = float
//     reduce2  basis in half        (no equivalent in the hand-written solver)
//     integer, ireduce1, ireduce2   fixed-point variants, likewise no equivalent
//
// Orthogonalization. CB-GMRES uses classical Gram-Schmidt with
// reorthogonalization; the hand-written solver uses modified Gram-Schmidt with
// none. Both are numerically sound, but they are not the same arithmetic, so
// the iteration counts will not match exactly. That is a property of the two
// algorithms, not a discrepancy to be explained away.
//
// Timing. `solve` is the apply alone, bracketed by executor synchronization.
// `setup` -- uploading the matrix and generating the solver -- is reported
// separately, because Ginkgo pays it once while ../Gpu/gmres.cu pays its
// equivalent inside every timed call. Add the two if you want the number that
// lines up with the Gpu build's report.

#include <ginkgo/ginkgo.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ValueType = double;
using IndexType = int;
using MatrixStorage = float;  // matches MST in ../Gpu/gmres.hpp

using mtx = gko::matrix::Csr<ValueType, IndexType>;
using vec = gko::matrix::Dense<ValueType>;
using real_vec = gko::matrix::Dense<gko::remove_complex<ValueType>>;
using cb_gmres = gko::solver::CbGmres<ValueType>;

using Vector = std::vector<ValueType>;

// Host-side CSR, in the shape Ginkgo wants to take ownership of.
struct HostCsr {
    std::size_t num_rows{};
    std::size_t num_cols{};
    std::vector<IndexType> row_ptrs;
    std::vector<IndexType> col_idxs;
    std::vector<ValueType> values;
};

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
    std::string storage = "keep";
    std::string executor = "cuda";
};

const std::map<std::string, gko::solver::cb_gmres::storage_precision> &
storage_map()
{
    using sp = gko::solver::cb_gmres::storage_precision;
    static const std::map<std::string, sp> m{
        {"keep", sp::keep},         {"reduce1", sp::reduce1},
        {"reduce2", sp::reduce2},   {"integer", sp::integer},
        {"ireduce1", sp::ireduce1}, {"ireduce2", sp::ireduce2},
    };
    return m;
}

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
//
// The values round-trip through MatrixStorage so that they match the
// hand-written solver's matrix exactly; only the container is wider.
// ---------------------------------------------------------------------------
HostCsr make_conv_diff(std::size_t g, double beta, double sigma)
{
    const std::size_t N = g * g;
    if (N > static_cast<std::size_t>(std::numeric_limits<IndexType>::max()))
        throw std::out_of_range("grid too large for the index type");

    HostCsr A;
    A.num_rows = N;
    A.num_cols = N;
    A.row_ptrs.reserve(N + 1);
    A.col_idxs.reserve(5 * N);
    A.values.reserve(5 * N);
    A.row_ptrs.push_back(0);

    const auto south = static_cast<MatrixStorage>(-1.0 - beta);
    const auto west = static_cast<MatrixStorage>(-1.0 - beta);
    const auto diag = static_cast<MatrixStorage>(4.0 + sigma);
    const auto east = static_cast<MatrixStorage>(-1.0 + beta);
    const auto north = static_cast<MatrixStorage>(-1.0 + beta);

    const auto push = [&A](std::size_t col, MatrixStorage val) {
        A.col_idxs.push_back(static_cast<IndexType>(col));
        A.values.push_back(static_cast<ValueType>(val));
    };

    for (std::size_t iy = 0; iy < g; ++iy) {
        for (std::size_t ix = 0; ix < g; ++ix) {
            const std::size_t row = iy * g + ix;
            if (iy > 0)     { push(row - g, south); }
            if (ix > 0)     { push(row - 1, west); }
            push(row, diag);
            if (ix + 1 < g) { push(row + 1, east); }
            if (iy + 1 < g) { push(row + g, north); }
            A.row_ptrs.push_back(static_cast<IndexType>(A.col_idxs.size()));
        }
    }
    return A;
}

// Reference SpMV, done entirely in double and independent of Ginkgo, so the
// verification below cannot be fooled by a bug in the solver or in the upload.
Vector ref_spmv(const HostCsr &A, const Vector &x)
{
    Vector y(A.num_rows, 0.0);
    for (std::size_t i = 0; i < A.num_rows; ++i) {
        double s = 0.0;
        for (IndexType k = A.row_ptrs[i]; k < A.row_ptrs[i + 1]; ++k)
            s += A.values[k] * x[A.col_idxs[k]];
        y[i] = s;
    }
    return y;
}

double ref_norm2(const Vector &v)
{
    double s = 0.0;
    for (double e : v) s += e * e;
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
      << "  -p, --storage S     Krylov basis storage: keep, reduce1, reduce2,\n"
      << "                      integer, ireduce1, ireduce2 (default " << d.storage
      << ")\n"
      << "                      keep == BasisST=double, reduce1 == BasisST=float\n"
      << "  -e, --exec E        cuda, omp or reference (default " << d.executor
      << ")\n"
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
        else if (a == "-p" || a == "--storage")    c.storage = value();
        else if (a == "-e" || a == "--exec")       c.executor = value();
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
    if (storage_map().find(c.storage) == storage_map().end()) {
        std::cerr << "error: unknown --storage '" << c.storage << "'\n";
        usage(argv[0], 2);
    }
    return c;
}

std::shared_ptr<gko::Executor> make_executor(const std::string &name)
{
    if (name == "cuda")
        return gko::CudaExecutor::create(0, gko::OmpExecutor::create());
    if (name == "omp") return gko::OmpExecutor::create();
    if (name == "reference") return gko::ReferenceExecutor::create();
    throw std::invalid_argument("unknown executor '" + name + "'");
}

const char *type_name(std::size_t sz)
{
    return sz == sizeof(float) ? "float" : sz == sizeof(double) ? "double" : "?";
}

// What --storage actually costs per basis entry, for the memory report.
double basis_bytes(const std::string &storage)
{
    if (storage == "keep") return sizeof(ValueType);
    if (storage == "reduce1" || storage == "integer") return sizeof(ValueType) / 2.0;
    return sizeof(ValueType) / 4.0;  // reduce2, ireduce1, ireduce2
}

// Pulls a 1x1 norm out of the convergence logger. Returns NaN when the solver
// never reported one, rather than inventing a number.
double scalar_from(const gko::LinOp *op)
{
    if (op == nullptr) return std::numeric_limits<double>::quiet_NaN();
    if (const auto *d = dynamic_cast<const real_vec *>(op)) {
        auto host = gko::clone(d->get_executor()->get_master(), d);
        return host->at(0, 0);
    }
    return std::numeric_limits<double>::quiet_NaN();
}

} // namespace

int main(int argc, char **argv)
{
    const Config cfg = parse_args(argc, argv);

    // Also creates the CUDA context, so its one-off cost lands here instead of
    // inside the first timed run.
    std::shared_ptr<gko::Executor> exec;
    try {
        exec = make_executor(cfg.executor);
        exec->synchronize();
    } catch (const std::exception &e) {
        std::cerr << "error: could not create the '" << cfg.executor
                  << "' executor: " << e.what() << "\n";
        return 2;
    }
    auto host_exec = exec->get_master();

    const HostCsr A = make_conv_diff(cfg.grid, cfg.conv, cfg.shift);
    const std::size_t N = A.num_rows;
    const std::size_t nnz = A.values.size();

    // Manufactured solution: pick x*, set b = A x*, so the error is knowable.
    Vector x_exact(N);
    for (std::size_t i = 0; i < N; ++i)
        x_exact[i] = 1.0 + 0.5 * std::sin(0.01 * static_cast<double>(i));
    const Vector b_host = ref_spmv(A, x_exact);
    const double b_norm = ref_norm2(b_host);

    // ---- setup: upload the matrix and generate the solver -------------------
    exec->synchronize();
    const auto setup_t0 = std::chrono::steady_clock::now();

    auto A_dev = gko::share(mtx::create(
        exec, gko::dim<2>{N, N},
        gko::array<ValueType>(exec, A.values.begin(), A.values.end()),
        gko::array<IndexType>(exec, A.col_idxs.begin(), A.col_idxs.end()),
        gko::array<IndexType>(exec, A.row_ptrs.begin(), A.row_ptrs.end())));

    // Ginkgo stops as soon as ANY criterion is met, the same OR semantics the
    // hand-written solver uses. A non-positive tolerance means "disabled"
    // there, so the criterion is left out entirely here rather than being given
    // a threshold that can never fire.
    std::vector<std::shared_ptr<const gko::stop::CriterionFactory>> criteria;
    criteria.push_back(gko::share(
        gko::stop::Iteration::build()
            .with_max_iters(static_cast<gko::size_type>(cfg.max_iters))
            .on(exec)));
    if (cfg.rel_tol > 0) {
        criteria.push_back(gko::share(gko::stop::ResidualNorm<ValueType>::build()
                                          .with_baseline(gko::stop::mode::rhs_norm)
                                          .with_reduction_factor(cfg.rel_tol)
                                          .on(exec)));
    }
    if (cfg.abs_tol > 0) {
        criteria.push_back(gko::share(gko::stop::ResidualNorm<ValueType>::build()
                                          .with_baseline(gko::stop::mode::absolute)
                                          .with_reduction_factor(cfg.abs_tol)
                                          .on(exec)));
    }

    auto solver = cb_gmres::build()
                      .with_criteria(criteria)
                      .with_krylov_dim(static_cast<gko::size_type>(cfg.restart))
                      .with_storage_precision(storage_map().at(cfg.storage))
                      .on(exec)
                      ->generate(A_dev);

    exec->synchronize();
    const auto setup_t1 = std::chrono::steady_clock::now();
    const double setup_s = std::chrono::duration<double>(setup_t1 - setup_t0).count();

    auto b_dev = vec::create(
        exec, gko::dim<2>{N, 1},
        gko::array<ValueType>(exec, b_host.begin(), b_host.end()), 1);

    if (!cfg.csv) {
        std::cout << "CB-GMRES(" << cfg.restart << ") benchmark  [Ginkgo, "
                  << cfg.executor << "]\n"
                  << "  problem     2-D convection-diffusion, " << cfg.grid << " x "
                  << cfg.grid << " grid (beta=" << cfg.conv << ", sigma=" << cfg.shift
                  << ")\n"
                  << "  unknowns    " << N << "\n"
                  << "  nonzeros    " << nnz << "  (" << std::fixed
                  << std::setprecision(2)
                  << static_cast<double>(nnz) / static_cast<double>(N)
                  << " per row)\n"
                  << "  matrix mem  " << std::setprecision(1)
                  << static_cast<double>(nnz * (sizeof(ValueType) + sizeof(IndexType))) / (1 << 20)
                  << " MiB\n"
                  << "  basis mem   "
                  << (static_cast<double>(cfg.restart) + 1) * static_cast<double>(N) * basis_bytes(cfg.storage) / (1 << 20)
                  << " MiB\n"
                  << "  storage     matrix=" << type_name(sizeof(ValueType))
                  << "  basis=" << cfg.storage
                  << "  vectors=" << type_name(sizeof(ValueType))
                  << "  arithmetic=" << type_name(sizeof(ValueType)) << "\n"
                  << "  max_iters   " << cfg.max_iters << "\n"
                  << "  rel_tol     " << std::scientific << std::setprecision(1)
                  << cfg.rel_tol << "\n"
                  << "  abs_tol     " << cfg.abs_tol << "\n\n"
                  << "  run     iters       residual        time (s)   ms/iter\n"
                  << "  ---------------------------------------------------------\n";
    }

    Vector x_host(N, 0.0);
    auto x_dev = vec::create(exec, gko::dim<2>{N, 1});
    int iterations = 0;
    bool converged = false;
    double solver_residual_rel = std::numeric_limits<double>::quiet_NaN();
    double best = std::numeric_limits<double>::infinity();
    double total = 0.0;

    for (int run = 0; run < cfg.repeat; ++run) {
        x_dev->fill(0.0);  // cold start every repetition

        // A fresh logger per run: the previous run's counts must not leak in.
        auto logger = gko::share(gko::log::Convergence<ValueType>::create());
        solver->add_logger(logger);

        exec->synchronize();
        const auto t0 = std::chrono::steady_clock::now();
        solver->apply(b_dev, x_dev);
        exec->synchronize();
        const auto t1 = std::chrono::steady_clock::now();

        solver->remove_logger(logger);

        const double secs = std::chrono::duration<double>(t1 - t0).count();
        best = std::min(best, secs);
        total += secs;

        iterations = static_cast<int>(logger->get_num_iterations());
        converged = logger->has_converged();
        solver_residual_rel = scalar_from(logger->get_residual_norm()) / b_norm;

        if (!cfg.csv) {
            std::cout << "  " << std::setw(3) << (run + 1) << std::setw(10)
                      << iterations << "    " << std::scientific
                      << std::setprecision(4) << std::setw(12) << solver_residual_rel
                      << std::fixed << std::setprecision(4) << std::setw(14) << secs
                      << std::setprecision(3) << std::setw(10)
                      << (iterations ? 1e3 * secs / iterations : 0.0) << "\n";
        }
    }

    // Independent check: recompute ||b - Ax|| in double, outside the solver.
    {
        auto x_result = gko::clone(host_exec, x_dev);
        for (std::size_t i = 0; i < N; ++i) x_host[i] = x_result->at(i, 0);
    }
    Vector resid = ref_spmv(A, x_host);
    double err = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        resid[i] = b_host[i] - resid[i];
        err = std::max(err, std::abs(x_host[i] - x_exact[i]));
    }
    const double true_abs = ref_norm2(resid);
    const double true_rel = true_abs / b_norm;
    const double mean = total / cfg.repeat;

    if (cfg.csv) {
        std::cout << "grid,unknowns,nnz,restart,iters,converged,residual_rel,"
                     "true_residual_rel,max_err,best_s,mean_s,storage,setup_s\n"
                  << cfg.grid << ',' << N << ',' << nnz << ',' << cfg.restart << ','
                  << iterations << ',' << (converged ? 1 : 0) << ','
                  << std::scientific << std::setprecision(6) << solver_residual_rel
                  << ',' << true_rel << ',' << err << ',' << best << ',' << mean
                  << ',' << cfg.storage << ',' << setup_s << '\n';
    } else {
        std::cout << "  ---------------------------------------------------------\n\n"
                  << "  converged   " << (converged ? "yes" : "NO (hit max_iters)")
                  << "\n"
                  << "  iterations  " << iterations << "\n"
                  << "  residual    " << std::scientific << std::setprecision(6)
                  << solver_residual_rel << "  relative, as reported by the solver\n"
                  << "              " << true_rel
                  << "  relative, recomputed independently\n"
                  << "              " << true_abs << "  absolute\n"
                  << "  max|x-x*|   " << err << "\n"
                  << "  time        best " << std::fixed << std::setprecision(4)
                  << best << " s,  mean " << mean << " s  over " << cfg.repeat
                  << " run(s)\n"
                  << "  setup       " << setup_s
                  << " s  (matrix upload + solver generation, paid once;\n"
                  << "               ../Gpu pays its equivalent inside every timed run)\n";
    }

    return converged ? 0 : 1;
}
