#!/usr/bin/env python3
"""Sweep the hand-written CUDA solver (../Gpu) against Ginkgo's CB-GMRES
(../Ginkgo) over problem size x Krylov-basis precision, on the same problem.

    python3 collect.py                        # build everything, full sweep
    python3 collect.py --grids 100 200 400    # a sweep of your own
    python3 collect.py --no-build             # reuse whatever is in build/
    python3 collect.py --resume               # keep rows already in results.csv

What is varied
--------------
Two things, and only two: the problem size and the storage precision of the
Krylov basis. The basis is the (restart+1) x N array -- the one allocation that
grows with both the problem and the subspace -- so it is the only storage worth
shrinking, and both solvers expose a knob for it. The knobs are paired up where
they mean the same thing:

    GPU BasisST=double  <->  Ginkgo --storage keep       8 bytes/element
    GPU BasisST=float   <->  Ginkgo --storage reduce1    4
    GPU BasisST=f20     <->  (no equivalent)             3
    GPU BasisST=f16     <->  Ginkgo --storage reduce2    2  (both half)

f20 is the 3-byte format in ../Gpu/f20.hpp -- 7 exponent bits against f16's 5,
so it keeps the whole double range at the cost of an unaligned access and a
software decode. CB-GMRES has nothing like it, so that row stands alone; read it
against GPU basis=f16, which is the same idea with an aligned 2-byte load.

What is held fixed
------------------
Everything else, at double, on both sides:

    matrix values     GMRES_MST=double   <->  Ginkgo ValueType=double
    vectors (b, x)    GMRES_VST=double   <->  Ginkgo ValueType=double
    arithmetic        GMRES_AT=double    <->  Ginkgo ValueType=double

That pinning is the point. If the matrix or the vectors moved as well, each
variant would be solving a differently-rounded problem and a difference in the
residual column would no longer be a property of the basis storage alone.

Timing, and why best_s alone is the wrong column
------------------------------------------------
The GPU binary uploads A, b and x inside every timed call, because that is what
gmres_solver() does and a caller cannot avoid paying it. Ginkgo does that once
during setup and times the apply alone. So the comparable number is

    total_s = best_s + setup_s

which this script writes out directly; setup_s is 0 on the GPU rows because that
cost is already inside best_s. Comparing best_s alone would flatter Ginkgo.

Known caveat: the matrix entries
--------------------------------
../Ginkgo/main.cpp still rounds its matrix values through `MatrixStorage = float`
before widening them to double. That was there to match ../Gpu when its MST was
float; with MST=double, as this sweep pins it, the two solvers see matrix entries
(and therefore right-hand sides) that differ in the 8th significant digit. At
--rel-tol 1e-13 that is well above the tolerance, so treat cross-implementation
iteration counts as "same problem to 7 digits", not "identical problem". Setting
`MatrixStorage = double` in ../Ginkgo/main.cpp removes the gap -- but it would
also break the pairing ../bench and ../Ginkgo/compare.sh document, so this script
does not touch it.

Output
------
results.csv, one row per (implementation, basis precision, grid), written
incrementally so a sweep that is interrupted still leaves usable rows. Runs that
crash, run out of memory or time out keep their row, carrying an empty metric
block plus a `status`, rather than silently vanishing from the file.
"""

import argparse
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# (name, GMRES_BASIS_ST for ../Gpu, --storage for ../Ginkgo, bytes/element).
# A None storage means CB-GMRES has no equivalent and only the GPU side runs.
# The order here is widest to narrowest, and is the order the sweep runs in.
PAIRS = [
    ("f64", "double", "keep", 8),
    ("f32", "float", "reduce1", 4),
    ("f20", "f20", None, 3),
    ("f16", "f16", "reduce2", 2),
]

# Everything that is not the basis, pinned to double for every variant on the
# GPU side. Ginkgo's CbGmres<ValueType> uses one type for the matrix, the
# vectors and the arithmetic alike, and ../Ginkgo/main.cpp fixes it at double,
# so there is no equivalent set of knobs to pass there.
FIXED_TYPES = {"GMRES_MST": "double", "GMRES_VST": "double", "GMRES_AT": "double"}

FIELDS = [
    "impl", "variant", "label", "basis_prec", "basis_bytes", "storage",
    "grid", "unknowns", "nnz", "restart", "conv", "shift",
    "rel_tol", "abs_tol", "max_iters", "repeat",
    "iters", "converged", "residual_rel", "true_residual_rel", "max_err",
    "best_s", "mean_s", "setup_s", "total_s", "status",
]

# The columns each binary's --csv mode prints, in order. They share a prefix by
# design; Ginkgo appends two of its own.
GPU_COLS = ["grid", "unknowns", "nnz", "restart", "iters", "converged",
            "residual_rel", "true_residual_rel", "max_err", "best_s", "mean_s"]
GKO_COLS = GPU_COLS + ["storage", "setup_s"]

# The metric columns copied straight from a binary's CSV line into the row.
METRIC_COLS = ["unknowns", "nnz", "iters", "converged", "residual_rel",
               "true_residual_rel", "max_err", "best_s", "mean_s"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grids", type=int, nargs="+", default=None,
                    help="explicit grid dimensions; N = grid^2 unknowns. "
                         "Overrides --grid-range")
    ap.add_argument("--grid-range", type=int, nargs=3,
                    metavar=("FIRST", "LAST", "STEP"), default=[100, 4000, 100],
                    help="grid sweep, inclusive of LAST (default 100 4000 100)")
    ap.add_argument("--restart", type=int, default=30,
                    help="Krylov subspace size before restart")
    ap.add_argument("--max-iters", type=int, default=4000,
                    help="cap on total Arnoldi steps")
    ap.add_argument("--rel-tol", type=float, default=1e-13,
                    help="relative residual tolerance")
    ap.add_argument("--abs-tol", type=float, default=1e-13,
                    help="absolute residual tolerance")
    ap.add_argument("--conv", type=float, default=0.15,
                    help="convection strength; 0 makes A symmetric")
    ap.add_argument("--shift", type=float, default=0.05,
                    help="added to the diagonal; larger converges faster")
    ap.add_argument("--repeat", type=int, default=3,
                    help="timed repetitions per run; the best is kept")
    ap.add_argument("--timeout", type=float, default=1800,
                    help="per-run wall-clock limit, seconds")
    ap.add_argument("--variants", nargs="+", default=[p[0] for p in PAIRS],
                    choices=[p[0] for p in PAIRS],
                    help="basis precisions to sweep")
    ap.add_argument("--impls", nargs="+", default=["gpu", "ginkgo"],
                    choices=["gpu", "ginkgo"],
                    help="which implementations to run")
    ap.add_argument("-j", "--jobs", type=int, default=0,
                    help="parallel compile jobs (default: all cores)")
    ap.add_argument("-o", "--out", type=Path, default=HERE / "results.csv")
    ap.add_argument("--build-dir", type=Path, default=HERE / "build")
    ap.add_argument("--no-build", action="store_true",
                    help="skip the build phase and reuse --build-dir")
    ap.add_argument("--resume", action="store_true",
                    help="append to an existing --out, skipping every "
                         "(impl, basis, grid) already in it. The sweep is long "
                         "enough at the default range that this matters")
    args = ap.parse_args(argv)
    if args.grids is None:
        first, last, step = args.grid_range
        if step <= 0:
            ap.error("--grid-range STEP must be positive")
        args.grids = list(range(first, last + 1, step))
    return args


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def build_gpu(pairs, build_dir, jobs):
    """One cmake tree per basis precision. The storage policy is a compile-time
    choice (see the aliases in ../Gpu/gmres.hpp), so the variants cannot share a
    binary -- BasisST is baked into every kernel."""
    for name, basis_type, _, _ in pairs:
        out = build_dir / f"gpu-{name}"
        print(f"==> building Gpu basis={name} (BasisST={basis_type})", flush=True)
        cfg = ["cmake", "-S", str(ROOT / "Gpu"), "-B", str(out),
               "-DCMAKE_BUILD_TYPE=Release",
               f"-DGMRES_BASIS_ST={basis_type}"]
        cfg += [f"-D{k}={v}" for k, v in FIXED_TYPES.items()]
        run_quiet(cfg, what=f"configure Gpu basis={name}")
        run_quiet(["cmake", "--build", str(out), "-j", str(jobs)],
                  what=f"build Gpu basis={name}")


def build_ginkgo(build_dir, jobs):
    """One binary for all storage precisions: CB-GMRES picks the basis format at
    runtime through --storage, so nothing has to be recompiled per variant."""
    out = build_dir / "ginkgo"
    print("==> building Ginkgo CB-GMRES", flush=True)
    run_quiet(["cmake", "-S", str(ROOT / "Ginkgo"), "-B", str(out),
               "-DCMAKE_BUILD_TYPE=Release"], what="configure Ginkgo")
    run_quiet(["cmake", "--build", str(out), "-j", str(jobs)],
              what="build Ginkgo")


def run_quiet(cmd, what):
    """Run a build step, and show its output only if it fails."""
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        sys.stderr.write(p.stdout + p.stderr)
        sys.exit(f"error: {what} failed (exit {p.returncode})")


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def solve(binary, grid, args, cols, extra=()):
    """One --csv run. Returns (metrics dict or None, status).

    Both binaries share the CLI, print a header line and then exactly one data
    row, and exit 0 on convergence / 1 on hitting max_iters. An out-of-memory
    abort or a bad kernel image produces no data row at all, which is the case
    the empty-metrics status exists for."""
    cmd = [str(binary),
           "-n", str(grid), "-m", str(args.restart), "-i", str(args.max_iters),
           "-r", repr(args.rel_tol), "-a", repr(args.abs_tol),
           "-c", repr(args.conv), "-s", repr(args.shift),
           "-k", str(args.repeat), "--csv", *extra]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=args.timeout)
    except subprocess.TimeoutExpired:
        return None, "timeout"

    status = {0: "converged", 1: "not_converged"}.get(p.returncode,
                                                      f"failed_rc{p.returncode}")
    data = [ln for ln in p.stdout.splitlines() if ln[:1].isdigit()]
    if not data:
        blob = (p.stderr + p.stdout).lower()
        if "out of memory" in blob or "alloc" in blob:
            return None, "oom"
        return None, status if status.startswith("failed") else "no_output"
    return dict(zip(cols, data[-1].split(","))), status


def make_row(impl, name, basis_bytes, storage, grid, args, metrics, status):
    row = {
        "impl": impl,
        "variant": f"{impl}-{name}",
        "label": f"{impl} basis={name}",
        "basis_prec": name,
        "basis_bytes": basis_bytes,
        "storage": storage or "",
        "grid": grid,
        "restart": args.restart,
        "conv": args.conv,
        "shift": args.shift,
        "rel_tol": args.rel_tol,
        "abs_tol": args.abs_tol,
        "max_iters": args.max_iters,
        "repeat": args.repeat,
        "setup_s": 0.0,     # the GPU binary has no separate setup phase
        "status": status,
    }
    if metrics:
        row.update({k: metrics[k] for k in METRIC_COLS})
        row["setup_s"] = float(metrics.get("setup_s", 0.0))
        # What a caller actually waits for: the GPU binary already has its
        # transfers inside best_s, Ginkgo pays them in setup.
        row["total_s"] = float(metrics["best_s"]) + row["setup_s"]
    return row


def already_done(out):
    """(impl, basis_prec, grid) keys present in an existing CSV, for --resume."""
    if not out.is_file():
        return set()
    with out.open(newline="") as fh:
        return {(r["impl"], r["basis_prec"], r["grid"])
                for r in csv.DictReader(fh) if r.get("impl")}


def report(name, metrics, status):
    if not metrics:
        return f"    {name:<8} !! no result ({status})"
    return (f"    {name:<8} {int(metrics['iters']):>5} it   "
            f"best {float(metrics['best_s']):8.4f}s   "
            f"setup {float(metrics.get('setup_s', 0.0)):7.4f}s   "
            f"resid {float(metrics['true_residual_rel']):.3e}   ({status})")


def main():
    args = parse_args()
    jobs = args.jobs or (os.cpu_count() or 4)
    pairs = [p for p in PAIRS if p[0] in args.variants]
    want_gpu = "gpu" in args.impls
    want_gko = "ginkgo" in args.impls

    if not args.no_build:
        if not shutil.which("cmake"):
            sys.exit("error: cmake not found")
        if want_gpu:
            build_gpu(pairs, args.build_dir, jobs)
        if want_gko:
            build_ginkgo(args.build_dir, jobs)

    gpu_bins = {}
    if want_gpu:
        for name, _, _, _ in pairs:
            b = args.build_dir / f"gpu-{name}" / "gmres_bench"
            if not b.is_file():
                sys.exit(f"error: {b} missing -- drop --no-build")
            gpu_bins[name] = b
    gko_bin = args.build_dir / "ginkgo" / "gmres_solver"
    if want_gko and not gko_bin.is_file():
        sys.exit(f"error: {gko_bin} missing -- drop --no-build")

    done = already_done(args.out) if args.resume else set()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if (args.resume and args.out.is_file()) else "w"

    with args.out.open(mode, newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if mode == "w":
            w.writeheader()

        for grid in args.grids:
            print(f"== grid {grid}  (N = {grid * grid} unknowns)", flush=True)
            for name, _, storage, nbytes in pairs:
                if want_gpu and ("gpu", name, str(grid)) not in done:
                    m, st = solve(gpu_bins[name], grid, args, GPU_COLS)
                    w.writerow(make_row("gpu", name, nbytes, None, grid,
                                        args, m, st))
                    fh.flush()  # an interrupted sweep still leaves usable rows
                    print(report(f"gpu/{name}", m, st), flush=True)

                if (want_gko and storage
                        and ("ginkgo", name, str(grid)) not in done):
                    m, st = solve(gko_bin, grid, args, GKO_COLS,
                                  extra=["-p", storage])
                    w.writerow(make_row("ginkgo", name, nbytes, storage, grid,
                                        args, m, st))
                    fh.flush()
                    print(report(f"gko/{storage}", m, st), flush=True)

    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
