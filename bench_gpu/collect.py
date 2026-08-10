#!/usr/bin/env python3
"""Sweep the CUDA solver (../Gpu) over problem size x Krylov-basis precision.

    python3 collect.py                      # build every variant, sweep -> results.csv
    python3 collect.py --grids 100 200 400  # a sweep of your own
    python3 collect.py --no-build           # reuse whatever is already in build/

What is varied, and what is deliberately held fixed
---------------------------------------------------
The Krylov basis is the O(n*m) array -- (restart+1) * N elements, the only
thing in the solver that grows with both the problem and the subspace size --
so it is the one storage type worth shrinking, and the only one this sweep
touches:

    BasisST in {double, float, f20, f16}      8, 4, 3 and 2 bytes per element

Everything else is pinned to double: the matrix values (MST), the vectors
(VST), and the arithmetic every kernel accumulates in (AT). That matters for
the residual graph. If MST or VST moved too, a variant would be solving a
differently-rounded problem and the accuracy difference would no longer be a
property of the basis storage alone.

Two runs per point, because the two graphs ask different questions
------------------------------------------------------------------
`solve`  runs to --rel-tol and is what the *time* graph plots: time to solution,
         which is the number a caller actually pays.

`budget` runs a fixed --budget iterations with the tolerance set out of reach,
         and is what the *residual* graph plots. Plotting the residual of the
         solve run instead would measure the stopping rule, not the basis: every
         variant halts on the first restart that dips under the tolerance, so
         all four land in the same narrow band just below it whatever their
         basis costs them. At a fixed iteration count the difference is visible
         and monotone in the basis width.

Output
------
results.csv, one row per (variant, grid), written incrementally so a sweep that
is interrupted still leaves usable rows. Runs that crash, run out of memory or
time out keep their row and carry an empty metric block plus a `status`, rather
than silently vanishing from the file.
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

# name -> the GMRES_BASIS_ST value handed to cmake. The order here is the order
# the plots draw the series in, so it goes widest to narrowest.
VARIANTS = [
    ("f64", "double"),
    ("f32", "float"),
    ("f20", "f20"),
    ("f16", "f16"),
]

# Everything that is not the basis, held at double for every variant.
FIXED_TYPES = {"GMRES_MST": "double", "GMRES_VST": "double", "GMRES_AT": "double"}

BASIS_BYTES = {"f64": 8, "f32": 4, "f20": 3, "f16": 2}

FIELDS = [
    "variant", "label", "basis_prec", "basis_bytes",
    "grid", "unknowns", "nnz", "restart", "conv", "shift",
    "rel_tol", "abs_tol", "max_iters", "repeat",
    "iters", "converged", "residual_rel", "true_residual_rel", "max_err",
    "best_s", "mean_s", "status",
    # The fixed-budget run; empty when --budget 0.
    "budget", "budget_iters", "budget_residual_rel", "budget_status",
]

# A tolerance the budget run cannot reach, so it always spends its full budget
# instead of stopping early and turning back into a solve run. The binary
# rejects two non-positive tolerances, so this cannot simply be 0.
UNREACHABLE_TOL = 1e-16

# The columns gmres_bench --csv prints, in order.
BENCH_COLS = ["grid", "unknowns", "nnz", "restart", "iters", "converged",
              "residual_rel", "true_residual_rel", "max_err", "best_s", "mean_s"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grids", type=int, nargs="+",
                    default=[100, 150, 200, 300, 400, 550, 700, 900],
                    help="grid dimensions to sweep; N = grid^2 unknowns")
    ap.add_argument("--restart", type=int, default=30,
                    help="Krylov subspace size before restart")
    ap.add_argument("--max-iters", type=int, default=1000,
                    help="cap on total Arnoldi steps")
    ap.add_argument("--rel-tol", type=float, default=1e-8,
                    help="relative residual tolerance")
    ap.add_argument("--abs-tol", type=float, default=0.0,
                    help="absolute residual tolerance")
    ap.add_argument("--conv", type=float, default=0.15,
                    help="convection strength; 0 makes A symmetric")
    ap.add_argument("--shift", type=float, default=0.05,
                    help="added to the diagonal; larger converges faster")
    ap.add_argument("--repeat", type=int, default=3,
                    help="timed repetitions per run; the best is kept")
    ap.add_argument("--budget", type=int, default=120,
                    help="iteration budget for the fixed-budget accuracy run "
                         "that the residual graph plots; must be well short of "
                         "convergence for the comparison to say anything. "
                         "0 skips it, and the residual graph then falls back to "
                         "the residual at convergence")
    ap.add_argument("--timeout", type=float, default=600,
                    help="per-run wall-clock limit, seconds")
    ap.add_argument("--variants", nargs="+", default=[v for v, _ in VARIANTS],
                    choices=[v for v, _ in VARIANTS],
                    help="basis precisions to sweep")
    ap.add_argument("-j", "--jobs", type=int, default=0,
                    help="parallel compile jobs (default: all cores)")
    ap.add_argument("-o", "--out", type=Path, default=HERE / "results.csv")
    ap.add_argument("--build-dir", type=Path, default=HERE / "build")
    ap.add_argument("--no-build", action="store_true",
                    help="skip the build phase and reuse --build-dir")
    return ap.parse_args(argv)


def build(variants, build_dir, jobs):
    """One cmake build tree per variant. The storage policy is a compile-time
    choice (see the aliases in ../Gpu/gmres.hpp), so the variants cannot share
    a binary -- BasisST is baked into every kernel."""
    if not shutil.which("cmake"):
        sys.exit("error: cmake not found")
    for name, basis_type in variants:
        out = build_dir / f"basis-{name}"
        print(f"==> building basis={name} (BasisST={basis_type})", flush=True)
        cfg = ["cmake", "-S", str(ROOT / "Gpu"), "-B", str(out),
               "-DCMAKE_BUILD_TYPE=Release",
               f"-DGMRES_BASIS_ST={basis_type}"]
        cfg += [f"-D{k}={v}" for k, v in FIXED_TYPES.items()]
        run_quiet(cfg, what=f"configure basis={name}")
        run_quiet(["cmake", "--build", str(out), "-j", str(jobs)],
                  what=f"build basis={name}")


def run_quiet(cmd, what):
    """Run a build step, and show its output only if it fails."""
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        sys.stderr.write(p.stdout + p.stderr)
        sys.exit(f"error: {what} failed (exit {p.returncode})")


def solve(binary, grid, args, max_iters=None, rel_tol=None, abs_tol=None,
          repeat=None):
    """One --csv run. Returns (metrics or None, status)."""
    cmd = [str(binary),
           "-n", str(grid), "-m", str(args.restart),
           "-i", str(args.max_iters if max_iters is None else max_iters),
           "-r", repr(args.rel_tol if rel_tol is None else rel_tol),
           "-a", repr(args.abs_tol if abs_tol is None else abs_tol),
           "-c", repr(args.conv), "-s", repr(args.shift),
           "-k", str(args.repeat if repeat is None else repeat), "--csv"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=args.timeout)
    except subprocess.TimeoutExpired:
        return None, "timeout"

    status = {0: "converged", 1: "not_converged"}.get(p.returncode,
                                                      f"failed_rc{p.returncode}")
    # gmres_bench prints a header line and then one data row. An out-of-memory
    # abort or a bad kernel image produces neither, which is why the row is
    # still emitted below with an empty metric block.
    data = [ln for ln in p.stdout.splitlines() if ln[:1].isdigit()]
    if not data:
        return None, status if status.startswith("failed") else "no_output"
    return dict(zip(BENCH_COLS, data[-1].split(","))), status


def main():
    args = parse_args()
    jobs = args.jobs or (os.cpu_count() or 4)
    selected = [(n, t) for n, t in VARIANTS if n in args.variants]

    if not args.no_build:
        build(selected, args.build_dir, jobs)

    bins = {}
    for name, _ in selected:
        b = args.build_dir / f"basis-{name}" / "gmres_bench"
        if not b.is_file():
            sys.exit(f"error: {b} missing -- drop --no-build")
        bins[name] = b

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()

        for grid in args.grids:
            print(f"== grid {grid}  (N = {grid * grid} unknowns)", flush=True)
            for name, _ in selected:
                print(f"  -> basis={name}", end=" ", flush=True)
                metrics, status = solve(bins[name], grid, args)

                # Accuracy at a fixed iteration count. Timed once -- this run
                # exists for its residual, not its wall clock -- and expected to
                # end in "not_converged", which is the whole point of it.
                budget_metrics, budget_status = (None, "")
                if args.budget:
                    budget_metrics, budget_status = solve(
                        bins[name], grid, args, max_iters=args.budget,
                        rel_tol=UNREACHABLE_TOL, abs_tol=0.0, repeat=1)

                row = {
                    "variant": f"basis-{name}",
                    "label": f"basis={name}",
                    "basis_prec": name,
                    "basis_bytes": BASIS_BYTES[name],
                    "grid": grid,
                    "restart": args.restart,
                    "conv": args.conv,
                    "shift": args.shift,
                    "rel_tol": args.rel_tol,
                    "abs_tol": args.abs_tol,
                    "max_iters": args.max_iters,
                    "repeat": args.repeat,
                    "status": status,
                    "budget": args.budget or "",
                    "budget_status": budget_status,
                }
                row.update({k: v for k, v in (metrics or {}).items()
                            if k != "grid"})
                if budget_metrics:
                    row["budget_iters"] = budget_metrics["iters"]
                    row["budget_residual_rel"] = budget_metrics["true_residual_rel"]
                w.writerow(row)
                fh.flush()  # a sweep killed halfway still leaves usable rows

                if metrics:
                    line = (f"{int(metrics['iters']):>5} iters  "
                            f"best {float(metrics['best_s']):.4f}s  ({status})")
                    if budget_metrics:
                        line += (f"   |  resid @{args.budget} it "
                                 f"{float(budget_metrics['true_residual_rel']):.3e}")
                    print(line, flush=True)
                else:
                    print(f"!! no result ({status})", flush=True)

    print(f"\nwrote {args.out}")
    print(f"now: python3 {HERE / 'plot.py'} --csv {args.out}")


if __name__ == "__main__":
    main()
