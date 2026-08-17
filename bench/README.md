# bench

Sweeps the hand-written CUDA solver (`../Gpu`) and Ginkgo's CB-GMRES
(`../Ginkgo`) over problem size and Krylov-basis precision, and plots the two
against each other.

```sh
./collect.sh                 # build every variant, sweep, write results.csv
python3 plot.py              # read results.csv, write plots/
```

`collect.sh --help` lists the knobs (`--grids`, `--restart`, `--rel-tol`,
`--repeat`, `--no-build`, …). Both steps are re-runnable; `--no-build` reuses
whatever is already in `build/`.

## What gets compared

The Krylov basis is the O(n·m) array and the point of the exercise, so the sweep
varies its precision on both sides and pairs the two implementations where they
are actually comparable:

| variant | basis storage | bytes | counterpart |
|---|---|---|---|
| `GPU basis=f64` | `BasisST = double` | 8 | `Ginkgo keep` |
| `GPU basis=f32` | `BasisST = float` | 4 | `Ginkgo reduce1` |
| `GPU basis=f20` | `BasisST = f20` | 3 | *(no CB-GMRES equivalent)* |
| `GPU basis=f16` | `BasisST = f16` | 2 | `Ginkgo reduce2` |

`f20` and `f16` are the hand-written packed formats in `../Gpu/f20.hpp` and
`../Gpu/f16.hpp`. `f16` is IEEE binary16, so it lines up with CB-GMRES's
`reduce2` and is the pair to read against it. `f20` has no counterpart: it
spends 3 bytes to keep 7 exponent bits against `f16`'s 5, so it covers the whole
double range, at the cost of an unaligned access and a software decode. Read it
against `GPU basis=f16` — same idea, aligned 2-byte load, less range.

Everything else is pinned to double — vectors, arithmetic, and the right-hand
side — so every variant solves the identical problem and a difference in the
residual column is a property of the basis storage rather than of a
differently-rounded `b`. The GPU matrix stays `float`, because Ginkgo rounds its
own matrix values through float too (see the header comment in
`../Ginkgo/main.cpp` for why the memory traffic works out the same either way).

For a GPU-only sweep of the same four basis precisions — no Ginkgo, and a fixed
iteration budget so the residual isolates the basis rather than the stopping
rule — see [`../bench_gpu`](../bench_gpu).

The GPU variants are separate builds: `collect.sh` configures `../Gpu` once per
variant with `-DGMRES_BASIS_ST=…` into `build/gpu-<variant>/`. Those knobs are
declared in `../Gpu/CMakeLists.txt` and default to whatever `../Gpu/gmres.hpp`
already says, so nothing changes for an ordinary build.

## Timing, honestly

The GPU binary uploads `A`, `b` and `x` inside **every** timed call. Ginkgo does
that once during setup and times the `apply` alone. Comparing the two raw
numbers would flatter Ginkgo, so `collect.sh` records its setup separately in
`setup_s` and `plot.py` plots `best_s + setup_s`. `setup_s` is 0 on the GPU rows
because that cost is already inside `best_s`.

Iteration counts still differ a little between the two. Both now orthogonalize
by classical Gram-Schmidt with reorthogonalization — the hand-written solver
used modified Gram-Schmidt until its `j+1` synchronizing dot products per
Arnoldi step turned out to dominate the runtime below ~10⁵ unknowns — but they
differ in when they spend the second pass and in where they round. That is a
property of the two implementations, not a bug; `plots/time_per_iter.png`
divides it out.

## Output

`results.csv` — one row per (variant, problem size), including runs that failed
or timed out, which keep their `status` and carry empty metrics rather than
disappearing from the file.

`plots/`

| file | question |
|---|---|
| `time_vs_size.png` | how does wall-clock scale with the problem? |
| `time_per_iter.png` | …with the differing iteration counts divided out |
| `residual_vs_size.png` | does the cheaper basis cost any accuracy? |
| `iters_vs_size.png` | do the two orthogonalization schemes converge alike? |
| `accessor_comparison.png` | at the largest size, what does each basis policy buy? |

### How to read the figures

Seven series is more than any palette can separate by hue, so the two things
being compared get one channel each:

- **colour + marker** — the Krylov basis precision (`f64`, `f32`, `f20`, `f16`)
- **line style** — the implementation (GPU solid, Ginkgo dashed)

Which means each GPU/Ginkgo pair shares a colour, and the pairing this directory
exists to show is visible instead of something you reconstruct from the legend.
`accessor_comparison.png` has no line style to spend, so there the Ginkgo bars
are hatched instead.

`plot.py` also prints the same numbers as a table, which is the thing to read
when two lines sit on top of each other. They often do: dropping the basis from
`double` to `float` leaves the final residual identical to every digit printed,
so those series are drawn as a halo around one another rather than hidden — the
note on each figure says which ones coincided.

One caveat on `residual_vs_size.png`: every variant stops on the first restart
that dips under the tolerance, so what it shows is bounded by the stopping rule
as much as by the basis — which is why the GPU rows cluster near 9.5e-9 and the
Ginkgo rows near 7.5e-9, a difference between the two convergence checks rather
than between their bases. `../bench_gpu` runs a fixed iteration budget to
isolate the basis on its own; use that when the question is what the precision
costs, and this one when the question is how the two implementations compare.

## Requirements

CUDA, a Ginkgo install (the path is hard-coded in `../Ginkgo/CMakeLists.txt`),
and Python with `pandas` + `matplotlib`.
