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

| variant | basis storage | counterpart |
|---|---|---|
| `GPU basis=f64` | `BasisST = double` | `Ginkgo keep` |
| `GPU basis=f32` | `BasisST = float` | `Ginkgo reduce1` |
| `Ginkgo reduce2` | half | *(no hand-written equivalent)* |

Everything else is pinned to double — vectors, arithmetic, and the right-hand
side — so every variant solves the identical problem and a difference in the
residual column is a property of the basis storage rather than of a
differently-rounded `b`. The GPU matrix stays `float`, because Ginkgo rounds its
own matrix values through float too (see the header comment in
`../Ginkgo/main.cpp` for why the memory traffic works out the same either way).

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

Iteration counts differ a little between the two regardless: the hand-written
solver uses modified Gram-Schmidt, CB-GMRES uses classical Gram-Schmidt with
reorthogonalization. That is a property of the two algorithms, not a bug —
`plots/time_per_iter.png` divides it out.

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

`plot.py` also prints the same numbers as a table, which is the thing to read
when two lines sit on top of each other. They often do: dropping the basis to
`float` changes the final residual by about one part in a million, so those
series are drawn as a halo around one another rather than hidden — the legend
note on each figure says which ones coincided.

## Requirements

CUDA, a Ginkgo install (the path is hard-coded in `../Ginkgo/CMakeLists.txt`),
and Python with `pandas` + `matplotlib`.
