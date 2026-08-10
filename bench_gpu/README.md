# bench_gpu

GPU-only benchmark: sweeps the hand-written CUDA solver (`../Gpu`) over problem
size × **Krylov-basis precision** and produces the two graphs.

```sh
python3 collect.py           # build every variant, sweep, write results.csv
python3 plot.py              # read results.csv, write plots/ and results.md
```

`collect.py --help` lists the knobs (`--grids`, `--restart`, `--rel-tol`,
`--repeat`, `--variants`, `--no-build`, …). Both steps are re-runnable;
`--no-build` reuses whatever is already in `build/`.

This is deliberately separate from `../bench`, which exists to compare the CUDA
solver against Ginkgo's CB-GMRES. Nothing here touches the CPU tree or Ginkgo.

## What is varied

The Krylov basis is the `(restart+1) × N` array — the only allocation in the
solver that grows with both the problem and the subspace size — so it is the one
storage type worth shrinking, and the only one this sweep touches:

| variant | `BasisST` | bytes / element |
|---|---|---|
| `basis=f64` | `double` | 8 |
| `basis=f32` | `float` | 4 |
| `basis=f20` | `f20` | 3 |
| `basis=f16` | `f16` | 2 |

Everything else is pinned to `double` for every variant — the matrix values
(`MST`), the vectors (`VST`), and the arithmetic every kernel accumulates in
(`AT`). That pinning is what makes the residual graph mean something: if `MST`
or `VST` moved as well, each variant would be solving a differently-rounded
problem, and the accuracy difference would no longer be a property of the basis
storage alone.

The variants are separate builds — `collect.py` configures `../Gpu` once per
variant with `-DGMRES_BASIS_ST=…` into `build/basis-<prec>/`. The storage policy
is a compile-time choice (see the aliases in `../Gpu/gmres.hpp`), so they cannot
share a binary: `BasisST` is baked into every kernel.

`f20` is 3 bytes (1 sign / 7 exponent / 12 mantissa), so it is unaligned and
decodes in software, but its 7-bit exponent covers the whole double range.
`f16` is IEEE binary16 — a naturally aligned 2-byte load and a one-instruction
conversion, but only a 5-bit exponent. `../Gpu/f16.hpp` and `../Gpu/f20.hpp`
explain both sides of that trade; a 2-normalized Krylov basis sits comfortably
inside `f16`'s range, which is why it is usable here at all.

## Two runs per point

The two graphs ask different questions, and one run cannot answer both, so
`collect.py` does two per (variant, problem size):

- **`solve`** runs to `--rel-tol` (default `1e-8`). This is what the *time*
  graph plots: time to solution, the number a caller actually pays.
- **`budget`** runs a fixed `--budget` iterations (default 120) with the
  tolerance set out of reach. This is what the *residual* graph plots.

The second run is there because plotting the residual of the first would
measure the **stopping rule**, not the basis. Every variant halts on the first
restart that dips under the tolerance, so all four land in the same narrow band
just below it — at `1e-8` they come out between `7.3e-9` and `9.9e-9`, ordered
by nothing in particular. At a fixed iteration count the difference is visible
and monotone in the basis width, which is the thing the graph is supposed to
show. `--budget` must stay well short of convergence for that to hold; at the
default settings the solve takes ~200 iterations, so 120 leaves plenty of room.
`--budget 0` skips the second run, and the residual graph then falls back to the
residual at convergence and says so in its subtitle.

## Output

`results.csv` — one row per (variant, problem size), written incrementally so an
interrupted sweep still leaves usable rows. Runs that crash, run out of memory
or time out keep their row and carry an empty metric block plus a `status`,
rather than disappearing from the file.

`plots/`

| file | question |
|---|---|
| `time_vs_size.png` | problem size vs execution time, one line per basis precision |
| `residual_vs_size.png` | problem size vs residual at a fixed iteration budget, one line per basis precision |

[`results.md`](results.md) — the same numbers as markdown tables: the full sweep,
then one table per graph with problem size down and basis precision across.
`plot.py` regenerates it from the CSV on every run, so it cannot drift from what
the graphs were drawn from; do not edit it by hand.

### Reading them

**Time** is `best_s` — the fastest of `--repeat` timed runs. Every run is a cold
start and includes uploading `A`, `b` and `x` to the device and reading `x`
back, because that is what `gmres_solver` does and a caller cannot avoid paying
it. Iteration counts drift a little between variants (a coarser basis
orthogonalizes slightly less well), so the curves are not a pure per-iteration
cost comparison; the table `plot.py` prints carries `ms/iter` for that.

**Residual** is `‖b − Ax‖/‖b‖`, recomputed on the host in double after the run,
not the solver's own running estimate.

Curves that land within 0.2 % of one another everywhere are one line on screen.
When that happens `plot.py` draws the ones underneath as a halo — a visible ring
of each colour around the one on top — and names the coincident group in a note
above the axes, rather than hiding them. It also prints the whole sweep as a
table; read that when two lines are ambiguous, and because two of the four
series sit below 3:1 contrast against the chart surface.

### What the default sweep shows

On an RTX 4080 SUPER, grids 100–900 (10⁴–8.1×10⁵ unknowns), `--repeat 9`:

- **`f32` is free.** Its residual matches `f64` to every digit printed and its
  iteration count is identical at every size, for half the basis memory (96 MiB
  against 192 MiB at 8.1×10⁵ unknowns). The arithmetic is `double` throughout,
  so a `float` basis costs nothing measurable in accuracy.
- **`f16`'s accuracy penalty grows with the problem**, from +2.6 % residual at
  10⁴ unknowns to +28 % at 8.1×10⁵ — the basis is longer, so more of the
  orthogonalization runs through a 10-bit mantissa. It still reaches `1e-8`
  everywhere, costing 1–4 extra iterations, for a quarter of `f64`'s basis
  memory.
- **`f20` sits between the two on accuracy** (+0.1 % to +5.6 %) but is the
  slowest variant: 22–29 % above `f64` at every size from 1.6×10⁵ unknowns up,
  despite moving less memory than `f32`. Three bytes per element is not a power
  of two, so every access is unaligned and the decode is software integer work
  rather than one instruction. `../Gpu/f20.hpp` and `../Gpu/f16.hpp` describe
  both sides of that trade; this sweep is what it looks like in wall clock.
- **Below ~1.6×10⁵ unknowns all four tie** to within ~3 %. The solve is latency-
  and transfer-bound there, and basis traffic is not where the time is going.

One reproducible oddity: at 3.0×10⁵ unknowns `f64` is ~20 % *faster* than `f32`
and `f16` at identical iteration counts, which is backwards — it moves the most
memory. It survives re-running, raising `--repeat`, and reversing the order the
variants run in, so it is not warm-up or clock drift, but this benchmark does
not explain it. Every other size behaves as expected.

## Requirements

CUDA and an NVIDIA GPU, CMake ≥ 3.18, and Python with `pandas` + `matplotlib`.
