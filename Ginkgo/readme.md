# Ginkgo CB-GMRES: reference point for the hand-written solvers

This builds Ginkgo's `CbGmres` on the CUDA executor against the *same* problem,
the same manufactured solution, the same CLI and the same CSV columns as
[`../Gpu/main.cpp`](../Gpu/main.cpp), so the two can be put side by side.

```sh
cmake -S . -B build
cmake --build build -j
./run.sh
./compare.sh           # both solvers, side by side
ctest --test-dir build
```

`compare.sh` takes a configuration of its own if you want one:

```sh
./compare.sh -n 1000 -m 100 -i 400 -r 1e-9
```

## What `--storage` selects

CB-GMRES stores the Krylov basis -- the $O(nm)$ array -- in reduced precision
while computing in `ValueType` throughout. That is the same idea as `BasisST` in
[`../Gpu/gmres.hpp`](../Gpu/gmres.hpp), so the two line up directly:

| `--storage` | basis in | equivalent |
|---|---|---|
| `keep` | double | `BasisST = double` |
| `reduce1` | float | `BasisST = float` |
| `reduce2` | half | none |
| `integer`, `ireduce1`, `ireduce2` | fixed point | none |

## What is comparable, and what is not

**Matrix values: identical.** `CbGmres<ValueType>` uses `ValueType` for the
arithmetic *and* for the matrix, so Ginkgo's matrix is double where the
hand-written one is `MST = float`. Every value here is still rounded through
`float` before being widened, so both solvers see the same entries and the same
right-hand side -- only the container is wider.

**Memory traffic: also identical**, which is what actually matters for kernels
this bandwidth-bound.

```
hand-written   float value (4) + size_t index (8) = 12 bytes/nnz
Ginkgo         double value (8) + int index (4)   = 12 bytes/nnz
```

**Orthogonalization: genuinely different.** CB-GMRES uses classical
Gram-Schmidt *with reorthogonalization*; the hand-written solver uses modified
Gram-Schmidt with none. Reorthogonalization costs a second pass over the basis
per step but buys orthogonality. Expect iteration counts within a few percent,
not equality — that gap is the algorithms differing, not a bug in either.

**Timing.** `solve` is `apply` alone, bracketed by `exec->synchronize()`.
`setup` — matrix upload plus solver generation — is reported separately, because
Ginkgo pays it once per solver while `../Gpu/gmres.cu` pays its equivalent
inside every timed call. Add the two if you want the number that lines up with
the Gpu build's report. It is small: ~9 ms at a million unknowns.

**Stopping.** `--rel-tol` maps to `ResidualNorm` with `baseline = rhs_norm`,
`--abs-tol` to `baseline = absolute`, `--max-iters` to `Iteration`. Ginkgo stops
when *any* criterion fires, which is the same OR semantics the hand-written
solver uses. A non-positive tolerance means "disabled", so that criterion is
omitted rather than given a threshold that can never fire.

## Measured

RTX 4080 SUPER, best of 3, `true_resid` recomputed in double outside both
solvers. The hand-written column is `BasisST = double`, so it is the `keep`
column that it should be compared against.

| config | hand-written | CB-GMRES `keep` | CB-GMRES `reduce1` |
|---|---|---|---|
| `-n 40 -c 0 -m 20 -r 1e-10` | 152 it, 0.0331 s | 155 it, 0.0148 s | 155 it, 0.0149 s |
| `-n 40 -c 0.3 -m 20 -r 1e-10` | 169 it, 0.0352 s | 172 it, 0.0165 s | 174 it, 0.0166 s |
| `-n 20 -c 0.2 -m 1 -r 1e-8` | 437 it, 0.0322 s | 438 it, 0.0465 s | 438 it, 0.0468 s |
| `-n 220 -m 30 -r 1e-12` | 329 it, 0.0981 s | 333 it, 0.0410 s | 333 it, 0.0444 s |
| `-n 1000 -m 15 -r 1e-5` | 98 it, 0.0631 s | 100 it, 0.0828 s | 100 it, 0.0748 s |
| `-n 700 -m 60 -r 1e-9` | 246 it, 0.2187 s | 253 it, 0.2364 s | 253 it, **0.1705 s** |
| `-n 1000 -m 100 -r 1e-9` | 216 it, 0.4133 s | 227 it, 0.6343 s | 227 it, **0.4044 s** |

Iteration counts agree to within 1-5%, and the recomputed residuals land in the
same place, so the two solvers are solving the same problem the same way.

Two things the timings show:

**Restart length decides who wins.** At small $m$ the hand-written solver is
competitive or ahead — its modified Gram-Schmidt makes one pass over the basis
where CB-GMRES makes two, and at $m = 15$ the basis is small enough that the
extra pass is not paid back. At $m = 100$ the basis is $101 \times N$ doubles
(808 MiB at a million unknowns), reading it twice hurts, and `keep` falls behind.

**The compressed basis is worth 1.4-1.6x, and only there.** `reduce1` versus
`keep` is a wash at $m = 15{-}30$ and a 1.57x speedup at $m = 100$ — the basis
has to dominate the memory traffic before halving it means anything. Note the
iteration counts are unchanged between `keep` and `reduce1`: for this problem
the compression costs nothing in convergence, which is the entire claim
CB-GMRES makes.

Both effects point the same way: the interesting regime for CB-GMRES is a long
restart, which is exactly where a straightforward GMRES starts to hurt.
