# Restarted GMRES on the GPU: Algorithmic Description

This is the CUDA version of the solver. The algorithm below is unchanged from
the CPU implementation one directory up -- same restarts, same Givens
rotations, same stopping rules. Two things differ: every $O(n)$ operation runs
in a CUDA kernel, and the orthogonalization is classical Gram-Schmidt with
conditional reorthogonalization rather than the CPU version's modified
Gram-Schmidt -- a change forced by the cost of a device-to-host scalar. See
[GPU implementation](#gpu-implementation) at the end for that mapping.

## Purpose

Given a square linear system

$$
Ax=b,
$$

an initial approximation $x$, a restart length $m$, a maximum iteration
count $N_{\max}$, and absolute and relative tolerances, compute an
approximation to the solution.

The method is restarted GMRES$(m)$. Within every restart cycle, it:

1. builds a Krylov basis with the Arnoldi process,
2. orthogonalizes using classical Gram–Schmidt, reorthogonalizing when a pass
   cancels too much of the vector,
3. updates a small least-squares problem using Givens rotations,
4. corrects the approximate solution, and
5. recomputes the true residual before deciding that it has converged.

## Mathematical operations

For vectors $u,v\in\mathbb{R}^n$ and scalar $\alpha$:

$$
\operatorname{dot}(u,v)=\sum_{i=1}^{n}u_i v_i,
$$

$$
\|u\|_2=\sqrt{\operatorname{dot}(u,u)},
$$

$$
v\leftarrow v+\alpha u,
$$

$$
v\leftarrow \alpha v.
$$

These operations, together with the matrix-vector product $v\mapsto Av$,
are all that the main algorithm requires.

## Inputs and outputs

### Inputs

- $A\in\mathbb{R}^{n\times n}$: a square matrix or linear operator
- $b\in\mathbb{R}^n$: right-hand side
- $x\in\mathbb{R}^n$: initial approximation
- $m\geq 1$: number of inner iterations before a restart
- $N_{\max}\geq 1$: maximum total number of inner iterations
- $\tau_{\mathrm{rel}}\geq 0$: relative residual tolerance
- $\tau_{\mathrm{abs}}\geq 0$: absolute residual tolerance

At least one tolerance must be positive.

### Outputs

- $x$: final approximation
- $k$: total number of inner iterations performed
- $\rho_{\mathrm{abs}}=\|b-Ax\|_2$: final absolute residual
- $\rho_{\mathrm{rel}}=\|b-Ax\|_2/\|b\|_2$: final relative residual
- a flag indicating whether either tolerance was reached

The convergence test is

$$
\rho_{\mathrm{rel}}\leq\tau_{\mathrm{rel}}
\quad\text{or}\quad
\rho_{\mathrm{abs}}\leq\tau_{\mathrm{abs}}.
$$

A zero tolerance disables its corresponding test, except when the residual
is exactly zero.

## Algorithm

### Initialization

1. Verify that $A$ is square and that $A$, $b$, and $x$ have compatible
   dimensions.
2. Set the total iteration count to $k=0$.
3. Compute

   $$
   \beta_b=\|b\|_2.
   $$

4. If $\beta_b=0$, set $x=0$ and return a converged result.

### Restart cycle

Repeat the following steps.

#### 1. Compute the true residual

Compute

$$
r=b-Ax,
\qquad
\beta=\|r\|_2,
\qquad
\rho_{\mathrm{abs}}=\beta,
\qquad
\rho_{\mathrm{rel}}=\frac{\beta}{\beta_b}.
$$

If either convergence criterion is satisfied, return a converged result.

If $k=N_{\max}$, return a non-converged result.

#### 2. Initialize the Krylov basis and least-squares right-hand side

Set

$$
v_1=\frac{r}{\beta}.
$$

Initialize

$$
g=\beta e_1
=
\begin{bmatrix}
\beta & 0 & \cdots & 0
\end{bmatrix}^{T}
\in\mathbb{R}^{m+1}.
$$

Initialize the upper-Hessenberg matrix

$$
\bar H\in\mathbb{R}^{(m+1)\times m}
$$

and the Givens-rotation coefficients.

#### 3. Perform up to $m$ Arnoldi iterations

For $j=1,2,\ldots,m$, while $k<N_{\max}$:

1. Increment the total iteration count:

   $$
   k\leftarrow k+1.
   $$

2. Apply the matrix:

   $$
   w=Av_j.
   $$

3. Orthogonalize $w$ against the existing basis using classical
   Gram–Schmidt, taking all $j$ coefficients against the same $w$:

   $$
   h_{i,j}=v_i^T w \quad (i=1,\ldots,j),
   \qquad
   w\leftarrow w-\sum_{i=1}^{j} h_{i,j} v_i .
   $$

   If that pass shortened $w$ by more than a factor $\eta=1/\sqrt2$, it
   cancelled enough of $w$ that the coefficients are no longer trustworthy, so
   repeat it once on the result and add the two sets of coefficients:

   $$
   c_i=v_i^T w,\qquad w\leftarrow w-\sum_{i=1}^{j} c_i v_i,\qquad
   h_{i,j}\leftarrow h_{i,j}+c_i .
   $$

   The sum is exact in the sense that matters: $w-\sum h_i v_i-\sum c_i v_i
   = w-\sum (h_i+c_i) v_i$, so $h_{\cdot,j}$ is the same Arnoldi column
   modified Gram–Schmidt would have produced.

   *Why not modified Gram–Schmidt?* It is stabler per pass, but it updates $w$
   between coefficients, so coefficient $i+1$ cannot be computed until $i$ has
   been applied. On the GPU each coefficient is a reduction whose scalar the
   host must wait for, making $j$ separate round trips per Arnoldi step; the
   classical form needs one. See
   [scalars that must come back](#scalars-that-must-come-back).

4. Compute the norm of the remaining component:

   $$
   h_{j+1,j}=\|w\|_2.
   $$

5. If $h_{j+1,j}>0$, define the next basis vector:

   $$
   v_{j+1}=\frac{w}{h_{j+1,j}}.
   $$

   Otherwise, declare a **happy breakdown**: the current Krylov subspace
   cannot be expanded and already contains the exact solution in exact
   arithmetic.

6. Apply every earlier Givens rotation to the new column of $\bar H$. For
   $i=1,2,\ldots,j-1$:

   $$
   \begin{bmatrix}
   h_{i,j}\\
   h_{i+1,j}
   \end{bmatrix}
   \leftarrow
   \begin{bmatrix}
   c_i & s_i\\
   -s_i & c_i
   \end{bmatrix}
   \begin{bmatrix}
   h_{i,j}\\
   h_{i+1,j}
   \end{bmatrix}.
   $$

7. Construct a new Givens rotation that eliminates $h_{j+1,j}$. Let

   $$
   q=\sqrt{h_{j,j}^2+h_{j+1,j}^2}.
   $$

   If $q=0$, choose

   $$
   c_j=1,\qquad s_j=0.
   $$

   Otherwise, choose

   $$
   c_j=\frac{h_{j,j}}{q},
   \qquad
   s_j=\frac{h_{j+1,j}}{q}.
   $$

   Then set

   $$
   h_{j,j}=q,
   \qquad
   h_{j+1,j}=0.
   $$

8. Apply the same rotation to $g$:

   $$
   \begin{bmatrix}
   g_j\\
   g_{j+1}
   \end{bmatrix}
   \leftarrow
   \begin{bmatrix}
   c_j & s_j\\
   -s_j & c_j
   \end{bmatrix}
   \begin{bmatrix}
   g_j\\
   0
   \end{bmatrix}.
   $$

9. The current estimated absolute residual is

   $$
   \widehat\rho_{\mathrm{abs}}=|g_{j+1}|,
   $$

   and its relative form is

   $$
   \widehat\rho_{\mathrm{rel}}
   =\frac{|g_{j+1}|}{\beta_b}.
   $$

10. End the Arnoldi loop if the estimate satisfies either tolerance or if a
    happy breakdown occurred. Otherwise, continue until $j=m$.

Let $\ell$ be the number of Arnoldi iterations completed in this restart
cycle.

#### 4. Solve the reduced triangular system

The rotations have transformed the leading $\ell\times\ell$ part of
$\bar H$ into an upper-triangular matrix $R_\ell$. Solve

$$
R_\ell y=g_{1:\ell}
$$

by backward substitution:

$$
y_i=
\frac{
g_i-\displaystyle\sum_{j=i+1}^{\ell}h_{i,j}y_j
}{
h_{i,i}
},
\qquad i=\ell,\ell-1,\ldots,1.
$$

If a diagonal value is zero, take its corresponding coefficient to be zero.

#### 5. Update the approximate solution

Apply the Krylov correction:

$$
x\leftarrow x+\sum_{j=1}^{\ell}y_jv_j.
$$

Return to the beginning of the restart cycle. The estimated residual used
inside the Arnoldi loop is only an early-exit signal; convergence is declared
only after recomputing the true residual $b-Ax$.

## Compact pseudocode

```text
RESTARTED-GMRES(A, b, x, m, maximum_iterations, relative_tolerance,
                absolute_tolerance)

    b_norm ← norm(b)
    iterations ← 0

    if b_norm = 0
        x ← 0
        return x, converged

    repeat
        r ← b - A x
        residual_abs ← norm(r)
        residual_rel ← residual_abs / b_norm

        if residual_abs ≤ absolute_tolerance
           or residual_rel ≤ relative_tolerance
            return x, converged

        if iterations = maximum_iterations
            return x, not converged

        v[1] ← r / residual_abs
        g ← [residual_abs, 0, ..., 0]

        for j ← 1 to m
            if iterations = maximum_iterations
                break

            iterations ← iterations + 1
            w ← A v[j]
            w_norm ← norm(w)

            previous ← w_norm
            for pass ← 1 to 2
                c[1..j] ← dot_batch(v[1..j], w)     // one kernel, one copy back
                w ← w - sum_i c[i] v[i]             // one kernel
                H[i,j] ← (pass = 1) ? c[i] : H[i,j] + c[i]

                w_orth ← norm(w)
                if w_orth > eta * previous          // eta = 1/sqrt(2)
                    break                           // that pass was enough
                previous ← w_orth

            H[j+1,j] ← w_orth
            breakdown ← (H[j+1,j] ≤ eps(basis) * w_norm)

            if not breakdown
                v[j+1] ← w / H[j+1,j]

            apply rotations 1,...,j-1 to column j of H
            construct rotation j to eliminate H[j+1,j]
            apply rotation j to H and g

            inner_steps ← j
            estimated_residual ← abs(g[j+1])

            if estimated_residual ≤ absolute_tolerance
               or estimated_residual / b_norm ≤ relative_tolerance
               or breakdown
                break

        solve upper-triangular system
            H[1:inner_steps, 1:inner_steps] y = g[1:inner_steps]

        x ← x + sum from j=1 to inner_steps of y[j] v[j]

    forever
```

## Key properties

- **Restarting:** at most $m+1$ basis vectors are needed in one cycle.
- **Classical Gram–Schmidt, reorthogonalized on demand:** each new Krylov
  vector is orthogonalized against the whole current basis at once, and the
  pass is repeated only when it shortened the vector by more than $1/\sqrt2$.
  One pass of it is less stable than modified Gram–Schmidt; two are equivalent,
  and the test spends the second only where it is earned.
- **Incremental least squares:** Givens rotations update the reduced problem
  without solving it from scratch after every inner iteration.
- **Iteration accounting:** only Arnoldi steps count toward
  $N_{\max}$.
- **Reliable stopping:** the cheap Givens estimate may end an inner cycle,
  but only the recomputed true residual can produce a converged result.
- **Happy breakdown:** a zero new-vector norm ends the current cycle because
  no additional Krylov direction exists.

## GPU implementation

### What runs where

The split follows the cost of the operation, not its position in the algorithm.

| | lives on | why |
|---|---|---|
| $A$, $b$, $x$, $r$, $w$, the Krylov basis $V$ | device | everything $O(n)$ |
| $\bar H$, $c$, $s$, $g$, $y$ | host | $O(m^2)$ at most, and sequential in $j$ |

Rotating a 30-column Hessenberg matrix is a few hundred flops: a kernel launch
costs more than the arithmetic, and step $j$ depends on step $j-1$, so there is
nothing to parallelize. It stays on the CPU.

The device vectors are uploaded once at the top of `gmres_solver` and read back
once at the end. Between those two points no $O(n)$ array crosses the bus.

### Scalars that must come back

$\operatorname{dot}$ and $\|\cdot\|_2$ reduce a vector to one number that the
algorithm branches on -- the $h_{i,j}$ build the Hessenberg column the Givens
rotations act on, and $\|w\|_2$ decides the happy-breakdown test. Each such
scalar ends in a device-to-host copy and a synchronization.

*How many* of them there are per Arnoldi step is a design decision rather than
a fixed cost, and it is why the orthogonalization is classical Gram-Schmidt.
Modified Gram-Schmidt cannot start orthogonalization $i$ before coefficient
$i-1$ has been applied, so it needs $j$ separate round trips per step; the
classical form computes every coefficient against the same $w$, so one batched
reduction produces all $j$ and one copy brings them back.

That matters because the round trip does not shrink with the problem. Measured
here, a `dot` costs a flat ~15 &micro;s at every size from $n=10^3$ to
$n=8\times10^5$, while the work inside it grows from under 2 &micro;s to about
19 &micro;s. Below roughly $n=10^5$ the solver is therefore waiting, not
computing, and the batched form removes most of that wait; above it the
transfer hides behind real work and the two converge.

The batched pair is also cheaper in traffic than the loop it replaces:
`axpy_batch` reads $w$ once and writes it once whatever $k$ is, where $k$
separate `axpy` calls each re-read and rewrite it.

`axpy`, `scal`, `copy` and both SpMV variants return without synchronizing;
their results are only ever consumed by later kernels on the same stream, which
are ordered after them.

The reductions run in two stages -- a grid-stride pass producing one partial per
block, then a single block summing the partials -- with the scratch buffers
allocated once and reused, so no `cudaMalloc` sits on the critical path.

### SpMV

CSR has no single good parallelization, so both of the standard ones are kept
and `launch_csr_spmv` picks on the average row length:

- **scalar**, one thread per row. Lanes in a warp walk unrelated rows, so the
  loads do not coalesce.
- **vector**, one warp per row, finished with a `__shfl_down_sync` reduction.
  Consecutive lanes read consecutive nonzeros.

For the 5-point stencil in `main.cpp` the vector kernel would leave 27 of every
32 lanes idle, and measurement agrees with the heuristic: forcing it there makes
the whole solve about 2.5x slower. The crossover is set at 8 nonzeros per row.

### Precision

Unchanged: `AT = double` is what every kernel accumulates in, the matrix and the
Krylov basis are stored as `float`. The accessors are the only place that knows
the difference, exactly as on the CPU -- they just carry device pointers now and
their `load`/`store` are `__host__ __device__`.

Reductions sum in a different order than a sequential loop, so the residual
differs from the CPU version in the last few digits. Iteration counts are
identical.

### Building

```sh
cmake -S . -B build
cmake --build build -j
./run.sh          # or: build/gmres_bench -n 1000 -m 15 -i 200 -r 1e-5 -a 1e-5
ctest --test-dir build
```

The build detects the GPU's compute capability with `nvidia-smi`. Override it
with `-DGMRES_CUDA_ARCH=80`, or use `-DGMRES_CUDA_ARCH=keep` to leave
`CMAKE_CUDA_ARCHITECTURES` alone. Getting this wrong does not fail the build:
the cubin simply will not match the device, the driver JIT-compiles the embedded
PTX instead, and *that* fails at the first kernel launch if the CUDA toolkit is
newer than the driver.

### Measured

RTX 4080 SUPER against a single CPU core, `-m 15 -i 200 -r 1e-5 -a 1e-5`,
best of 3, GPU timings including the transfers:

| grid | unknowns | iters | CPU (s) | GPU (s) | speedup |
|-----:|---------:|------:|--------:|--------:|--------:|
| 100 | 10 000 | 123 | 0.0119 | 0.0218 | 0.5x |
| 220 | 48 400 | 110 | 0.0396 | 0.0197 | 2.0x |
| 500 | 250 000 | 116 | 0.2406 | 0.0326 | 7.4x |
| 1000 | 1 000 000 | 98 | 0.8525 | 0.0672 | 12.7x |
| 1500 | 2 250 000 | 95 | 1.8946 | 0.1272 | 14.9x |

Below roughly 30 000 unknowns the GPU loses: at that size a kernel is a few
microseconds of work behind a few microseconds of launch and synchronization
overhead, and the per-reduction round trip described above dominates. The
asymptote is set by memory bandwidth, which is what these kernels are limited by.
