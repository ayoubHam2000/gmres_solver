# Restarted GMRES: Algorithmic Description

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
2. orthogonalizes using modified Gram–Schmidt,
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

3. Orthogonalize $w$ against the existing basis using modified
   Gram–Schmidt. For $i=1,2,\ldots,j$:

   $$
   h_{i,j}=v_i^T w,
   $$

   $$
   w\leftarrow w-h_{i,j}v_i.
   $$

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

            for i ← 1 to j
                H[i,j] ← dot(v[i], w)
                w ← w - H[i,j] v[i]

            H[j+1,j] ← norm(w)
            breakdown ← (H[j+1,j] = 0)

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
- **Modified Gram–Schmidt:** each new Krylov vector is orthogonalized against
  the current basis one vector at a time.
- **Incremental least squares:** Givens rotations update the reduced problem
  without solving it from scratch after every inner iteration.
- **Iteration accounting:** only Arnoldi steps count toward
  $N_{\max}$.
- **Reliable stopping:** the cheap Givens estimate may end an inner cycle,
  but only the recomputed true residual can produce a converged result.
- **Happy breakdown:** a zero new-vector norm ends the current cycle because
  no additional Krylov direction exists.
