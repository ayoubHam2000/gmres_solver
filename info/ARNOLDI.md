# The Arnoldi process from scratch — intuition, mathematics, and implementation

Arnoldi builds a numerically useful basis for a Krylov subspace. It is the
part of GMRES that turns repeated matrix-vector products into stable,
orthonormal search directions and a much smaller matrix.

This chapter focuses only on Arnoldi. For the complete linear-solver story,
see [README.md](README.md).

We assume throughout that

$$
A\in\mathbb R^{n\times n},
\qquad
r_0\in\mathbb R^n,
\qquad
r_0\ne0.
$$

The same algorithm works for complex matrices after replacing ordinary
transposes by conjugate transposes.

---

## 1. What problem does Arnoldi solve?

Starting with a vector $r_0$, repeated multiplication by $A$ produces

$$
r_0,\quad Ar_0,\quad A^2r_0,\quad A^3r_0,\ldots
$$

The span of the first $m$ vectors is the Krylov subspace

$$
\mathcal K_m(A,r_0)
=
\operatorname{span}
\{r_0,Ar_0,\ldots,A^{m-1}r_0\}.
$$

These raw vectors are usually a poor basis. Their lengths may differ by many
orders of magnitude, and repeated multiplication by $A$ often makes them
almost parallel. A calculation using such a basis can amplify rounding
errors severely.

Arnoldi replaces the raw sequence by vectors

$$
v_1,v_2,\ldots,v_m
$$

with two properties:

1. They span the same Krylov subspace:

   $$
   \operatorname{span}\{v_1,\ldots,v_j\}
   =
   \mathcal K_j(A,r_0).
   $$

2. They are orthonormal:

   $$
   v_i^\top v_j=
   \begin{cases}
   1,&i=j,\\
   0,&i\ne j.
   \end{cases}
   $$

Arnoldi also records how $A$ acts on this basis in a small upper-Hessenberg
matrix $\bar H_m$:

$$
\boxed{AV_m=V_{m+1}\bar H_m}.
$$

Here

$$
V_m=[v_1|\cdots|v_m]\in\mathbb R^{n\times m},
$$

and

$$
\bar H_m\in\mathbb R^{(m+1)\times m}.
$$

This identity is the output that GMRES needs.

---

## 2. The geometric idea

Suppose $v_1,\ldots,v_j$ have already been constructed.

### Expand

Compute

$$w=Av_j.$$

Because $v_j$ belongs to $\mathcal K_j$, the new vector belongs to
$\mathcal K_{j+1}$. It may contain both old directions and one new direction.

### Measure an old component

For a unit vector $v_i$, the scalar

$$h_{ij}=v_i^\top w$$

measures the signed amount of $w$ pointing along $v_i$. The vector

$$h_{ij}v_i$$

is the orthogonal projection of $w$ onto $v_i$.

### Remove every old component

For $i=1,\ldots,j$, perform

$$w\leftarrow w-h_{ij}v_i.$$

After these subtractions, $w$ is perpendicular to all existing basis
vectors, apart from floating-point roundoff.

### Normalize the new component

Compute

$$h_{j+1,j}=\|w\|_2.$$

If it is nonzero, define

$$v_{j+1}=\frac{w}{h_{j+1,j}}.$$

The division makes the new direction have unit length. The removed length is
stored in $h_{j+1,j}$ so that no information is lost.

Combining these operations gives

$$
Av_j
=
h_{1j}v_1+h_{2j}v_2+\cdots
+h_{jj}v_j+h_{j+1,j}v_{j+1}.
$$

This is one column of the Arnoldi relation.

---

## 3. Why the small matrix is upper Hessenberg

At iteration $j$, only the vectors

$$v_1,\ldots,v_j,v_{j+1}$$

are involved in the representation of $Av_j$. Future basis vectors cannot
appear. Therefore column $j$ of $\bar H_m$ can have nonzero entries only
through row $j+1$:

$$
\bar H_m=
\begin{pmatrix}
h_{11}&h_{12}&h_{13}&\cdots&h_{1m}\\
h_{21}&h_{22}&h_{23}&\cdots&h_{2m}\\
0     &h_{32}&h_{33}&\cdots&h_{3m}\\
0     &0     &h_{43}&\cdots&h_{4m}\\
\vdots&\vdots&\vdots&\ddots&\vdots\\
0     &0     &0     &\cdots&h_{m+1,m}
\end{pmatrix}.
$$

A matrix with zeros below its first subdiagonal is called **upper
Hessenberg**. It is almost upper triangular, except for one allowed
subdiagonal.

---

## 4. Mathematical algorithm

Set

$$
\beta=\|r_0\|_2,
\qquad
v_1=\frac{r_0}{\beta}.
$$

For $j=1,2,\ldots,m$:

1. Expand the Krylov space:

   $$
   w\leftarrow Av_j.
   $$

2. Remove all existing basis directions:

   $$
   \begin{aligned}
   h_{ij}&\leftarrow v_i^\top w,\\
   w&\leftarrow w-h_{ij}v_i,
   \qquad i=1,\ldots,j.
   \end{aligned}
   $$

3. Measure the new component:

   $$
   h_{j+1,j}\leftarrow\|w\|_2.
   $$

4. If $h_{j+1,j}$ is effectively zero, stop.

5. Otherwise normalize:

   $$
   v_{j+1}\leftarrow\frac{w}{h_{j+1,j}}.
   $$

The inner orthogonalization loop is **modified Gram–Schmidt** because each
coefficient is calculated using the already-updated $w$.

---

## 5. Translating the mathematics into arrays

Mathematical notation usually starts indices at 1. Python and most
programming languages start them at 0.

| Mathematical object | Meaning | NumPy storage |
|---|---|---|
| $v_1$ | Initial normalized vector | `V[:, 0]` |
| $v_j$ | Current basis vector | `V[:, j]` when `j` is zero-based |
| $v_{j+1}$ | Newly generated vector | `V[:, j + 1]` |
| $h_{ij}$ | Projection coefficient | `H[i, j]` |
| $h_{j+1,j}$ | New-vector norm | `H[j + 1, j]` |
| $V_{m+1}$ | All generated vectors | array shape `(n, m + 1)` |
| $\bar H_m$ | Hessenberg coefficients | array shape `(m + 1, m)` |

For a requested `m` Arnoldi steps, allocate one more basis vector than the
number of steps:

```python
V = np.zeros((n, m + 1))
H = np.zeros((m + 1, m))
```

The extra vector is needed because step `m` can generate $v_{m+1}$. The
extra row of `H` stores its coefficient.

The zero-based loop is

```python
for j in range(m):
    ...
```

and the orthogonalization loop includes the current vector:

```python
for i in range(j + 1):
    ...
```

Using `range(j)` here is an off-by-one error: it fails to remove the
component along `V[:, j]`.

---

## 6. A minimal NumPy implementation

The following version accepts either a NumPy matrix or a function that
computes a matrix-vector product.

```python
import numpy as np


def arnoldi(A, r0, m, breakdown_tol=None, dtype=None):
    """Build an Arnoldi basis for K_m(A, r0).

    Parameters
    ----------
    A : array_like or callable
        Square matrix, or a function implementing v -> A @ v.
    r0 : array_like, shape (n,)
        Nonzero starting vector.
    m : int
        Maximum number of Arnoldi steps.
    breakdown_tol : float or None
        Absolute threshold for declaring that no new direction exists.
        If None, a scale-aware threshold is selected at each iteration.
    dtype : NumPy dtype or None
        Arithmetic type. Usually inferred automatically. Pass a complex
        dtype explicitly when A is a callable that returns complex vectors
        but r0 itself is real.

    Returns
    -------
    V : ndarray, shape (n, k + 1)
        Orthonormal Arnoldi vectors. If breakdown occurs before any new
        vector can be stored, the shape is instead (n, k).
    H : ndarray, shape (k + 1, k)
        Upper-Hessenberg coefficients for the completed steps. On breakdown,
        the reduced square matrix has shape (k, k).
    k : int
        Number of completed Arnoldi steps.
    breakdown : bool
        True when the Krylov space stopped growing.
    """
    r0 = np.asarray(r0)

    if r0.ndim != 1:
        raise ValueError("r0 must be a one-dimensional vector")
    if m < 0:
        raise ValueError("m must be nonnegative")

    n = r0.size
    if m > n:
        raise ValueError("m cannot exceed the vector dimension n")

    beta = np.linalg.norm(r0)
    if beta == 0:
        raise ValueError("r0 must be nonzero")

    if callable(A):
        matvec = A
        if dtype is None:
            dtype = np.result_type(r0, float)
    else:
        A = np.asarray(A)
        if A.shape != (n, n):
            raise ValueError("A must have shape (n, n)")
        matvec = lambda v: A @ v
        if dtype is None:
            dtype = np.result_type(r0, A, float)

    V = np.zeros((n, m + 1), dtype=dtype)
    H = np.zeros((m + 1, m), dtype=dtype)
    V[:, 0] = r0 / beta

    for j in range(m):
        w = np.asarray(matvec(V[:, j]), dtype=dtype).copy()
        if w.shape != (n,):
            raise ValueError("A must map a vector of shape (n,) to shape (n,)")

        norm_before = np.linalg.norm(w)

        # Modified Gram-Schmidt.
        for i in range(j + 1):
            H[i, j] = np.vdot(V[:, i], w)
            w -= H[i, j] * V[:, i]

        h_next = np.linalg.norm(w)
        H[j + 1, j] = h_next

        if breakdown_tol is None:
            tol = (
                10
                * np.finfo(V.real.dtype).eps
                * max(1.0, norm_before)
            )
        else:
            tol = breakdown_tol

        if h_next <= tol:
            # j + 1 columns v_1,...,v_{j+1} already exist.
            # There are j + 1 completed Arnoldi relations.
            k = j + 1
            return V[:, :k], H[:k, :k], k, True

        V[:, j + 1] = w / h_next

    return V, H, m, False
```

### Important note about the breakdown return shape

During ordinary completion of `k` steps, the relation is

```text
A @ V[:, :k] = V[:, :k+1] @ H[:k+1, :k]
```

During exact breakdown at step `k`, the coefficient `H[k, k-1]` is zero and
there is no meaningful new vector `V[:, k]`. The reduced relation is

```text
A @ V[:, :k] = V[:, :k] @ H[:k, :k]
```

The implementation returns this reduced square form on breakdown instead of
returning a fake zero basis vector. Code consuming the result must check the
`breakdown` flag.

---

## 7. Reading the implementation line by line

### Convert and validate the input

```python
r0 = np.asarray(r0)
```

This allows callers to pass a list or an array. The dimensionality check
prevents accidental column vectors of shape `(n, 1)`, which can trigger
surprising NumPy broadcasting.

### Select the matrix-vector operation

```python
matvec = A if callable(A) else lambda v: A @ v
```

Arnoldi never needs individual entries of $A$. It only needs the result of
$Av$. Supporting a callable makes the implementation **matrix free**:

```python
def matvec(v):
    return apply_physical_operator(v)

V, H, k, breakdown = arnoldi(matvec, r0, m=30)
```

This matters when $A$ is too large to store or is naturally represented as
an operation.

### Normalize the starting vector

```python
beta = np.linalg.norm(r0)
V[:, 0] = r0 / beta
```

If `beta` is zero, division is impossible and there is no Krylov direction.
In GMRES, a zero initial residual means the initial guess already solves the
system.

### Make a fresh work vector

```python
w = np.asarray(matvec(V[:, j]), dtype=dtype)
```

The work vector must be safe to modify. A production implementation may use
`.copy()` if the matrix-vector callback could return a view or shared buffer.

### Compute and subtract projections

```python
for i in range(j + 1):
    H[i, j] = np.vdot(V[:, i], w)
    w -= H[i, j] * V[:, i]
```

`np.vdot` conjugates its first argument, so this code also has the correct
inner product for complex data. For real vectors it is the ordinary dot
product.

The coefficient must be calculated before its projection is subtracted.
Each following coefficient is computed using the updated `w`; that ordering
is modified Gram–Schmidt.

### Save the norm before dividing

```python
H[j + 1, j] = np.linalg.norm(w)
V[:, j + 1] = w / H[j + 1, j]
```

Do not overwrite `w` with its normalized value before saving its norm. The
unnormalized length is a required entry of the Hessenberg matrix.

---

## 8. Breakdown and near-breakdown

### Exact breakdown

If

$$h_{j+1,j}=0,$$

then the orthogonalized $Av_j$ has no new component:

$$
Av_j\in\operatorname{span}\{v_1,\ldots,v_j\}.
$$

The Krylov subspace is now invariant under $A$. This is usually called
**happy** or **lucky breakdown**. For GMRES with nonsingular $A$, the exact
correction is contained in the current subspace, so the small problem can be
solved immediately.

Never execute

```python
V[:, j + 1] = w / H[j + 1, j]
```

before checking the denominator. Doing so creates `NaN` or infinite values.

### Numerical near-breakdown

In floating-point arithmetic, a vector that is mathematically zero may have
a tiny nonzero norm. Testing only

```python
H[j + 1, j] == 0
```

is therefore unreliable.

A practical test compares the remaining norm to the scale of the vector
before orthogonalization:

$$
h_{j+1,j}
\le
C\,\epsilon_{\mathrm{mach}}\max(1,\|Av_j\|_2),
$$

where $\epsilon_{\mathrm{mach}}$ is machine precision and $C$ is a modest
safety factor. The best threshold depends on the application and scaling.

A very small but genuinely nonzero subdiagonal is called a
**near-breakdown**. Normalizing it can magnify roundoff. Robust production
solvers need a deliberate policy: terminate, reorthogonalize, or use a more
advanced recovery strategy.

---

## 9. Loss of orthogonality and reorthogonalization

Modified Gram–Schmidt is more stable than classical Gram–Schmidt, but for a
long basis it can still lose orthogonality.

A common improvement is a second orthogonalization pass:

```python
for i in range(j + 1):
    correction = np.vdot(V[:, i], w)
    H[i, j] += correction
    w -= correction * V[:, i]
```

The coefficients are **added** to `H[i, j]`; they must not replace the
coefficients from the first pass.

The full section becomes

```python
for i in range(j + 1):
    H[i, j] = np.vdot(V[:, i], w)
    w -= H[i, j] * V[:, i]

for i in range(j + 1):
    correction = np.vdot(V[:, i], w)
    H[i, j] += correction
    w -= correction * V[:, i]
```

Performing two passes every time is simple and robust, but costs twice as
many inner products and vector updates. More advanced implementations use
**selective reorthogonalization** only when an orthogonality-loss test says
it is needed.

---

## 10. Verification: tests every implementation should pass

Never validate Arnoldi only by looking at printed vectors. Test the
properties that define the algorithm.

### Test 1: orthonormality

For a run without breakdown:

```python
I = np.eye(V.shape[1])
orthogonality_error = np.linalg.norm(V.T @ V - I)
print(orthogonality_error)
```

Mathematically,

$$
V_{m+1}^\top V_{m+1}=I.
$$

The error should be small relative to the problem size and machine
precision. It will not be exactly zero because calculations are rounded.

For complex data, use:

```python
V.conj().T @ V
```

### Test 2: the Arnoldi relation

For a matrix `A` and a run without breakdown:

```python
left = A @ V[:, :k]
right = V[:, :k + 1] @ H[:k + 1, :k]
relation_error = np.linalg.norm(left - right)
relative_error = relation_error / np.linalg.norm(left)
print(relative_error)
```

This tests

$$
AV_m=V_{m+1}\bar H_m.
$$

For a callable operator:

```python
left = np.column_stack([A(V[:, j]) for j in range(k)])
```

For breakdown, use the reduced returned shapes:

```python
left = A @ V
right = V @ H
```

### Test 3: Hessenberg structure

```python
hessenberg_error = np.linalg.norm(np.tril(H, -2))
print(hessenberg_error)
```

`np.tril(H, -2)` extracts everything below the first subdiagonal. Those
entries should be zero because the algorithm never writes to them.

### Test 4: same Krylov space

For a small, well-conditioned experiment, explicitly construct the raw
Krylov matrix:

```python
K = np.empty((n, k))
K[:, 0] = r0
for j in range(1, k):
    K[:, j] = A @ K[:, j - 1]

projection_error = np.linalg.norm(K - V[:, :k] @ (V[:, :k].T @ K))
print(projection_error / np.linalg.norm(K))
```

The expression

```python
V[:, :k] @ (V[:, :k].T @ K)
```

projects every raw Krylov vector onto the Arnoldi space. A small difference
shows that both constructions span the same space.

This test is educational, not a production operation. Explicit powers of
$A$ are exactly what Arnoldi is designed to avoid.

---

## 11. A complete runnable example

```python
import numpy as np


A = np.array(
    [
        [4.0, 1.0, 0.0, 0.0],
        [0.0, 3.0, 1.0, 0.0],
        [0.0, 0.0, 2.0, 1.0],
        [1.0, 0.0, 0.0, 1.0],
    ]
)
r0 = np.array([1.0, -1.0, 2.0, 0.5])

V, H, k, breakdown = arnoldi(A, r0, m=3)

print("completed steps:", k)
print("breakdown:", breakdown)
print("V shape:", V.shape)
print("H shape:", H.shape)

if breakdown:
    orth_error = np.linalg.norm(V.T @ V - np.eye(k))
    arnoldi_error = np.linalg.norm(A @ V - V @ H)
else:
    orth_error = np.linalg.norm(
        V.T @ V - np.eye(k + 1)
    )
    arnoldi_error = np.linalg.norm(
        A @ V[:, :k] - V[:, :k + 1] @ H
    )

print("orthogonality error:", orth_error)
print("Arnoldi relation error:", arnoldi_error)
print("Hessenberg structure error:", np.linalg.norm(np.tril(H, -2)))
```

The exact error values depend on the platform, but for this small problem
they should normally be close to machine precision.

---

## 12. Common implementation mistakes

### Allocating only `m` basis columns

Wrong:

```python
V = np.zeros((n, m))
```

Correct:

```python
V = np.zeros((n, m + 1))
```

The Arnoldi relation after $m$ steps needs $v_{m+1}$.

### Forgetting the current basis vector

Wrong:

```python
for i in range(j):
```

Correct:

```python
for i in range(j + 1):
```

The component along $v_j$ must also be removed.

### Normalizing before recording the norm

The subdiagonal coefficient is the length of the unnormalized remainder.
Save it first, then divide.

### Dividing during breakdown

Always test `H[j + 1, j]` before using it as a denominator.

### Constructing powers of $A$

Do not calculate `matrix_power(A, j)` or explicitly form $A^j$. Arnoldi
requires only one new `A @ v` operation per iteration.

### Using the wrong inner product for complex vectors

For complex vectors, use

```python
np.vdot(v, w)
```

or

```python
v.conj() @ w
```

instead of `v.T @ w`.

### Returning unused zero columns

If breakdown occurs early, slice `V` and `H` to the valid dimensions.
Otherwise callers can accidentally treat an unused zero column as a basis
vector.

### Expecting exact zeros

Floating-point orthogonality and the Arnoldi relation hold up to roundoff.
Use norm-based tolerances rather than exact array equality.

---

## 13. Computational cost

At iteration $j$, Arnoldi performs:

- one matrix-vector product $Av_j$,
- $j$ inner products,
- $j$ vector subtraction-and-scaling operations,
- one vector norm and one normalization.

After $m$ steps:

- matrix-vector products: $m$,
- basis storage: $m+1$ vectors of length $n$, or $O(nm)$ memory,
- orthogonalization work: $O(nm^2)$ in total,
- Hessenberg storage: $O(m^2)$.

The growing basis and orthogonalization cost are why restarted GMRES limits
the Arnoldi basis to a fixed number of vectors.

---

## 14. Arnoldi versus related processes

- **Power iteration** repeatedly applies $A$ but keeps essentially one
  direction. Arnoldi retains and orthogonalizes all discovered directions.
- **Lanczos** is the symmetric/Hermitian special case. Symmetry reduces the
  upper-Hessenberg matrix to a tridiagonal matrix and gives a short
  recurrence.
- **Gram–Schmidt** orthogonalizes a supplied list of vectors. Arnoldi
  interleaves Gram–Schmidt with matrix-vector products so the supplied
  vectors are generated implicitly.
- **GMRES** uses Arnoldi's $V$ and $\bar H$ to minimize the linear-system
  residual. Arnoldi itself builds the basis; it does not by itself solve
  $Ax=b$.

---

## 15. Final mental model

One Arnoldi iteration can be remembered as:

1. **Apply:** compute $w=Av_j$.
2. **Remove:** subtract all components already represented by the basis.
3. **Measure:** store the remaining length in $h_{j+1,j}$.
4. **Normalize:** turn the remainder into $v_{j+1}$.
5. **Record:** the projection coefficients form column $j$ of $\bar H$.

The result is a stable coordinate system for the Krylov space and the small
matrix identity

$$
AV_m=V_{m+1}\bar H_m.
$$

That identity is the bridge from the large matrix $A$ to the small
least-squares problem used by GMRES.
