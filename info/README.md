# GMRES from scratch — the math and the algorithm, step by step

This chapter assumes that you are new to Krylov methods. It first explains
the entire journey from a linear system to the GMRES algorithm, without
implementation details. After that, every mathematical object is introduced
again as part of the step-by-step algorithm.

For a standalone treatment with NumPy code, array shapes, indexing,
breakdown handling, reorthogonalization, and verification tests, see
[The Arnoldi process from scratch](ARNOLDI.md).

Our goal is to solve the linear system

$$ Ax = b, \qquad A \in \mathbb{R}^{n \times n} \text{ nonsingular, possibly non-symmetric} $$

Here:

- $A$ is a known $n\times n$ matrix,
- $b$ is a known vector,
- $x$ is the unknown vector that we want,
- "nonsingular" means there is one unique solution $x_*=A^{-1}b$,
- "non-symmetric" means that GMRES does not require $A^\top=A$.

In principle, we could factorize $A$ with a direct method such as Gaussian
elimination or LU factorization. For a very large sparse matrix, however, the
factors can require much more memory than $A$ itself. GMRES is an
**iterative method**: it starts with a guess and improves it using only

- one **matrix-vector product** $v \mapsto Av$ per iteration,
- vector inner products $u^\top v$,
- vector norms $\|v\|_2$,
- vector additions and scalar multiplications.

This is important when $A$ has millions of rows, or when $A$ is represented
by a function that computes $Av$ rather than by a stored matrix.

GMRES = **G**eneralized **M**inimal **RES**idual. The name is the whole idea:
at step $m$ it finds the vector in a certain $m$-dimensional search space
whose residual has the *smallest possible norm*. Everything below is the
machinery needed to do that minimization cheaply.

---

## First: the whole GMRES story from $Ax=b$ to a solution

Before studying the formulas, keep this picture in mind.

### 1. Start with any guess

Choose $x_0$. If we know nothing, $x_0=0$ is fine. Usually $Ax_0\ne b$, so
the guess is not yet the solution.

The difference

$$r_0=b-Ax_0$$

is called the **residual**. It measures how badly the current guess fails to
satisfy the equation. If $r_0=0$, then $Ax_0=b$ and we are finished.

### 2. Search for a correction, not for a completely new vector

Write the unknown exact solution as

$$x_*=x_0+z_*.$$

The vector $z_*$ is the correction that would turn our guess into the exact
solution. Substitution gives

$$A(x_0+z_*)=b
\quad\Longrightarrow\quad
Az_*=b-Ax_0=r_0.$$

Thus the correction solves another linear system:

$$Az_*=r_0.$$

Of course, this is not immediately easier than the original system. The key
decision in GMRES is to search for an *approximate* correction in a small
space that grows one direction per iteration.

### 3. Build useful correction directions

The first natural correction direction is $r_0$: it directly points in the
direction in which the equation is currently unsatisfied. To learn how the
matrix changes that direction, compute $Ar_0$. Then compute $A^2r_0$, and so
on. After $m$ iterations, the available directions lie in

$$
\mathcal K_m(A,r_0)
=\operatorname{span}\{r_0,Ar_0,A^2r_0,\ldots,A^{m-1}r_0\}.
$$

This is the **Krylov subspace**. The word "span" means every linear
combination of the listed vectors. For example,

$$
z=c_0r_0+c_1Ar_0+c_2A^2r_0
$$

belongs to $\mathcal K_3(A,r_0)$ for any scalars $c_0,c_1,c_2$.

The search space is nested:

$$
\mathcal K_1\subseteq\mathcal K_2\subseteq\mathcal K_3\subseteq\cdots.
$$

Each iteration therefore gives GMRES at least one more possible correction
direction; it never removes an earlier choice.

### 4. Replace the awkward directions by clean orthonormal directions

The raw vectors $r_0,Ar_0,A^2r_0,\ldots$ often become almost parallel. They
may describe a good subspace while forming a terrible coordinate system for
that subspace. It is like describing locations on a sheet of paper using two
arrows that point almost in the same direction: small rounding errors in the
coordinates can cause large errors in the represented point.

GMRES therefore constructs vectors

$$v_1,v_2,\ldots,v_m$$

that span exactly the same Krylov subspace but are **orthonormal**:

$$
v_i^\top v_j =
\begin{cases}
1,&i=j,\\
0,&i\ne j.
\end{cases}
$$

"Orthogonal" means perpendicular; "normal" means unit length. With an
orthonormal basis:

- no direction duplicates information already carried by another direction,
- coordinates do not become artificially huge through cancellation,
- lengths are preserved: if $V=[v_1|\cdots|v_m]$, then
  $\|Vy\|_2=\|y\|_2$,
- projection and least-squares calculations are stable and simple.

The **Arnoldi process** builds this basis. At iteration $j$, it computes
$Av_j$, subtracts every component pointing along the old basis vectors, and
normalizes what remains. The remaining piece is the genuinely new direction.

### 5. Try every correction in the current subspace

Once $V_m=[v_1|\cdots|v_m]$ is available, every correction in the current
search space can be written as

$$z=V_my,$$

where $y\in\mathbb R^m$ contains only $m$ coefficients. Hence every candidate
solution has the form

$$x=x_0+V_my.$$

GMRES asks: which values of $y$ make $\|b-Ax\|_2$ smallest?

Arnoldi provides a small matrix $\bar H_m$ satisfying

$$AV_m=V_{m+1}\bar H_m.$$

Using this identity and orthonormality, the large minimization becomes

$$
\min_{y\in\mathbb R^m}\|b-A(x_0+V_my)\|_2
=
\min_{y\in\mathbb R^m}\|\beta e_1-\bar H_my\|_2.
$$

The left problem uses vectors of length $n$; the right problem uses a matrix
of only $(m+1)\times m$. This reduction is the central achievement of
Arnoldi.

### 6. Solve the small problem and update the answer

GMRES solves the small **least-squares problem** for $y_m$, then forms

$$x_m=x_0+V_my_m.$$

It stops when the residual is sufficiently small. In an efficient
implementation, Givens rotations update the small least-squares problem one
column at a time, so the residual norm is known during every iteration.

### The complete flow in one view

$$
\boxed{
\begin{array}{c}
x_0\\
\downarrow\\
r_0=b-Ax_0\\
\downarrow\\
\mathcal K_m(A,r_0)\\
\downarrow\ \text{Arnoldi}\\
V_m,\ \bar H_m,\quad AV_m=V_{m+1}\bar H_m\\
\downarrow\\
y_m=\arg\min_y\|\beta e_1-\bar H_my\|_2\\
\downarrow\\
x_m=x_0+V_my_m\\
\downarrow\\
\text{stop if }\|b-Ax_m\|\text{ is small; otherwise expand the space}
\end{array}}
$$

Do not worry if every symbol in this summary is not yet clear. The following
steps build the same story slowly and explain why each part is necessary.

Work through the steps in order. Each one ends with a **check** — a property
that must hold numerically. Do not move on until it does.

---

## Step 0 — The residual, and what "solved" means

For an approximation $x$, define the **residual**

$$ r = b - Ax . $$

The residual and the error are different:

$$
\underbrace{e=x_*-x}_{\text{error: distance from the unknown answer}},
\qquad
\underbrace{r=b-Ax}_{\text{residual: failure to satisfy the equation}}.
$$

Because $b=Ax_*$,

$$r=Ax_*-Ax=A(x_*-x)=Ae.$$

Therefore $r=0$ exactly when $e=0$, provided $A$ is nonsingular. The error
cannot normally be computed because $x_*$ is unknown. The residual *can* be
computed because $A$, $b$, and the current $x$ are known. This is why an
iterative solver monitors the residual.

A small residual does not always guarantee an equally small error. From
$e=A^{-1}r$,

$$\|e\|_2\le \|A^{-1}\|_2\|r\|_2.$$

If $A$ is badly conditioned, $\|A^{-1}\|$ can be large. Nevertheless, the
residual is the practical quantity GMRES directly controls, and it tells us
how accurately the computed vector satisfies the original equation.

Starting from an initial guess $x_0$ (often $x_0 = 0$), the initial residual is

$$ r_0 = b - A x_0, \qquad \beta := \|r_0\|_2 . $$

Here $\|\cdot\|_2$ is Euclidean length:

$$\|r\|_2=\sqrt{r_1^2+r_2^2+\cdots+r_n^2}.$$

If $\beta=0$, the initial guess is already exact and the algorithm must
return immediately; otherwise the later expression $r_0/\beta$ would divide
by zero.

One possible **stopping criterion** is relative to the initial residual:

$$ \frac{\|b - A x_m\|_2}{\|r_0\|_2} \le \varepsilon
   \qquad (\text{e.g. } \varepsilon = 10^{-8}). $$

It asks GMRES to reduce the initial failure by a factor of $10^8$. A relative
test is better than simply requiring $\|r\|\le 10^{-8}$ because rescaling
$b$ also rescales the residual. Production solvers often combine relative
and absolute tolerances, for example

$$
\|r_m\|_2\le \text{atol}+\text{rtol}\,\|b\|_2.
$$

**Implement.** A function computing $r = b - Ax$ and the relative residual.

**Check.** Build a problem with a known answer: pick $x_{*}$, set
$b = A x_{*}$. Then $\|b - A x_{*}\| \approx 10^{-14}$ and
$\|b - A \cdot 0\| = \|b\|$.

---

## Step 1 — The search space: Krylov subspaces

The exact correction is

$$z_*=x_*-x_0=A^{-1}r_0.$$

If we could apply $A^{-1}$ cheaply, we would already be finished. Instead,
GMRES approximates the action of $A^{-1}$ using repeated applications of
$A$, which are assumed to be affordable.

Which $m$-dimensional space should contain the approximate correction?
GMRES uses the **Krylov subspace** generated by $A$ and $r_0$:

$$ \mathcal{K}_m(A, r_0)
   = \operatorname{span}\{\, r_0,\ A r_0,\ A^2 r_0,\ \dots,\ A^{m-1} r_0 \,\}. $$

Some vocabulary:

- A **subspace** is a collection of vectors closed under addition and scalar
  multiplication.
- The **span** of some vectors is the set of all their linear combinations.
- A **basis** is a non-redundant set of vectors whose span is the space.
- The **dimension** is the number of vectors in a basis.

The displayed list has $m$ vectors, but the dimension can be less than $m$
if one vector is a linear combination of earlier vectors. Arnoldi detects
this case as a zero subdiagonal coefficient.

Why this space?

1. **It is what you can afford.** Each new dimension costs exactly one
   product with $A$. We never explicitly form $A^2$ or $A^3$; the notation
   $A^2r_0$ means `A @ (A @ r0)`.
2. **The solution genuinely lives there.** By Cayley–Hamilton, $A^{-1}$ is a
   polynomial in $A$ of degree $< n$, so
   $A^{-1} r_0 \in \mathcal{K}_n(A, r_0)$: for $m$ large enough the *exact*
   correction is inside the space. GMRES will find it sooner if a low-degree
   polynomial suffices — this is why convergence depends on the spectrum
   of $A$.
3. Searching $x = x_0 + z$ with $z \in \mathcal{K}_m$ means
   $r = r_0 - Az$, i.e. $r = p(A)\, r_0$ for a polynomial $p$ of degree
   $\le m$ with $p(0)=1$. GMRES implicitly finds the *optimal* such
   polynomial — the one minimizing $\|p(A) r_0\|$.

The Cayley–Hamilton statement is a guarantee, not something the
implementation calculates. It says that every square matrix satisfies its
own characteristic polynomial. When $A$ is nonsingular, this identity can
be rearranged to express $A^{-1}$ as a combination of
$I,A,A^2,\ldots,A^{n-1}$. Therefore repeated actions of $A$ contain enough
information to reproduce the action of $A^{-1}$ after at most $n$ independent
directions in exact arithmetic.

The polynomial statement is easier to see by writing a candidate correction
as

$$
z=q_{m-1}(A)r_0
=c_0r_0+c_1Ar_0+\cdots+c_{m-1}A^{m-1}r_0.
$$

Its residual is

$$
r=r_0-Az
=\left(I-Aq_{m-1}(A)\right)r_0
=p_m(A)r_0,
$$

where $p_m(t)=1-tq_{m-1}(t)$ and therefore $p_m(0)=1$. GMRES chooses the
coefficients of this polynomial implicitly. You do not need to construct
$p_m$ to implement the method; the interpretation helps explain why the
eigenvalue distribution affects convergence.

**The numerical problem.** The natural basis
$r_0, Ar_0, A^2 r_0, \dots$ is unusable in floating point. Repeatedly
applying $A$ is the **power method**: every vector rotates toward the
dominant eigendirection of $A$, so successive basis vectors become almost
parallel and the basis is catastrophically ill-conditioned.

For example, suppose normalized $Ar_0$ and normalized $A^2r_0$ are nearly
the same vector. Mathematically, their tiny difference might contain a new
direction. Numerically, calculating that direction requires subtracting
nearly equal quantities, which destroys significant digits. We need the same
space expressed in a better coordinate system.

**Do this experiment (throwaway).** Form the matrix
$K = [\,r_0 \mid A r_0 \mid \dots \mid A^{7} r_0\,]$ with each column
normalized to unit length. Compute its condition number and the inner
product of the last two (normalized) columns.

The **condition number** of this basis matrix measures how sensitive its
coordinates are to small perturbations. A value near 1 is excellent; a very
large value means rounding errors can be greatly amplified. This is the
condition number of the basis experiment, not necessarily the condition
number of the original matrix $A$.

**Check (the point).** The condition number blows up (typically $>10^8$ by
8 columns) and the last two columns have inner product $\approx 1$: same
subspace, useless basis. We need an **orthonormal** basis of the *same*
space. That is Step 2.

---

## Step 2 — The Arnoldi process

Arnoldi is Gram–Schmidt applied to the Krylov sequence, interleaved with the
products by $A$. It produces, one vector per iteration:

- orthonormal vectors $v_1, \dots, v_m$ with
  $\operatorname{span}\{v_1,\dots,v_j\} = \mathcal{K}_j(A, r_0)$ for every $j$,
- a small **upper-Hessenberg** matrix
  $\bar{H}_m \in \mathbb{R}^{(m+1)\times m}$ (upper triangular plus one
  subdiagonal) holding all the orthogonalization coefficients.

### Why orthogonal vectors are needed

Suppose $V_m=[v_1|\cdots|v_m]$ and we represent a correction by $V_my$.
If the columns are nearly parallel, very different and possibly very large
coefficient vectors $y$ can represent nearly the same correction. Rounding
the coefficients then changes the correction unpredictably.

If the columns are orthonormal, the situation is ideal:

$$
V_m^\top V_m=I
\quad\Longrightarrow\quad
\|V_my\|_2^2
=y^\top V_m^\top V_my
=y^\top y
=\|y\|_2^2.
$$

Thus the coordinates have exactly the same length as the represented vector.
Orthonormality also lets us extract coordinates with inner products:
if $z=V_my$, then $V_m^\top z=y$.

### One Arnoldi iteration geometrically

Assume $v_1,\ldots,v_j$ are already orthonormal.

1. Compute $w=Av_j$. This applies $A$ one more time and proposes a direction
   in the next Krylov space.
2. The number $v_i^\top w$ measures how much of $w$ points along $v_i$.
   Because $v_i$ has unit length, $(v_i^\top w)v_i$ is the projection of
   $w$ onto $v_i$.
3. Subtract every old projection. What remains is perpendicular to all
   earlier vectors and therefore contains only new information.
4. Divide the remainder by its norm to create the next unit vector.

This is why Arnoldi is not an unrelated extra procedure: it is the mechanism
that safely turns the Krylov sequence into usable coordinates.

**Algorithm (Arnoldi, modified Gram–Schmidt).**

$$ v_1 = r_0 / \|r_0\| $$

For $j = 1, 2, \dots, m$:

1. $\quad w \leftarrow A v_j$  — expand the space
2. $\quad$ for $i = 1, \dots, j$:  — orthogonalize against all previous vectors
   $$ h_{ij} \leftarrow v_i^{\top} w, \qquad w \leftarrow w - h_{ij} v_i $$
3. $\quad h_{j+1,j} \leftarrow \|w\|_2$
4. $\quad$ if $h_{j+1,j} = 0$: **stop** (see "breakdown" below)
5. $\quad v_{j+1} \leftarrow w / h_{j+1,j}$

After the inner loop,

$$
w=Av_j-\sum_{i=1}^j h_{ij}v_i.
$$

The scalar $h_{j+1,j}=\|w\|$ records the length removed by normalization.
Consequently,

$$
Av_j=h_{1j}v_1+h_{2j}v_2+\cdots+h_{jj}v_j+h_{j+1,j}v_{j+1}.
$$

Note the order in line 2: each projection is subtracted from the *current*
$w$, and the next coefficient is computed from that updated $w$. This is
**modified** Gram–Schmidt (MGS). *Classical* GS computes all $h_{ij}$ from
the original $w$ first and subtracts afterwards — mathematically identical,
numerically much worse (orthogonality degrades visibly by $m \approx 50$).

**The Arnoldi relation.** Collect $V_m = [v_1 | \cdots | v_m]$. Line by line,
the algorithm says $A v_j = \sum_{i=1}^{j+1} h_{ij} v_i$, which in matrix
form is the single most important identity in GMRES:

$$ \boxed{\; A V_m = V_{m+1} \bar{H}_m \;} $$

Read it as: *the action of the $n \times n$ matrix $A$ on the Krylov
subspace is completely described by the tiny $(m{+}1) \times m$ matrix*
$\bar{H}_m$.

Why is $\bar H_m$ upper Hessenberg? In column $j$, the formula for $Av_j$
contains only $v_1,\ldots,v_{j+1}$. It cannot contain future vectors
$v_{j+2},v_{j+3},\ldots$ that have not been generated. Therefore entries
below row $j+1$ are zero:

$$
\bar H_m=
\begin{pmatrix}
h_{11}&h_{12}&h_{13}&\cdots\\
h_{21}&h_{22}&h_{23}&\cdots\\
0     &h_{32}&h_{33}&\cdots\\
0     &0     &h_{43}&\cdots\\
\vdots&\vdots&\vdots&\ddots
\end{pmatrix}.
$$

The extra row is necessary because multiplying the last available basis
vector $v_m$ by $A$ can create the new direction $v_{m+1}$.

**Breakdown is lucky.** If $h_{j+1,j} = 0$, then $A v_j$ already lies in
$\operatorname{span}\{v_1,\dots,v_j\}$: the Krylov space has stopped growing,
$\mathcal{K}_j$ is $A$-invariant, and one can show the **exact solution lies
in it**. Stop the loop and solve — you are done early, not broken.

**Implement.** `arnoldi(A, r0, m)` returning $V_{m+1}$ and $\bar{H}_m$.

**Check (all three, e.g. $n = 100$, $m = 20$):**

1. *Orthonormality:* $\|V_{m+1}^{\top} V_{m+1} - I\| \approx 10^{-14}$.
2. *Arnoldi relation:* $\|A V_m - V_{m+1} \bar{H}_m\| \approx 10^{-14}$.
3. *Hessenberg structure:* $h_{ij} = 0$ whenever $i > j+1$.

Check 1 is the one that exposes a classical-GS implementation — try both
at $m = 50$ and compare.

---

## Step 3 — The projected least-squares problem

Now we use the basis to choose the best correction. Search for the solution
in the **affine space**

$$ x = x_0 + V_m y, \qquad y \in \mathbb{R}^m \ \text{(the new unknown — only $m$ numbers!)} $$

An affine space is simply a subspace shifted by a fixed point. The correction
$V_my$ belongs to the Krylov subspace, while the candidate solution belongs
to $x_0+\mathcal K_m$. The matrix dimensions are

$$
V_m:\ n\times m,\qquad y:\ m\times1,\qquad x_0+V_my:\ n\times1.
$$

Compute its residual, using $r_0 = \beta v_1 = V_{m+1}(\beta e_1)$ and the
Arnoldi relation:

$$
b - Ax = r_0 - A V_m y
       = V_{m+1}\beta e_1 - V_{m+1} \bar{H}_m y
       = V_{m+1}\left( \beta e_1 - \bar{H}_m y \right),
$$

where $e_1 = (1, 0, \dots, 0)^{\top} \in \mathbb{R}^{m+1}$. Since $V_{m+1}$
has orthonormal columns, it preserves norms ($\|V_{m+1} z\| = \|z\|$), so

$$
\|b - Ax\|_2 = \left\| \beta e_1 - \bar{H}_m y \right\|_2 .
$$

Why does $r_0=V_{m+1}(\beta e_1)$? The first Arnoldi vector is
$v_1=r_0/\beta$, so $r_0=\beta v_1$. Multiplying $V_{m+1}$ by $e_1$ selects
its first column:

$$V_{m+1}e_1=v_1.$$

**This is the reduction.** Minimizing the residual over an $n$-dimensional
problem became an ordinary least-squares problem of size
$(m{+}1) \times m$ — typically $m \le 50$ while $n$ can be millions:

$$ y_m = \arg\min_{y \in \mathbb{R}^m} \left\| \beta e_1 - \bar{H}_m y \right\|_2,
   \qquad x_m = x_0 + V_m y_m . $$

It is called **least squares** because there are $m+1$ scalar equations but
only $m$ unknown coefficients. In general, no $y$ can make every component
of $\beta e_1-\bar H_my$ zero. We choose the $y$ that minimizes the sum of
squared components:

$$
\|\beta e_1-\bar H_my\|_2^2
=\sum_{i=1}^{m+1}
\left(\beta(e_1)_i-(\bar H_my)_i\right)^2.
$$

This is precisely where the word "minimal residual" in GMRES comes from.
It is not merely selecting a reasonable point in the Krylov space: it selects
the point with the smallest Euclidean residual among *all* current
candidates.

Note where orthonormality was used: without Step 2's check 1, the equality
$\|V_{m+1} z\| = \|z\|$ fails and the "minimal residual" is no longer
minimal. Every check has a job.

There is also a useful geometric consequence. At the least-squares
minimizer, the residual is perpendicular to every column of $AV_m$:

$$
(AV_m)^\top r_m=0.
$$

These are the **Petrov-Galerkin conditions** for GMRES. They say that no
small change along any available correction direction can further reduce
the residual. This fact is useful for theory, but it is not needed to code
the algorithm.

**Implement (GMRES, version 0).**

1. $r_0 = b - Ax_0$, $\beta = \|r_0\|$.
2. Run Arnoldi for $m$ steps → $V_{m+1}, \bar{H}_m$.
3. Solve the small least-squares problem for $y$ (use any ready-made
   least-squares routine *for now* — it is a scaffold that validates
   steps 0–3 before you build the proper solver in Step 4).
4. $x = x_0 + V_m y$.

**Check.**

- With $m = n$: relative residual $\approx$ machine precision. (In exact
  arithmetic GMRES terminates in at most $n$ steps — the space is
  everything.)
- For $m = 5, 10, 15, \dots$: the residual norm is **monotonically
  non-increasing** in $m$. This is forced by the math — $\mathcal{K}_5
  \subset \mathcal{K}_{10} \subset \cdots$, and the minimum over a larger
  set cannot be worse. If your numbers ever increase, the bug is almost
  always an index error in $\bar{H}$ or a forgotten $\beta$.

You now have a *correct* GMRES. Two defects remain: $m$ must be guessed in
advance, and you can't see the residual until the very end. Step 4 fixes both.

---

## Step 4 — Solving the small problem incrementally: Givens rotations

We want, at *every* Arnoldi step $j$, the value of the minimal residual
$\min_y \|\beta e_1 - \bar{H}_j y\|$ — **without** solving anything or
forming $x$ — so the loop can stop the moment it drops below tolerance.

The tool is QR factorization built **one column at a time**. What makes this
cheap is the Hessenberg structure: column $j$ has only *one* entry below the
diagonal, $h_{j+1,j}$, so only one entry needs to be eliminated per step.

In a **QR factorization**, a matrix is written as $Q R$, where $Q$ has
orthonormal columns and $R$ is upper triangular. Multiplication by $Q^\top$
preserves lengths and turns the least-squares problem into one involving
$R$. An upper-triangular system is easy to solve from its last equation
upward; this is back-substitution.

### Why not solve the least-squares problem from scratch each time?

After iteration 1 we could solve a $2\times1$ least-squares problem; after
iteration 2, a $3\times2$ problem; and so on. Repeating a general solver
would redo nearly all earlier work. A QR factorization transforms the small
matrix into an upper-triangular matrix, which is easy to solve. Givens
rotations update that factorization using only the new column.

A rotation is used rather than ordinary row elimination because it is
orthogonal. Orthogonal transformations preserve Euclidean length, so they
change the appearance of the least-squares problem without changing the
quantity being minimized.

**Givens rotation.** A $2 \times 2$ rotation that zeroes the second
component of a pair:

$$
\begin{pmatrix} c & s \\ -s & c \end{pmatrix}
\begin{pmatrix} a \\ b \end{pmatrix}
=
\begin{pmatrix} \rho \\ 0 \end{pmatrix},
\qquad
\rho = \sqrt{a^2 + b^2}, \quad c = \frac{a}{\rho}, \quad s = \frac{b}{\rho}.
$$

Embedded in the identity matrix at rows $(j, j{+}1)$, call it $\Omega_j$.
Rotations are orthogonal, so they change neither norms nor the minimizer.

If $a=b=0$, take $c=1$ and $s=0$ to avoid dividing by zero. In code, use a
stable hypotenuse routine such as `hypot(a, b)` for $\rho$ rather than
forming `sqrt(a*a + b*b)` when overflow or underflow is possible.

**Incremental QR.** Maintain the rotated system as columns arrive. When
Arnoldi produces column $j$ of $\bar{H}$ (entries $h_{1j}, \dots, h_{j+1,j}$):

1. Apply the **previous** rotations $\Omega_1, \dots, \Omega_{j-1}$ to the
   new column (in order — each mixes two adjacent entries).
2. The column now has one stray subdiagonal entry. Build a **new** rotation
   $\Omega_j$ from the pair $(\tilde h_{jj},\, h_{j+1,j})$ to kill it.
3. Apply $\Omega_j$ to the right-hand side vector $g$ (initialized as
   $g = \beta e_1$). Only entries $j$ and $j{+}1$ of $g$ change:
   $$ g_{j+1} \leftarrow -s\, g_j, \qquad g_j \leftarrow c\, g_j . $$

After $j$ steps the transformed problem reads
$$
\min_y \left\| \begin{pmatrix} R_j \\ 0 \end{pmatrix} y - \begin{pmatrix} g_{1:j} \\ g_{j+1} \end{pmatrix} \right\|
$$
with $R_j$ upper triangular $j \times j$. The first block can be matched
exactly; the last row can't be touched by any $y$. Therefore:

$$ \boxed{\; \min_y \|\beta e_1 - \bar{H}_j y\| = |g_{j+1}| \;} $$

**The current residual norm is a single scalar you already hold**, updated by
one multiplication per iteration ($|g_{j+1}| = |s_j| \cdot |g_j|$). This is
the elegance of GMRES: convergence monitoring is free.

The rotations change the small right-hand side $g$, not the large vector
$b$. Initially $g=\beta e_1$. After all current rotations, its last component
is the part that the triangular system cannot fit. That is why
$|g_{j+1}|$ equals the GMRES residual norm even though the large vector
$r_j=b-Ax_j$ has not been formed yet.

When you finally want $x$: solve the triangular system $R_j\, y = g_{1:j}$ by
**back-substitution**,

$$ y_i = \frac{1}{R_{ii}} \Big( g_i - \sum_{k=i+1}^{j} R_{ik}\, y_k \Big),
   \qquad i = j, j{-}1, \dots, 1, $$

then $x = x_0 + V_j y$. Write the back-substitution yourself — it is ten
lines and worth understanding.

**Implement.** (a) `givens(a, b)` → $(c, s)$; (b) the per-column update
(apply old rotations, create the new one, rotate $g$); (c) back-substitution.

**Check.** Reuse $\bar{H}$ and $\beta$ from a Step-2 run. For every
$j = 1, \dots, m$, compare against a black-box least-squares solve of the
truncated problem:

- your $|g_{j+1}|$ $\;=\;$ $\|\beta e_1 - \bar{H}_j\, y_j^{\text{ref}}\|$ to
  $\sim 10^{-13}$,
- your back-substituted $y$ $\;=\;$ $y_j^{\text{ref}}$.

---

## Step 5 — The complete algorithm

Interleave Steps 2 and 4 in one loop; form $x$ once, at the very end.

At this point, each ingredient has one specific responsibility:

| Ingredient | Why GMRES needs it |
|---|---|
| Residual $r_0$ | Measures the current failure and starts the search |
| Krylov space | Supplies increasingly rich correction directions using only $Av$ |
| Arnoldi | Produces a stable orthonormal basis for those directions |
| $\bar H$ | Represents the action of the large $A$ inside the small space |
| Least squares | Selects the correction with minimum residual |
| Givens rotations | Update that minimization and its residual cheaply |
| Back-substitution | Recovers the final coefficients $y$ |
| $x=x_0+Vy$ | Converts the small coefficients back into the full solution |

**Algorithm GMRES$(A, b, x_0, \varepsilon)$.**

$$ r_0 = b - Ax_0, \quad \beta = \|r_0\|, \quad v_1 = r_0/\beta, \quad g = \beta e_1 $$

For $j = 1, 2, 3, \dots$:

1. Arnoldi step: $w = A v_j$; MGS against $v_1..v_j$ filling
   $h_{1j}..h_{jj}$; $h_{j+1,j} = \|w\|$; $v_{j+1} = w / h_{j+1,j}$.
2. Rotate column $j$ with $\Omega_1..\Omega_{j-1}$; form $\Omega_j$;
   update $g$.
3. If $|g_{j+1}| / \beta \le \varepsilon$ (or breakdown occurred): break.

Then $y = R^{-1} g_{1:j}$ (back-substitution), $\;x = x_0 + V_j y$.

Also return the history $\{|g_{2}|, |g_{3}|, \dots\}$ — the residual curve.

Notice that there are two kinds of quantities:

- **Large objects**, whose size depends on $n$: the basis vectors $v_j$,
  $x$, $r$, and matrix-vector products $Av_j$.
- **Small objects**, whose size depends on the iteration count: $\bar H$,
  $R$, $g$, the rotations, and $y$.

The algorithm works because expensive reasoning about the large system is
transferred to the small objects. The unavoidable costs are applying $A$ and
storing/orthogonalizing the Krylov basis.

**Check.**

1. *Honesty:* recompute $\|b - Ax\|/\|r_0\|$ from scratch at the end. It must
   match the incremental $|g_{j+1}|/\beta$. If the incremental value claims
   convergence but the true residual is orders of magnitude larger, the basis
   $V$ lost orthogonality (large $m$, revisit Step 2).
2. *Monotonicity:* the history never increases.
3. *One-step convergence:* if $r_0$ is an eigenvector of $A$, GMRES converges
   in exactly 1 iteration. (Why? $\mathcal{K}_1$ is already invariant.)

---

## Step 6 — Restarts: GMRES(m)

Full GMRES has a growing cost: iteration $j$ stores $j{+}1$ basis vectors
($O(nj)$ memory) and does $j$ inner products ($O(nj)$ work — the whole solve
is $O(nm^2)$ on top of the $m$ products with $A$). For large problems this
is unaffordable.

**GMRES(m), the restarted variant:** run at most $m$ inner iterations, form
$x$, then throw away $V$ and $\bar H$ and start fresh with $x_0 \leftarrow x$
(so $r_0$ is recomputed). Outer loop until converged.

$$
\texttt{repeat: } x \leftarrow \text{GMRES}(A, b, x,\ \text{at most } m \text{ steps})
\ \texttt{ until } \|b-Ax\| \le \varepsilon \|r_0\|
$$

**What is lost.** Full GMRES minimizes over an ever-growing space — that is
what guarantees monotone progress. After a restart, the accumulated subspace
is gone; the method can **stagnate** (repeat nearly the same subspace each
cycle and stop progressing). Small $m$ ⇒ cheap cycles but risk of stagnation;
large $m$ ⇒ behaves like full GMRES. There is no universal best $m$; 20–50
is a common range.

**Check / experiment.** On one problem, compare total iteration counts for
$m = 5, 20, 50$, and against full GMRES. Observe: residual still never
increases (each cycle starts from the previous $x$), but small $m$ may crawl
or flatline where full GMRES sails.

---

## Step 7 (optional) — Preconditioning

Convergence speed is governed by the spectrum of $A$: clustered eigenvalues
away from the origin ⇒ fast; spread-out or near-zero eigenvalues ⇒ slow.
(Reason: GMRES minimizes $\|p(A) r_0\|$ over degree-$m$ polynomials with
$p(0) = 1$; a polynomial can be small on a tight cluster but not on a wide
spread that hugs $0$.)

An **eigenvector** is a nonzero direction $q$ for which applying $A$ changes
only its length (and possibly sign or complex phase):

$$Aq=\lambda q.$$

The scalar $\lambda$ is its **eigenvalue**, and the collection of
eigenvalues is the **spectrum**. The polynomial interpretation follows from
$p(A)q=p(\lambda)q$: a polynomial that is small at relevant eigenvalues
shrinks the corresponding residual components. For non-normal matrices,
eigenvalues alone do not tell the whole convergence story, but they provide
useful first intuition.

**Preconditioning** replaces the system by an equivalent one with a better
spectrum. With $M \approx A$ that is cheap to invert, solve

$$ M^{-1} A\, x = M^{-1} b \qquad \text{(left preconditioning).} $$

In the algorithm, this changes exactly one thing: every product $Av$ is
followed by a solve with $M$ (and $r_0$ becomes $M^{-1}(b - Ax_0)$). The
Krylov space is now built for $M^{-1}A$, whose eigenvalues cluster near 1
if $M$ is any good.

**Simplest choice — Jacobi:** $M = \operatorname{diag}(A)$, so "solving with
$M$" is elementwise division by the diagonal. Two lines of change.

**Check.** Iteration count with vs. without Jacobi on the same problem and
tolerance. Then read about ILU(0) for the real thing.

---

## A complete $2\times2$ example by hand

Consider the non-symmetric system

$$
\begin{pmatrix}2&1\\0&1\end{pmatrix}
\begin{pmatrix}x_1\\x_2\end{pmatrix}
=
\begin{pmatrix}1\\1\end{pmatrix},
\qquad x_0=\begin{pmatrix}0\\0\end{pmatrix}.
$$

The exact answer is $(0,1)^\top$, but pretend that we do not know it.

### Initial residual

$$
r_0=b-Ax_0=\begin{pmatrix}1\\1\end{pmatrix},
\qquad
\beta=\|r_0\|_2=\sqrt2,
\qquad
v_1=\frac1{\sqrt2}\begin{pmatrix}1\\1\end{pmatrix}.
$$

At the first iteration, GMRES is allowed to make a correction only along
$v_1$. Its candidate solutions have the form $x=x_0+v_1y$.

### First Arnoldi step

Apply $A$:

$$
w=Av_1
=\frac1{\sqrt2}\begin{pmatrix}3\\1\end{pmatrix}.
$$

Measure and remove its component along $v_1$:

$$
h_{11}=v_1^\top w=2,
\qquad
w\leftarrow w-h_{11}v_1
=\frac1{\sqrt2}\begin{pmatrix}1\\-1\end{pmatrix}.
$$

The remainder already has length one, so

$$
h_{21}=1,
\qquad
v_2=\frac1{\sqrt2}\begin{pmatrix}1\\-1\end{pmatrix},
\qquad
\bar H_1=\begin{pmatrix}2\\1\end{pmatrix}.
$$

Notice that $v_1^\top v_2=0$: Arnoldi separated the part of $Av_1$ that was
old information from the perpendicular part that was new information.

### First minimum-residual approximation

The small least-squares problem is

$$
\min_y
\left\|
\begin{pmatrix}\sqrt2\\0\end{pmatrix}
-
\begin{pmatrix}2\\1\end{pmatrix}y
\right\|_2.
$$

Its minimizer is $y=2\sqrt2/5$. Therefore

$$
x_1=v_1y
=\begin{pmatrix}2/5\\2/5\end{pmatrix}.
$$

Check the large residual:

$$
r_1=b-Ax_1
=\begin{pmatrix}-1/5\\3/5\end{pmatrix},
\qquad
\|r_1\|_2=\frac{\sqrt{10}}5<\sqrt2=\|r_0\|_2.
$$

The first iteration improved the guess but did not solve the system.

### Second Arnoldi step and exact solution

Now

$$
Av_2=\frac1{\sqrt2}\begin{pmatrix}1\\-1\end{pmatrix}=v_2.
$$

It has no component along $v_1$ and is entirely along $v_2$. After Arnoldi
subtracts the old components, the remainder is zero. This is a lucky
breakdown: the Krylov space has stopped growing because it is already
invariant under $A$.

The small matrix is now

$$
\bar H_2=
\begin{pmatrix}
2&0\\
1&1\\
0&0
\end{pmatrix}.
$$

The small system is solved exactly by

$$
y=
\begin{pmatrix}\sqrt2/2\\-\sqrt2/2\end{pmatrix}.
$$

Mapping these coordinates back to the original space gives

$$
x_2=V_2y
=v_1\frac{\sqrt2}{2}-v_2\frac{\sqrt2}{2}
=\begin{pmatrix}0\\1\end{pmatrix}.
$$

Finally, $Ax_2=b$, so the residual is zero. This tiny example contains the
whole method: residual, Krylov directions, Arnoldi orthogonalization, the
small Hessenberg problem, minimum-residual selection, and reconstruction of
the solution.

---

## Glossary of symbols and terms

| Term | Meaning |
|---|---|
| $x_*$ | The exact but normally unknown solution |
| $x_0$ | The initial guess |
| $x_m$ | GMRES approximation after $m$ iterations |
| $e_m=x_*-x_m$ | Error in the approximation; normally unknown |
| $r_m=b-Ax_m$ | Residual; computable measure of equation failure |
| $\beta=\|r_0\|_2$ | Length of the initial residual |
| $\mathcal K_m(A,r_0)$ | Krylov search space after $m$ directions |
| $v_j$ | The $j$th orthonormal Arnoldi basis vector |
| $V_m$ | Matrix whose columns are $v_1,\ldots,v_m$ |
| $h_{ij}$ | Projection/normalization coefficient from Arnoldi |
| $\bar H_m$ | Small upper-Hessenberg matrix in the Arnoldi relation |
| $y_m$ | Coordinates of the chosen correction in the basis $V_m$ |
| $e_1$ | First coordinate vector $(1,0,\ldots,0)^\top$; not the solution error |
| Inner product $u^\top v$ | Measures alignment of two real vectors |
| Orthogonal | Inner product is zero; directions are perpendicular |
| Orthonormal | Orthogonal vectors, each of length one |
| Projection | The component of one vector along another |
| Least squares | Choosing unknowns to minimize a residual norm |
| Upper Hessenberg | Matrix with zeros below the first subdiagonal |
| Breakdown | Arnoldi finds no new direction; for nonsingular $A$ this is lucky termination |
| Restart | Discard the current basis after a fixed number of iterations and continue from the new approximation |
| Preconditioner | Cheap approximate inverse used to make convergence faster |

---

## Debugging checklist

- **$\bar H$ indexing.** $h_{ij} = v_i^{\top} A v_j$, shape
  $(m{+}1) \times m$; the entry $h_{j+1,j}$ is the norm *after*
  orthogonalization. Most GMRES bugs are an off-by-one here.
- **Forgotten $\beta$.** The right-hand side of the small problem is
  $\beta e_1$, not $e_1$.
- **MGS, not CGS.** Coefficients must be computed against the *updated* $w$.
- **The residual cannot increase in exact arithmetic.** A visible increase
  usually indicates a bug. Tiny changes at roundoff level can occur in
  floating-point arithmetic.
- **Rotation order matters.** Old rotations are applied to a new column
  top-down, in the order they were created, *before* the new rotation is
  formed.
- **Breakdown ≠ failure.** $h_{j+1,j} = 0$ means the exact solution is in the
  current subspace: solve and return.

## References

- Saad & Schultz, *GMRES: a generalized minimal residual algorithm for
  solving nonsymmetric linear systems*, SIAM J. Sci. Stat. Comput., 1986 —
  the original paper, very readable.
- Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., ch. 6 —
  the standard reference; the algorithm above is its Algorithm 6.9.
- Trefethen & Bau, *Numerical Linear Algebra*, lectures 33–35 — the best
  intuition for Arnoldi and GMRES convergence.
