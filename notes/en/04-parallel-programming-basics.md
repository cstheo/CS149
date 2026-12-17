# Parallelizing Code: Decomposition, Assignment & Orchestration

**CS149 Fall 2025 · Part I (CPU Architecture & Parallel Abstractions)** · [中文版](../zh/04-parallel-programming-basics.md)  
[Recording: 2023 L4](https://www.youtube.com/watch?v=0-ztm8SKq70) · [Lecture slides](../../slices/04_progbasics.pdf) · [Course page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/thoughtprocess/) · [Assignment 1](../../asst1/README.md)

Review first: [Multi-core architecture (Part II) & ISPC](03-multicore-bandwidth-and-ispc.md).

> **Main idea:** Parallelizing any real program follows four structured phases—**Decomposition, Assignment, Orchestration, and Mapping**—under the hard ceiling of **Amdahl's Law**, where unlocking scalable concurrency often demands **changing the algorithm** (Red-Black reordering) and **trading extra memory for fewer synchronization barriers**.

## The four-phase parallelization pipeline & Amdahl's Law

Following Culler, Singh & Gupta, transforming a sequential problem into parallel execution proceeds through four distinct stages (each handled by the programmer, compiler, runtime, or hardware):

| Phase | Core Responsibility | Who Usually Owns It | Primary Goal |
| --- | --- | --- | --- |
| **1. Decomposition** | Break problem into independent subproblems (tasks) | **Programmer** (general auto-parallelization is unsolved) | Expose ample parallelism without serial tails |
| **2. Assignment** | Assign tasks to workers (**static** upfront vs. **dynamic** pool) | Programmer or runtime (e.g., ISPC `foreach`, `launch[N] task`) | Balance load & minimize inter-worker comm |
| **3. Orchestration** | Structure communication, synchronization, data layout & scheduling | Programmer / runtime / compiler | Reduce sync overhead & maximize locality |
| **4. Mapping** | Place workers onto physical cores, SIMD lanes, or GPU SMs | OS scheduler, SIMD compiler, or GPU HW block scheduler | Co-locate sharers or pair complementary threads |

![Four-stage parallel program creation workflow from Culler, Singh, and Gupta: Decomposition, Assignment, Orchestration, and Mapping to hardware resources.](../figures/04-parallelization-workflow.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 4, Slide 30).*

### Amdahl's Law & why reductions must be parallelized

If fraction $S$ of total work is inherently sequential, maximum speedup on $P$ processors is bounded by:

$$
\boxed{
\operatorname{Speedup}(P) \le \frac{1}{S + \frac{1-S}{P}} \xrightarrow{P \to \infty} \frac{1}{S}
}
$$

- **Worked image-processing example ($N\times N$ image):** Step 1 doubles every pixel (fully parallel, cost $N^2$); Step 2 computes the average of all pixels (cost $N^2$). Sequential time = $2N^2$.
  - Parallelize Step 1 only: $T(P) = N^2/P + N^2 \implies \operatorname{Speedup}(P) < 2\times$ regardless of $P$!
  - Parallelize Step 2 via a **tree reduction**: $T(P) = N^2/P + (N^2/P + \log P) \implies$ approaches linear $P\times$ speedup when $N^2 \gg P$.
- **Supercomputer scale:** Even a tiny **$S = 0.1\%$** serial tail caps Oak Ridge Summit (148M ALUs) at **$\le 1000\times$** speedup, leaving >99.9% of the machine idle during that tail.

## Case study: 2D Gauss-Seidel grid solver

Consider an iterative in-place 5-point stencil over an $(N+2)\times(N+2)$ grid until average delta drops below `TOLERANCE`:

```c
for (int i = 1; i <= n; i++)
  for (int j = 1; j <= n; j++) {
    float prev = A[i][j];
    A[i][j] = 0.2f * (A[i][j] + A[i][j-1] + A[i-1][j] + A[i][j+1] + A[i+1][j]);
    diff += fabs(A[i][j] - prev);
  }
```

### Dependency analysis & Red-Black algorithmic reordering

- **Original dependency DAG:** Because `A` is updated in place, cell `(i,j)` reads `(i-1,j)` and `(i,j-1)` from the *current* iteration and `(i+1,j)`, `(i,j+1)` from the *previous* iteration. Only cells along the same **anti-diagonal** ($i+j = d$) are independent—requiring $2n-1$ serial barriers with terrible parallelism (1 cell!) at the corners.
- **Algorithmic breakthrough — Red-Black coloring:** Color the grid like a checkerboard. Every red cell's four neighbors are black, and every black cell's four neighbors are red. Splitting each sweep into **Phase 1: update all red cells in parallel** $\to$ barrier $\to$ **Phase 2: update all black cells in parallel** $\to$ barrier exposes $N^2/2$-way flat parallelism per phase. Domain math guarantees Gauss-Seidel still converges to an equivalent (though not bit-identical) solution.
- **Partition geometry preview:** Block-row assignment exchanges 2 boundary rows per worker; block-column exchanges 2 columns; 2D checkerboard tiles minimize perimeter-to-area ratio (quantified in Lecture 6).

![Communication resulting from blocked versus interleaved row assignment on a 2D red-black PDE grid solver, showing far fewer boundary rows communicated under blocked assignment.](../figures/04-red-black-grid-solver.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 4, Slide 54).*

## Data-parallel vs. shared-address-space (SPMD) orchestration

- **Data-parallel model:** Single logical control thread with `for_all (red cells)` and built-in `reduceAdd(diff, ...)`. Assignment is left to the system, and synchronization is **implicit** at loop boundaries.
- **Shared-address-space SPMD model:** All threads run `solve(A)` sharing `A`, `diff`, `myLock`, and `myBarrier`, slicing contiguous row bands `[myMin, myMax)` via `tid`:

```c
while (!done) {
    float myDiff = 0.f;
    diff = 0.f;
    barrier(myBarrier, P);                 // (1) ensure diff=0 visible before any thread adds
    for (j = myMin; j < myMax; j++)
        for (i : red cells in row j) { /* update A[i][j]; myDiff += fabs(...); */ }
    lock(myLock); diff += myDiff; unlock(myLock);  // reduce locally, combine globally once!
    barrier(myBarrier, P);                 // (2) wait for all threads' contributions to diff
    if (diff / (n * n) < TOLERANCE) done = true;
    barrier(myBarrier, P);                 // (3) prevent fast thread from resetting diff=0 early!
}
```

### Key orchestration refinements

1. **Why `myDiff` + 1 lock per thread?** Locking `diff += ...` inside the inner `(i,j)` loop serializes all $N^2$ updates on one lock. Accumulating locally and combining once per thread per iteration (**reduce locally, combine globally**) eliminates contention.
2. **Why 3 barriers, and how to cut them to 1?** Barriers (1) and (3) exist solely to prevent races on reusing the single scalar `diff` across consecutive iterations. Allocating a rotating **3-slot array `diff[0..2]`** (`idx = iter % 3`) lets threads clear `diff[(idx + 1) % 3] = 0` safely before the single end-of-phase barrier—**trading 8 extra bytes of memory to eliminate 2/3 of global barriers**.

## Core insights

- **Eliminate serial fractions first:** Under Amdahl's Law, unparallelized reductions, initialization, or convergence checks cap large-scale speedups far more severely than inner-loop inefficiencies.
- **Change the algorithm when dependencies fight parallelism:** Red-Black coloring is the canonical lesson—domain-valid reordering unlocks massive concurrency that no compiler schedule on the original loop could find.
- **Reduce locally, combine globally:** Thread-private accumulators paired with a single critical section (or tree reduction) are the universal antidote to shared-reduction contention.
- **Audit every barrier; use rotating buffers to break anti-dependencies:** Barriers are conservative global fences; double/triple buffering eliminates false write-after-read synchronization across loop iterations.

*Based on Stanford CS149 Fall 2025 Lecture 4 (`slices/04_progbasics.pdf`) and public Stanford Online recording (2023 L4).*
