# Performance Optimization I: Work Distribution & Scheduling

**CS149 Fall 2025 · Part II (Parallel Performance Optimization)** · [中文版](../zh/05-work-distribution-and-scheduling.md)  
[Recording: 2023 L5](https://www.youtube.com/watch?v=mmO2Ri_dJkk) · [Lecture slides](../../slices/05_progperf1.pdf) · [Course page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/perfopt1/) · [Assignment 2](../../asst2/README.md)

Review first: [Parallelizing code: thought process](04-parallel-programming-basics.md).

> **Main idea:** Parallel optimization iteratively balances three competing objectives—**even work distribution**, **low communication**, and **low scheduling overhead**—progressing from zero-overhead static partitioning to **distributed per-worker deques with work stealing**, where Cilk's **continuation stealing** and **greedy join** guarantee lock-free local execution and bounded stack memory.

## The three-way trade-off & assignment spectrum

**Tip #1:** Always build the simplest static parallel version first, measure where time goes, and escalate scheduling complexity *only* when load imbalance proves to be the bottleneck. Load imbalance acts like an Amdahl serial tail: if 4 workers share 12 tasks and Worker 4 receives $2\times$ work, ~50% of parallel wall-clock time is spent waiting solely on Worker 4.

| Strategy | Mechanism | Overhead | Ideal Workload |
| --- | --- | --- | --- |
| **Static** | Fixed mapping computed upfront (zero runtime observation) | Near-zero (index math) | Uniform, known-cost, or statistically uniform tasks |
| **Semi-static** | Periodically profile & rebalance; static between rebalances | Amortized across many steps | Slowly drifting particle sims, adaptive meshes |
| **Dynamic (central queue)** | Workers claim next index from shared counter/lock/atomic | Sync contention per claim | Unpredictable costs (primality testing, ray tracing) |
| **Distributed deques + work stealing** | Per-worker lock-free local deque; idle workers steal from random victims | Zero local sync; pay only on steal | Irregular task graphs & recursive divide-and-conquer |

### Granularity, long poles & dependency DAGs

- **Shared-counter granularity dial (primality testing):** Claiming 1 integer per `lock(counter_lock)` maximizes balance but hammers the lock $N$ times. Claiming `GRANULARITY = 10` elements per critical section slashes lock traffic $10\times$ while risking slight end-of-loop imbalance. Rule of thumb: expose **~8× parallel slack** (many more tasks than hardware contexts), while keeping each task much larger than scheduling overhead.
- **Long-pole mitigation:** When 1 of 16 tasks takes $4.5\times$ longer and runs *last*, the other 3 workers idle waiting for it. Two cures: (1) **subdivide** large tasks more finely, or (2) **Longest Processing Time first (LPT)** so short tasks backfill around the long pole.
- **Task dependency graphs:** Modern runtimes (`enqueue_task(bar, foo_handle)`, Assignment 2) track DAG dependencies and release tasks into ready queues only once all parent handles complete.

![Distributed per-worker task queues avoiding single-queue synchronization contention, where idle workers steal work from busy neighbors.](../figures/05-distributed-work-queues.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 5, Slide 20).*

## Fork-join parallelism & deep dive into Cilk Plus

Fork-join expresses recursive divide-and-conquer cleanly using two keywords (`cilk_spawn` *permits*—never mandates—asynchronous child execution; `cilk_sync` waits for all spawns in the current function, with an implicit `cilk_sync` at return):

```cpp
void quick_sort(int* begin, int* end) {
    if (end - begin <= PARALLEL_CUTOFF) {          // sequential leaf cutoff amortizes overhead
        std::sort(begin, end);
    } else {
        int* mid = partition(begin, end);
        cilk_spawn quick_sort(begin, mid);         // 1 spawn (not 2!) avoids redundant overhead
        quick_sort(mid + 1, end);                  // current thread executes second half directly
    }                                              // implicit cilk_sync
}
```

### Runtime architecture: why continuation stealing + greedy join win

Cilk spawns a **fixed worker pool** matching hardware contexts (avoiding `pthread_create` overhead and oversubscription churn), giving each worker a double-ended queue (**deque**):

1. **Child stealing vs. continuation stealing:** Consider `for (int i=0; i<N; i++) cilk_spawn foo(i);`:
   - *Child stealing* (run continuation, push child) queues all $N$ calls breadth-first before running any—causing **$O(N)$ queue blowup** and breaking serial DFS order.
   - **Continuation stealing** (run child `foo(0)` immediately, push continuation `i=1` onto the **tail**): if no thief steals, execution follows **exact serial depth-first order**, `cilk_sync` is a **zero-cost no-op**, and total deque/stack space across $T$ workers is mathematically bounded by **$T\times$ the single-threaded stack**.
2. **Tail local, head steal:** The owner pushes/pops its deque **tail** (newest, smallest, cache-hot subproblem—lock-free in the common case). An idle thief selects a **random victim** and steals from its **head** (oldest, largest continuation—e.g., `quicksort(101..200)` while Worker 0 sorts `0..25`), maximizing work per steal, preserving locality for both threads, and eliminating tail contention.
3. **Implementing `cilk_sync` with greedy join:** Bookkeeping is paid **only when a steal occurs**. On the first steal from a frame, Cilk allocates a descriptor tracking `(spawn, done)` counters (`spawn++` per steal, `done++` per finished stolen branch). Workers **never stall** at `cilk_sync`—they keep stealing other work; whichever worker increments `done == spawn` (often *not* the original caller!) resumes the post-sync continuation `bar()` and frees the descriptor.
4. **Logarithmic fan-out (`recursive_for`):** Under continuation stealing, a flat `for` loop spawns work serially on one thread, starving idle thieves initially. Replacing it with a recursive halving loop (`mid = (start + end)/2; cilk_spawn recursive_for(start, mid); start = mid;`) doubles stealable continuations every level, saturating all workers in **$O(\log N)$ steals**.

![Cilk per-worker double-ended queue (deque) for quicksort: local threads push and pop continuations at the tail while remote thieves steal the largest oldest subproblem from the head.](../figures/05-cilk-work-stealing-deque.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 5, Slide 48).*

## Core insights

- **Pay synchronization only on idle paths:** Distributed deques with random-victim work stealing keep local execution lock-free and incur descriptor/atomic bookkeeping strictly when a worker would otherwise sit idle.
- **Steal large from the head, work small from the tail:** This single deque invariant simultaneously yields coarse steals (low overhead), high cache locality, and minimal head/tail contention.
- **Continuation stealing bounds memory and preserves serial semantics:** Running children depth-first caps memory at $O(T \cdot \text{serial stack})$ and makes uncontended spawns nearly as fast as plain function calls.
- **Fan out parallelism recursively, not from one loop:** Tree-structured splitting exposes $8\times$ parallel slack exponentially faster than flat master-thread spawning.

*Based on Stanford CS149 Fall 2025 Lecture 5 (`slices/05_progperf1.pdf`) and public Stanford Online recording (2023 L5).*
