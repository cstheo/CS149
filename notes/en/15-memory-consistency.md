# Memory Consistency: SC, TSO/PSO/Weak Models, Fences & SC-for-DRF

**CS149 Fall 2025 · Part IV (Coherence, Consistency & Synchronization)** · [中文版](../zh/15-memory-consistency.md)  
[Recording: 2023 L12](https://www.youtube.com/watch?v=nFXWmo9MFiY) · [Lecture slides](../../slices/15_consistency.pdf) · [Course page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/sync_consistency/)

Review first: [Cache coherence](14-cache-coherence.md).

> **Main idea:** **Coherence** governs single-address replication across caches, whereas **memory consistency** governs **cross-address operation ordering** across threads; modern CPUs relax **Sequential Consistency (SC)** via write buffers and out-of-order execution (`TSO`, `PSO`, `WO/RC`), restored on demand by **hardware fences** and the **SC-for-DRF** language contract.

## Coherence vs. consistency & Sequential Consistency (SC)

Coherence and consistency are **completely orthogonal**: coherence arises from *replicating* one address across caches, whereas consistency arises from *reordering* operations to **different** addresses `X` and `Y` inside write buffers, out-of-order pipelines, and optimizing compilers—consistency issues exist even on a machine with **zero caches**.

Between any two memory operations in one thread's program order, there are four ordering constraints: `WX → RY` (write before later read), `WX → WY` (write before write), `RX → RY` (read before read), and `RX → WY` (read before write).

### Sequential Consistency (Lamport 1979)

A multiprocessor is **Sequentially Consistent (SC)** if every execution produces the same outcome as some single global interleaving of all threads' operations that respects each thread's program order (**switch metaphor:** a conceptual switch repeatedly selects one core, executes its next instruction to completion against one global memory, and picks again). SC preserves **all four** orderings.

**Canonical SC litmus test (initial `A = B = 0`):**
```c
// Core 0:                // Core 1:
(1) A = 1;                (3) B = 1;
(2) print B;  // r1       (4) print A;  // r2
```
- **Why `r1 = 0, r2 = 0` is impossible under SC:** Printing `B = 0` requires `(2)` before `(3)` (`2 → 3`); printing `A = 0` requires `(4)` before `(1)` (`4 → 1`). Combined with program order (`1 → 2` and `3 → 4`), this creates a **cycle** `1 → 2 → 3 → 4 → 1`—contradicting any global serial order.

![Lamport's Sequential Consistency (SC) switch metaphor where memory atomically selects one processor at a time and executes its loads and stores in strict program order.](../figures/15-sequential-consistency-switch.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 15, Slide 31).*

## Why hardware relaxes SC: write buffers & the consistency zoo

Under strict SC, a store must stall the entire pipeline for hundreds of cycles waiting for coherence invalidations to complete before the next load can issue. Every real CPU inserts a per-core **write buffer**: stores retire immediately into the local buffer while subsequent loads bypass the buffer to read memory.

In the litmus test above, Core 0 buffers `A = 1` and immediately reads `B = 0` from coherent memory while Core 1 buffers `B = 1` and reads `A = 0`—legally producing **`r1 = 0, r2 = 0`** on every modern x86 CPU!

| Consistency Model | Relaxed Orderings | Preserved Orderings | Representative ISAs & Concrete Failure Mode |
| --- | --- | --- | --- |
| **Sequential Consistency (SC)** | None | `W→R, W→W, R→R, R→W` | Gold-standard intuition; too slow to enforce blindly in HW |
| **TSO (Total Store Ordering)** | **`W→R`** (own write buffer bypass) | `W→W, R→R, R→W` | **x86-64**, SPARC TSO (`r1=r2=0` legal; flag handoff safe) |
| **Processor Consistency (PC)** | `W→R` + non-atomic store visibility | `W→W, R→R, R→W` | Slightly weaker than TSO (remote cores may observe writes early) |
| **PSO (Partial Store Ordering)** | `W→R`, **`W→W`** | `R→R, R→W` | Write buffer hit overtakes miss $\implies$ **flag handoff breaks!** |
| **Weak Ordering (WO) / Release (RC)** | **All four** (`W→R, W→W, R→R, R→W`) | Only across explicit sync/fences | **ARM, POWER** (unrestricted OoO & latency hiding) |

**Classic PSO / ARM flag-handoff failure:**
```c
// Thread 1 on P1:          // Thread 2 on P2:
A = 1;                      while (flag == 0);
flag = 1;                   print A;    // MAY PRINT 0 under PSO/ARM without fences!
```
If `A = 1` misses in cache while `flag = 1` hits in cache, a non-FIFO write buffer commits `flag = 1` to global memory first; P2 breaks out of the spin and reads stale `A = 0`. *(Similarly, OoO pipelines reorder `R→R` and `R→W` on single-threaded windows, invisible until a race exposes them.)*

![Per-core FIFO write buffers letting subsequent reads bypass pending stores on x86-TSO hardware, allowing r1 = 0 and r2 = 0 in Dekker's pattern despite cache coherence.](../figures/15-write-buffer-tso.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 15, Slide 41).*

## Hardware fences & the SC-for-DRF language contract

- **Memory fences (barriers):** Explicit instructions that drain prior memory operations before later ones proceed—paying ordering latency **only at synchronization boundaries** while ordinary code runs full speed:
  - x86: `lfence` (orders loads), `sfence` (orders stores), `mfence` (orders all loads/stores); atomic RMWs (`lock cmpxchg`) carry implicit full-fence semantics.
  - Modern structured primitives: **store-release** (all prior ops finish before this store becomes visible) paired with **load-acquire** (no subsequent op starts before this load completes).
- **Compiler reordering & Data-Race-Free (DRF) contract:** Even on SC hardware, compilers break naive shared-memory code via register promotion, common-subexpression elimination, and loop hoisting (e.g., hoisting `while (flag == 0);` into an infinite loop). A **conflict** is two concurrent accesses to the same address by different threads (≥1 write); a **data race** is a conflict *not* ordered by synchronization. Modern languages (**C11, C++11, Java 5**) adopt **SC for DRF**:

$$
\boxed{
\text{Program is Data-Race-Free (all conflicts ordered by locks / atomics / fences)}
\;\Longrightarrow\;
\text{Guaranteed SC semantics on TSO / PSO / ARM + optimizing compilers!}
}
$$

## Core insights

- **Coherence ≠ Consistency:** Coherence makes replicated caches behave like a single memory cell per address; consistency constrains how write buffers, OoO pipelines, and compilers reorder accesses across *distinct* addresses.
- **Relaxed models exist to hide coherence latency:** Write buffers (`TSO`) hide store-miss latency behind subsequent loads; `WO/RC` (`ARM`) unlocks full OoO overlapping at the cost of requiring explicit release/acquire barriers on flag handoffs.
- **Never roll your own racy synchronization:** Racy C/C++ programs invoke undefined behavior under compiler optimizations and fail silently when ported from x86 (`TSO`) to ARM (`WO`).
- **Use standard synchronization libraries to stay DRF:** `std::mutex`, `std::atomic` (`memory_order_acquire`/`release`/`seq_cst`), and condition variables emit exact minimal hardware fences per ISA while restoring clean SC reasoning.

*Based on Stanford CS149 Fall 2025 Lecture 15 (`slices/15_consistency.pdf`) and public Stanford Online recording (2023 L12).*
