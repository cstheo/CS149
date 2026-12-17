# Performance Optimization II: Locality, Communication & Contention

**CS149 Fall 2025 · Part II (Parallel Performance Optimization)** · [中文版](../zh/06-locality-communication-and-contention.md)  
[Recording: 2023 L6](https://www.youtube.com/watch?v=Mhdny2JNhmc) · [Lecture slides](../../slices/06_progperf2.pdf) · [Course page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/perfopt2/) · [Assignment 2](../../asst2/README.md)

Review first: [Perf optimization I: work distribution & scheduling](05-work-distribution-and-scheduling.md).

> **Main idea:** Communication is a single unified phenomenon across the entire **extended memory hierarchy**—from L1 cache to multi-socket NUMA and InfiniBand clusters—and achieving peak parallel performance requires raising **arithmetic intensity** (2D tiling, cache blocking, loop fusion), eliminating **artifactual transfers**, hiding latency with **non-blocking asynchrony**, and diagnosing true bottlenecks via **Roofline** and **high-watermark** experiments.

## Shared address space interconnects, NUMA & message passing

### Under the hood of shared memory

- **Ring interconnect (Intel Kaby Lake):** 4 cores + GPU + 4×2 MB L3 slices + system agent tied by four rings (request, snoop, ack, 32-byte data). Peak core→L3 bandwidth (~435 GB/s @ 3.4 GHz) is achieved only when each core hits its **local L3 slice**; even a single socket exhibits mild **NUMA** because far L3 slices sit multiple ring hops away.
- **Crossbar (Sun Niagara 2):** All-to-all direct wiring between cores and L2 banks eliminates hop contention, but the crossbar alone consumes ~1 full core's die area and scales quadratically with core count.
- **Multi-socket NUMA:** Each socket owns local memory controllers and DRAM; remote-socket accesses traverse inter-socket links (QPI/UPI) at dramatically higher latency and lower bandwidth.

![Multi-socket NUMA shared-memory architecture where local and remote memory controllers sit across an inter-socket interconnect, creating non-uniform access latency and bandwidth.](../figures/06-numa-architecture.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 6, Slide 8).*

### Explicit message passing (`send` / `recv`) & avoiding deadlock

In clusters without hardware shared memory, each rank holds a **private address space** and exchanges boundary **ghost rows** explicitly (`send(buf, bytes, dst, tag)` / `recv(buf, bytes, src, tag)`). Synchronization rides on the same messages (reductions, flags, barriers).

- **Synchronous deadlock pitfall:** A blocking `send` waits for a matching `recv`. If every rank calls `send` before `recv`, the entire cluster deadlocks. Fix 1 (blocking): **break symmetry**—even ranks `sendDown/recvDown/sendUp/recvUp`, odd ranks `recvUp/sendUp/recvDown/sendDown` (a staircase schedule that still serializes communication).
- **Fix 2 (non-blocking asynchrony):** `isend`/`irecv` return a handle immediately (buffer must remain untouched until `checksend`/`wait`). The rank starts exchanging boundary ghost rows asynchronously while **computing interior grid rows in parallel**—overlapping communication latency with useful work.

## Inherent vs. artifactual communication & locality optimization

Think of every memory access as stepping outward through one generalized hierarchy: `registers → local L1 → local L2 → sibling L2 → shared L3 → local DRAM → remote DRAM (1 hop) → remote node (N hops)`.

1. **Inherent communication (set by assignment geometry):** On an $N\times N$ grid across $P$ processors:
   - **1D interleaved stripes:** Every row neighbors a different processor $\implies \text{AI} \propto N/P$ (poor).
   - **1D contiguous row bands:** Compute $N^2/P$, ghost rows $2N \implies \text{AI} \propto N/P$.
   - **2D square tiles ($\sqrt{P}\times\sqrt{P}$):** Compute $N^2/P$, 4 boundary strips $4N/\sqrt{P} \implies$ **$\text{AI} \propto N/\sqrt{P}$** ($O(\sqrt{P})$ asymptotic win!).
2. **Artifactual communication (imposed by cache hardware):**
   - **Cache-line granularity:** Reading one 4-byte float fetches a 64-byte line ($16\times$ traffic inflation if strided).
   - **Write-allocate:** Overwriting a full cache line first *reads* the old line from memory, then writes it back ($2\times$ traffic).
   - **Capacity misses (worked stencil trace):** On a row-major sweep with 4-element lines and a 24-element (6-line) cache, row $r$ evicts row $r-1$ before row $r+1$ starts, forcing **3 cache-line loads per 4 outputs**. **Loop tiling (blocking)** into cache-sized $B\times B$ tiles reuses rows while hot, dropping traffic to **2 loads per 6 outputs** (**$2.25\times$** bandwidth cut).
3. **Loop fusion:** Computing `E = D + (A + B) * C` as three array-library calls (`add → mul → add`) round-trips `tmp1` and `tmp2` through DRAM ($\text{AI} = 1/3$ op/word). Fusing into one loop (`E[i] = D[i] + (A[i]+B[i])*C[i]`) lifts intensity to **$\text{AI} = 3/5$**—the core motivation behind `torch.compile`, JAX, and Halide.
4. **Co-location & contention avoidance:** Schedule sharing threads on the same core/NUMA node so "communication" stays in L1/L2. Avoid hotspots (Kayvon's office-hours queueing parable) via **tree reductions** ($O(\log P)$ depth vs. $O(P)$ flat) and **distributed work-stealing deques**.

![2D blocked grid partitioning across P processors achieving N-over-sqrt(P) arithmetic intensity and sub-linear communication scaling compared to 1D row stripes.](../figures/06-inherent-comm-2d-blocking.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 6, Slide 34).*

## Performance diagnosis: Roofline, high-watermarks & scaling traps

$$
\boxed{
\text{Attainable Throughput (FLOP/s)} = \min\!\Big(\text{Peak Compute},\;\; \text{Peak Memory BW} \times \text{Arithmetic Intensity}\Big)
}
$$

- **Structured workflow (measure before guessing):**
  1. Build the simplest parallel version first; profile with hardware counters (**Intel PCM, VTune, PAPI**—never OS `% CPU`).
  2. Run **four high-watermark probes** to bound each bottleneck:
     - *Add non-memory math:* time grows linearly $\implies$ **compute-bound**.
     - *Delete math, keep loads:* time barely drops $\implies$ **bandwidth-bound**.
     - *Redirect all loads to `A[0]`:* measures ceiling gain of locality optimizations.
     - *Remove locks/atomics:* measures ceiling gain of synchronization optimizations.
  3. Plot your kernel on a **Roofline** with both scalar and SIMD compute ceilings (and L2/L3/DRAM bandwidth slopes) to see exactly which hardware wall limits you.
- **Fixed-problem-size (strong) scaling pitfalls (SGI Origin 2000 study):** Always normalize speedup against the *best sequential algorithm*. A problem **too small** ($258\times 258$ on 32 cores) shrinks $N/\sqrt{P}$ until communication swamps compute; a problem **too large for 1 core's cache** suddenly fits across $P$ caches, causing misleading **super-linear speedup**. Pair strong scaling with **weak scaling** (scaling problem size with $P$).

![Roofline performance model from Williams et al. plotting attainable GFlops/sec against operational intensity across memory bandwidth slopes and compute ceilings.](../figures/06-roofline-model.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 6, Slide 56).*

## Core insights

- **One locality discipline spans caches, NUMA, and networks:** Every outward tier loses bandwidth and adds latency; blocking, fusion, and co-location work identically whether avoiding L1 misses or InfiniBand hops.
- **Partition geometry sets asymptotic scalability:** Switching from 1D row bands to 2D tiles cuts communication-to-compute growth from $O(P/N)$ to $O(\sqrt{P}/N)$.
- **Modularity conflicts with arithmetic intensity:** Chaining separate array/tensor kernels forces DRAM round-trips for every temporary; fusing producer–consumer loops is essential on bandwidth-limited machines.
- **Diagnose before optimizing:** High-watermark tests and Roofline plots take minutes and prevent spending days vectorizing a kernel pinned to the DRAM bandwidth roof.

*Based on Stanford CS149 Fall 2025 Lecture 6 (`slices/06_progperf2.pdf`) and public Stanford Online recording (2023 L6).*
