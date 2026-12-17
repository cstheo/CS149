# Multi-Core Architecture (Part II): Latency/Bandwidth & ISPC SPMD

**CS149 Fall 2025 · Part I (CPU Architecture & Parallel Abstractions)** · [中文版](../zh/03-multicore-bandwidth-and-ispc.md)  
[Recording: 2023 L3](https://www.youtube.com/watch?v=F4bVSyz_jxo) · [Lecture slides](../../slices/03_multicore2-ispc.pdf) · [Course page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/multicore2/) · [Assignment 1](../../asst1/README.md)

Review first: [A modern multi-core processor (Part I)](02-modern-multicore-processor.md).

> **Main idea:** Throughput processors are almost always **memory-bandwidth-bound**—once the memory bus hits 100% utilization, shortening latency or adding threads gives zero speedup—while **ISPC** establishes CS149's central software discipline: strictly separate **abstraction semantics** (SPMD) from **hardware implementation** (SIMD).

## Latency vs. bandwidth & pipelining physics

- **Latency** is the end-to-end time for one item (SF→Stanford 50 km at 100 km/hr = 0.5 hr; one DRAM read = ~250 cycles). **Bandwidth (throughput)** is the rate of completed items per unit time (cars/hr, bytes/sec, instructions/clock).
- **Three orthogonal ways to raise throughput:** (1) go faster (200 km/hr halves latency *and* doubles throughput), (2) add parallel lanes (doubles throughput, latency unchanged), or (3) **pipelining**—overlapping stages of independent items (laundry: wash 45 m + dry 60 m + fold 15 m = 2 hr latency, yet steady-state throughput is set by the **slowest stage**, 1 load / 60 min).
- **Series bottleneck rule:** Connecting a 100 L/s pipe into a 50 L/s pipe caps system throughput at $\min(100, 50) = 50\text{ L/s}$.
- **CPU instruction pipelines:** A core does *not* execute a multiply in 1 clock—its **throughput** is 1 instruction/clock via a deep pipeline (`IF → D → EX → WB`, ~15–20 stages on modern x86), while individual instruction **latency** is multiple clocks (resolved by forwarding and hazard interlocks).

## The bandwidth-bound steady state

Elementwise `C[i] = A[i] * B[i]` moves **12 bytes** (2 loads + 1 store) per single FP32 multiply. Even though it is 100% parallel and branch-free:

$$
\boxed{
\text{V100 ALU demand} = 5120 \times 1.6\text{ GHz} \times 12\text{ B} \approx 98\text{ TB/s}
\quad\text{vs.}\quad
\text{HBM2 supply} = 900\text{ GB/s} \;\Longrightarrow\; <1\%\text{ ALU util}
}
$$

An 8-core Xeon E5v4 (76 GB/s) reaches ~3% ALU efficiency. Paradoxically, the GPU still beats the CPU by ~10×—not because it uses its ALUs well, but purely because its HBM2 bandwidth is ~12× wider.

### Cycle-by-cycle steady-state diagnosis

Consider a thread looping on `X = load 64B; Y = X + X; Z = X + Y` (2 math ops per 64-byte load) on a core executing 1 math op/clock with an 8 B/clock memory bus (8 clocks per 64-byte load) and up to 3 outstanding loads:
- Once the 3 outstanding load slots fill, the memory bus runs at **100% utilization**, delivering one 64-byte block every 8 cycles.
- The core executes 2 math ops in 2 cycles and **stalls for 6 cycles (25% ALU utilization)**.
- **Critical proof:** Making DRAM latency shorter or allowing 10 outstanding loads produces **zero speedup**, because the memory bus is already 100% saturated. The *only* ways out are: (1) wider memory bandwidth (e.g., HBM), (2) **temporal reuse** (caches/registers), (3) **inter-thread data sharing** (blocking/tiling), or (4) **recomputing** values instead of reloading them.

![Bandwidth-bound steady-state execution timeline where 100-percent saturated memory transfers leave the core stalled in the red intervals regardless of latency.](../figures/03-bandwidth-bound-execution.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 3, Slide 20).*

## Abstraction vs. implementation: ISPC (SPMD → SIMD)

Conflating **semantics** (*what mathematical result a program defines*) with **implementation** (*in what order and on which threads/SIMD lanes hardware runs it*) is the #1 source of parallel-programming bugs. **ISPC** (Intel SPMD Program Compiler, Matt Pharr et al.) illustrates this boundary cleanly:

- **Abstraction (SPMD — Single Program, Multiple Data):** Calling an `export` ISPC function spawns a **gang** of `programCount` concurrent logical instances, each with its own `programIndex` (`0..programCount-1`) and private copies of default **`varying`** variables; **`uniform`** variables hold a single value shared across the gang (an optimization hint allowing scalar registers and unmasked ops, not required for correctness).
- **Implementation (SIMD):** The compiler lowers the gang onto **one CPU thread** using hardware SIMD instructions (e.g., 8-wide AVX2 or 4-wide NEON) and masked execution for divergent branches. Multi-core parallelism uses a separate **`launch[N] task`** construct over a worker pool.

### Same semantics, opposite hardware cost: interleaved vs. blocked

| Assignment Pattern | ISPC Loop Indexing | Hardware Memory Instruction | Performance |
| --- | --- | --- | --- |
| **Interleaved (contiguous across lanes)** | `for (uniform int i=0; i<N; i+=programCount) { int idx = i + programIndex; ... }` | **1 packed vector load** (`vmovaps` / `_mm256_load_ps`) | **Fast** (full cache-line spatial locality) |
| **Blocked (contiguous per lane)** | `uniform int c = N/programCount; int idx = programIndex*c + i;` | **8-way strided gather** (`vgatherdps` / `_mm256_i32gather_ps`) | **Slow** (scattered addresses across lanes) |

![Side-by-side comparison of ISPC gang schedules: interleaved assignment lowers to contiguous packed vector loads (vmovaps), whereas blocked assignment requires slower strided gather instructions (vgatherdps).](../figures/03-ispc-interleaved-vs-blocked.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 3, Slides 39–40).*

### Declarative `foreach`, cross-lane primitives & design tension

Writing `foreach (i = 0 ... N) { result[i] = sinx(x[i]); }` declares an independent iteration space for the **entire gang**, freeing the compiler to pick among four valid implementations (single-lane serial, **static interleaved** [ISPC default], blocked, or dynamic atomic work counter).

Because `varying` values hold one value per lane, returning a `varying float` or adding `x[i]` into a `uniform float` is a compile-time type error. Lanes communicate **only** through explicit cross-instance primitives (`reduce_add`, `reduce_min`, `broadcast`, `rotate`, `shift`):

```c
// Idiomatic reduction: per-lane partial sum + horizontal cross-lane reduce_add
export uniform float sum_array(uniform int N, uniform float* x) {
    float partial = 0.0f;            // varying: one slot per SIMD lane
    foreach (i = 0 ... N) partial += x[i];
    return reduce_add(partial);      // collapses gang → uniform scalar
}

// 3-step tree product for programCount == 8 using cross-lane shift()
float v = x[programIndex];
if (programIndex % 2 == 0) v *= shift(v, 1);
if (programIndex % 4 == 0) v *= shift(v, 2);
if (programIndex == 0)     *result = v * shift(v, 4);
```

- **ISPC's leaky abstraction:** Exposing `programIndex`/`programCount` unlocks expert cooperative patterns (like `vec8product`), but also lets you write programs that silently break if `programCount` changes or have undefined write races (`y[i-1] = x[i]` colliding across gang lanes). Higher-level collection languages (NumPy, PyTorch, JAX) hide lane IDs altogether.

## Core insights

- **Arithmetic is cheap; feeding the ALUs is the real challenge:** Low-intensity streaming kernels leave >95% of GPU/CPU ALUs idle; high performance requires maximizing useful math per off-chip byte.
- **Never confuse latency bottlenecks with bandwidth bottlenecks:** Latency hiding (more warps, prefetching, OoO) works *only* when memory bandwidth has headroom; once the bus hits 100%, you must cut bytes moved.
- **Keep semantics and schedule strictly separate in your head:** Interleaved vs. blocked ISPC compute identical answers, yet one lowers to a single aligned vector load while the other triggers expensive gathers.
- **Cross-lane communication is explicit and structured:** Hardware SIMD lanes cannot share arbitrary stack variables; reductions (`reduce_add`) and shuffles (`shift`/`rotate`) are the architectural seam.

*Based on Stanford CS149 Fall 2025 Lecture 3 (`slices/03_multicore2-ispc.pdf`) and public Stanford Online recording (2023 L3).*
