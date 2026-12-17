# A Modern Multi-Core Processor (Part I): Multi-Core, SIMD & Multi-Threading

**CS149 Fall 2025 · Part I (CPU Architecture & Parallel Abstractions)** · [中文版](../zh/02-modern-multicore-processor.md)  
[Recording: 2023 L2](https://www.youtube.com/watch?v=CKmNpAO5rS4) · [Lecture slides](../../slices/02_basicarch.pdf) · [Course page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/multicore1/) · [Assignment 1](../../asst1/README.md)

Review first: [Why parallelism? Why efficiency?](01-why-parallelism-and-efficiency.md).

> **Main idea:** Modern throughput processors stack three orthogonal microarchitectural mechanisms—**multi-core** (independent instruction streams), **SIMD/SIMT** (one instruction stream driving many ALUs), and **hardware multi-threading** (multiple on-core contexts hiding memory stalls)—which deliver peak speed only when software exposes enough **independent, SIMD-coherent work with parallel slack**.

## Running example & incremental microarchitecture stack

Consider computing `sin(x[i])` across $N$ elements via a Taylor series (`sinx(N, terms, x, y)`). Every loop iteration $i$ is completely independent, yet compiled scalar C emits a single instruction stream executing one element at a time. To scale throughput within a fixed transistor and power budget, architects evolve a simple 1-instruction/clock core along six distinct microarchitectural stages:

### Idea #1 — Multi-core (Thread-Level Parallelism)

Instead of spending all transistors making one core's branch predictor, OoO scheduler, and caches slightly smarter, replicate **multiple simpler cores** on one die. Even if each simpler core runs single-threaded code 25% slower than a giant core, two cores deliver $2 \times 0.75 = 1.5\times$ aggregate throughput—*provided the software explicitly exposes threads*:
- **Explicit threads (`std::thread` / pthreads):** Split `x[0..N)` into halves, spawn a worker for `N/2`, run the other half on main, and `join()`.
- **Data-parallel `forall`:** Declare iteration independence (`forall (int i from 0 to N)`), empowering the compiler to generate *both* multi-core threads and SIMD instructions.
- **Key property:** Each core has its own Fetch/Decode unit and PC, so different cores can follow completely different control-flow paths with **zero divergence penalty**.

### Idea #2 — SIMD & SIMT (Data-Level Parallelism)

Fetching and decoding instructions consumes substantial silicon area and power. **SIMD (Single Instruction, Multiple Data)** amortizes one Fetch/Decode unit across $W$ ALUs operating synchronously on $W$ data lanes:

- **Explicit SIMD (CPUs):** The compiler, parallel language (ISPC), or hand-written intrinsics emit vector instructions operating on wide vector registers:
  - **ARM NEON:** 128-bit ($4\times$ FP32) · **Intel AVX2:** 256-bit ($8\times$ FP32 or $4\times$ FP64) · **Intel AVX-512:** 512-bit ($16\times$ FP32).
  - Rewriting `sinx` with AVX2 intrinsics (`_mm256_load_ps`, `_mm256_mul_ps`, `_mm256_add_ps`, `_mm256_store_ps`) steps `i += 8`, retiring 8 independent elements per vector instruction (`vmovaps`/`vmulps`).
- **Implicit SIMD / SIMT (GPUs):** The compiler emits *scalar* instructions for a single thread; the GPU hardware dynamically groups $W=32$ program instances (**a warp**) that share a PC and issues them across SIMD ALUs in lockstep.
- **Control divergence & lane masking:** When lanes inside one SIMD group/warp evaluate `if (t > 0.0) { A } else { B }` differently (e.g., mask `TTFTFFFF`), the hardware **must serialize both paths**, using an execution mask to disable inactive lanes. In the worst case (1 lane enters an expensive branch while $W-1$ lanes idle), throughput collapses to **$1/W$** ($1/8$ on AVX2, **$1/32$ on a GPU warp**). Hence SIMD requires **instruction-stream coherence** across lanes.

![SIMD execution model showing a single vector instruction stream driving an 8-wide vector ALU over vector registers V0 through V7.](../figures/02-simd-execution.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 2, Slide 100).*

![GPU SIMT execution architecture with eight scalar instruction streams sharing an 8-wide vector ALU, highlighting divergent execution masking ALU lane 6.](../figures/02-gpu-simt-execution.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 2, Slide 107).*

### Idea #3 — Hardware Multi-Threading & SMT (Latency Hiding)

Caches and hardware prefetchers fail on pointer chasing or data-dependent indexing (`y = A[hash(i)]`), stalling a core for hundreds of DRAM cycles. **Hardware multi-threading** stores multiple architectural **execution contexts** (registers + PC) on-core; when one thread stalls on memory, the core switches in 0–1 cycles to a runnable thread—**hiding** memory latency to keep ALUs busy (trading possible single-thread slowdown from cache/context sharing for far higher aggregate throughput):

- **Interleaved (temporal) multi-threading:** Each clock, the core picks *one* runnable thread and issues its instruction(s).
- **Simultaneous Multi-Threading (SMT):** A superscalar core issues instructions from *multiple* runnable threads in the **same clock cycle** (e.g., Intel Hyper-Threading = SMT-2).
- **Exact utilization math:** On a single-issue core running a loop of $T_{\mathrm{math}}$ arithmetic cycles followed by an $L$-cycle load stall, each thread keeps the ALU busy for $T_{\mathrm{math}} / (T_{\mathrm{math}} + L)$ of the time:
  $$
  \boxed{
  \text{Utilization}(k) = \min\!\left(100\%,\; k \cdot \frac{T_{\mathrm{math}}}{T_{\mathrm{math}} + L}\right),
  \qquad
  k_{\mathrm{sat}} = \left\lceil \frac{T_{\mathrm{math}} + L}{T_{\mathrm{math}}} \right\rceil
  }
  $$
  For 3 math cycles + 12-cycle load, 1 thread yields 20% utilization and **5 threads** saturate the core (100%); doubling arithmetic to 6 math cycles drops the saturation point to **3 threads**. **Higher arithmetic-per-load ratio directly reduces the hardware threads required to mask latency.**

![Multi-threaded superscalar SMT core simultaneously issuing instructions from multiple hardware execution contexts across multiple ALUs.](../figures/02-smt-superscalar-core.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 2, Slide 104).*

## Putting it together: real CPU vs. GPU design points & OS mapping

A single chip can combine **all** mechanisms at once (multi-core + superscalar + SIMD + multi-threading). Because on-chip register/SRAM storage is finite, architects trade **few large contexts** (latency-oriented CPUs) against **many tiny contexts** (throughput-oriented GPUs):

| Processor | Cores / SMs | Per-Core Issue & SIMD Width | HW Contexts | Peak Concurrency & Context Budget |
| --- | --- | --- | --- | --- |
| **Intel Kaby Lake (i7-7700K)** | 4 cores | Up to 4 scalar + **3× 8-wide AVX2** / clk (2 MUL + 3 ADD) | 2 / core (SMT-2) | ~400 GFLOP/s; large per-thread caches & OoO windows |
| **NVIDIA V100 GPU** | 80 SMs | 32-lane warps on 16-wide FP32 ALUs (2 clks) + Tensor/FP64 | **64 warps / SM** (2,048 thr) | **163,840** items in flight · 256 KB RF/SM · 16 TFLOP/s @ 250 W |
| **CS149 Reference Chip** | 16 cores | 8-wide SIMD | 4 HW thr / core | Needs **512** independent items (16 × 8 × 4) to saturate |

- **OS thread-to-context mapping thought experiment:** Running 2 software threads on a 2-core × 2-context (SMT-2) CPU, the OS schedules **one thread per physical core**—not both on Core 0—so both cores' Fetch/Decode units and ALUs run in parallel. Running 5 threads on 4 hardware contexts forces OS time-slicing on at least one context, adding context-switch overhead and cache thrashing.

![Intel Skylake and Kaby Lake CPU core combining 2-way SMT execution contexts, superscalar out-of-order issue, and dual 8-wide AVX2 SIMD ALUs.](../figures/02-skylake-core-arch.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 2, Slide 90).*

## Core insights

- **Three orthogonal throughput levers demand software cooperation:** Multi-core exploits thread-level independence, SIMD/SIMT exploits coherent data-level parallelism, and hardware multi-threading hides memory latency—you leave orders of magnitude on the table if you ignore any one of them.
- **SIMD divergence is a quadratic tax on wide GPUs:** An `if/else` that isolates 1 active lane cuts AVX2 to $1/8$ and a GPU warp to $1/32$; group work with similar control paths into the same warp/SIMD gang.
- **Context storage forces a fundamental CPU–GPU split:** Holding 2,048 active threads per SM gives GPUs massive latency hiding at the cost of tiny per-thread register budgets, whereas CPUs invest silicon in single-thread latency (OoO + big caches) with only 2 hardware threads per core.
- **Three rules to fully utilize any modern throughput chip:** (1) expose at least `cores × SIMD width` independent tasks, (2) keep control flow **coherent** within SIMD groups, and (3) expose **more parallel work than ALUs** (parallel slack) so hardware multi-threading can hide stalls.

*Based on Stanford CS149 Fall 2025 Lecture 2 (`slices/02_basicarch.pdf`) and public Stanford Online recording (2023 L2).*
