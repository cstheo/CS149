# Why Parallelism? Why Efficiency?

**CS149 Fall 2025 · Part I (CPU Architecture & Parallel Abstractions)** · [中文版](../zh/01-why-parallelism-and-efficiency.md)  
[Recording: 2023 L1](https://www.youtube.com/watch?v=V1tINV2-9p4) · [Lecture slides](../../slices/01_efficiency.pdf) · [Course page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/efficiency/) · [Assignment 1](../../asst1/README.md)

> **Main idea:** Single-thread CPU scaling ended around 2005 after hitting both the **ILP diminishing-returns ceiling** (~4-wide superscalar) and the **power wall** ($P \propto CV^2f$), forcing all modern systems toward **parallelism + hardware specialization**—where minimizing **data movement** dominates both execution latency and energy.

## Why parallelism is hard: three foundational bottlenecks

A **parallel computer** is a collection of processing elements cooperating to solve a problem fast *and* efficiently. Speedup on $P$ processors is defined as:

$$
\boxed{\operatorname{Speedup}(P) = \frac{T(1)}{T(P)}, \qquad \text{Efficiency}(P) = \frac{\operatorname{Speedup}(P)}{P}}
$$

Three in-class demonstrations reveal why ideal $P\times$ speedup rarely happens automatically:
1. **Communication overhead (partial sums):** Exchanging intermediate values across workers limits speedup; shorter communication paths reduce latency.
2. **Load imbalance (4-processor demo):** Leaving even one worker with excess work forces the others to sit idle at synchronization points.
3. **Communication-to-computation ratio (massively parallel demo):** When communication dominates computation, adding more processors yields little or negative gain.
4. **Fast ≠ efficient:** Achieving a $2\times$ speedup on a 10-core machine is faster than 1 core, yet wastes 80% of the hardware. Efficiency asks *both* the programmer (how much of the machine's capability am I using?) and the hardware architect (which capabilities justify their silicon area and watts?).

## Processor basics, ILP & why the free lunch ended

A basic processor executes a sequential list of instructions using three structures: **Fetch/Decode** (selects and decodes the next instruction), **ALU** (performs arithmetic/logic), and **Execution Context** (registers holding architectural state). Executing `add R0 ← R0, R1` reads registers, computes in the ALU, and writes back—one instruction per clock in the idealized model.

### Instruction-Level Parallelism (ILP) & superscalar limits

Consider computing `a = x*x + y*y + z*z` lowered to 5 instructions:
```asm
1: mul R0, R0, R0   ; x*x  (independent)
2: mul R1, R1, R1   ; y*y  (independent)
3: mul R2, R2, R2   ; z*z  (independent)
4: add R0, R0, R1   ; depends on 1, 2
5: add R3, R0, R2   ; depends on 3, 4 (critical path = 3 steps)
```
The dependency DAG has **ILP = 3** across the three multiplications, followed by two serial additions (**ILP = 1**). A **superscalar out-of-order (OoO)** processor dynamically inspects the instruction window, issues independent instructions to multiple execution units in parallel, and reorders around stalls while preserving **sequential program-order semantics**.
- With 2 execution units, all 5 instructions finish in 3 steps; with 3 execution units, they *still* take 3 steps because the serial additions set the critical path.
- **Diminishing returns (Johnson 1991 / Culler & Singh):** Most exploitable ILP in real programs is already captured by a **~4-wide** superscalar core. Widening issue further consumes disproportionate area and control energy for negligible speedup.

### The power wall & modern heterogeneous landscape

Until ~2005, developers got automatic speedups every ~18 months from frequency scaling + wider ILP (*"The Free Lunch Is Over"*, Herb Sutter 2005). Clock scaling died on the **power wall**:

$$
\boxed{P_{\mathrm{dynamic}} \propto C \cdot V^2 \cdot f \quad (+ P_{\mathrm{static\ leakage}})}
$$

Raising frequency $f$ requires raising supply voltage $V$, and $V^2$ amplifies thermal dissipation until the chip hits its Thermal Design Power (TDP): **phone SoC 0.5–2 W**, **Apple M1 13 W**, **Core i9-10900K 95 W**, **RTX 4090 450 W**. Architects responded by keeping single-core frequency flat and investing Moore's Law transistors in **parallelism and specialization**:

| System Class | Representative Hardware | Architectural Composition |
| --- | --- | --- |
| **Multi-Core CPUs** | Intel Comet Lake i9 / AMD Threadripper 3990X | 10 cores on one die / 64 cores across 4×8-core chiplets |
| **Throughput GPUs** | NVIDIA AD102 (RTX 4090) | 76B transistors, 144 SMs, **18,432** FP32 SIMD lanes |
| **Heterogeneous SoCs** | Apple A15 / M-series | Big + small CPU cores, GPU, Neural Engine (NPU), media/DSP engines |
| **AI & Supercomputers** | Google TPU, AWS Trainium, Cerebras WSE, Frontier | Specialized matrix engines; Frontier: 606K CPU cores + 37,888 GPUs (21 MW) |

*(Assignment 1 preview: exploiting quad-core threads + AVX SIMD + hyper-threading delivers **~32–40×** speedup over `-O3` single-threaded C.)*

![Historical Intel CPU scaling trends showing transistor density continuing to grow while clock frequency and instruction-level parallelism plateau around 2005.](../figures/01-frequency-ilp-wall.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 1, Slide 50).*

## Memory hierarchy, cache mechanics & data-movement energy

Memory is a byte-addressed array (`ld R0 ← mem[R2]`). Because off-chip DRAM takes hundreds of cycles, any instruction depending on an unfinished load **stalls** the core. **Caches** store small, fast on-chip copies of memory at **cache-line** granularity (typically 64 B; LRU replacement assumed in CS149), transparent to correctness yet decisive for speed:

- **Worked cache trace (2 lines × 4 bytes, LRU):**
  - Accessing `0x0, 0x1, 0x2, 0x3, 0x2, 0x1, 0x4, 0x1` suffers only **two cold misses** (`0x0` loads line `[0..3]`, `0x4` loads line `[4..7]`); the remaining accesses hit via **spatial locality** (neighbors in the same line) and **temporal locality** (reusing hot addresses).
  - Streaming `0x0` through `0xF` then re-reading `0x0` triggers a **capacity miss**: the working set (16 B) exceeds cache capacity (8 B), evicting `0x0` before reuse.

| Level / Operation | Typical Size | Latency (Kaby Lake, 4 GHz) | Energy (Dally / Olson ballpark) |
| --- | --- | --- | --- |
| **32-bit Int / FP ALU Op** | — | 1–4 cycles | ~1 pJ (int) / ~20 pJ (FP) |
| **L1 Cache / On-chip SRAM** | ~32 KB / core | ~4 cycles | ~26 pJ (64-bit read, ~1 mm) |
| **L2 / L3 Cache** | ~256 KB / ~20 MB | ~12 / ~38 cycles | tens of pJ |
| **Off-chip DRAM (LPDDR)** | GBs | **~248 cycles** | **~1200 pJ** (64-bit read) |

![Kaby Lake 4 GHz memory access latency hierarchy comparing L1 cache (4 cycles), L2 cache (12 cycles), L3 cache (38 cycles), and best-case DRAM (~248 cycles).](../figures/01-kaby-lake-latency-hierarchy.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 1, Slide 83).*

## Core insights

- **Data movement dominates both latency and energy:** Streaming just $10\text{ GB/s}$ from DRAM consumes ~1.6 W—more than an entire mobile GPU's power budget. Designing for spatial and temporal cache locality is the whole game.
- **Superscalar ILP hit a hard ~4-wide ceiling:** Hardware cannot automatically parallelize sequential programs at scale; software must explicitly expose threads, SIMD vectors, and parallel tasks.
- **Fast is not efficient:** Always measure against both the best sequential implementation and the machine's peak hardware capability (cores × SIMD lanes × memory bandwidth).
- **Three themes govern CS149:** (1) writing scalable parallel programs, (2) understanding how parallel hardware actually executes them, and (3) thinking quantitatively about efficiency from mobile SoCs to AI datacenters.

*Based on Stanford CS149 Fall 2025 Lecture 1 (`slices/01_efficiency.pdf`) and public Stanford Online recording (2023 L1).*
