# Mapping AI to the Datacenter: HBM, DRAM Physics & Multi-Chip Parallelism

**CS149 Fall 2025 · Part III (GPUs, Data-Parallel & AI Accelerators)** · [中文版](../zh/12-ai-datacenter-and-memory-systems.md)  
[Related recording (DRAM): 2023 L19](https://www.youtube.com/watch?v=J7v_ubArrno) · [Lecture slides](../../slices/12_AI_DatacenterMapping.pdf) · [Course page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/aidatacenter/)

Review first: [Programming specialized AI hardware](11-programming-specialized-hardware.md), [Perf optimization II: locality & communication](06-locality-communication-and-contention.md).

> **Main idea:** Scaling AI across a thousand-accelerator datacenter is bounded at the silicon bottom by **DRAM row-buffer physics and 3D-stacked HBM bandwidth**, and at the cluster top by mapping **DP/TP/PP/EP** onto scale-up vs. scale-out interconnects with aggressive **compute–communication overlap**.

## Datacenter topology, AI parallelism & compute–communication overlap

Large AI clusters—e.g., **DGX SuperPOD** (1,024 GPUs = 128 × 8-GPU nodes)—combine ultra-high-bandwidth **scale-up** domains (intra-node NVLink 3/4/5) with **scale-out** fabrics (200–800 Gb/s InfiniBand/RoCE fat-trees using adaptive routing and in-network reduction offload like SHARP, separated from storage networks):

| Parallelism Axis | Partitioned Dimension | Communication Collective | Primary Systems Constraint |
| --- | --- | --- | --- |
| **Data Parallel (DP)** | Mini-batch | `AllReduce` or `ReduceScatter + AllGather` | Critical batch size; full weight copies (without ZeRO) |
| **Tensor Parallel (TP)** | Layer hidden/weight dim | Blocking `AllReduce` / `RS+AG` per block | Requires high-BW scale-up domain (intra-node NVLink) |
| **Pipeline Parallel (PP)** | Model layers across stages | Point-to-point `Send` / `Recv` | Startup/flush bubbles (reduced by micro-batch 1F1B) |
| **Expert Parallel (EP)** | MoE experts across devices | `All-to-All` token dispatch | Expert load skew & cross-node fabric congestion |
| **Sequence / Context (SP/CP)** | Sequence length | Ring / `AllGather` + `ReduceScatter` | Long-context activation & KV cache memory |

![Dimensions of parallelism across Transformer models: Data Parallelism (batch), Tensor Parallelism (hidden), Sequence and Context Parallelism (sequence), Pipeline Parallelism (layers), and Expert Parallelism (MoE weights).](../figures/12-ai-cluster-parallelism.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 12, Slide 36).*

### Quantified compute–communication overlap (844.44 TFLOP distributed GEMM)

Split $K$ of `A[24576×131072] · B[131072×8192]` across $S$ sockets; each socket computes partial `[M×N]` and combines via $S$-way `ReduceScatter`:

| RDU Sockets | System TFLOP/s | Compute Roofline (ms) | `ReduceScatter` @ 100% Links (ms) | Peak w/o Overlap | **Measured w/ Overlap** |
| --- | --- | --- | --- | --- | --- |
| **8** | 12,744 | 66.3 | 8.6 | 88.5% | **72%** |
| **16** | 25,488 | 33.1 | 9.7 | 77.0% | **75%** |
| **32** | 50,976 | **16.5** | **15.0** | **52.0%** | **79%** |

Without overlap, communication time (15 ms) nearly equals compute time (16.5 ms) at 32 sockets, crushing peak utilization to 52%. Overlapping pipelined `ReduceScatter` directly with GEMM/weight loads holds—and actually *raises*—measured utilization to **79%**. Similarly, 1T-parameter 3D training (`TP=8, PP=64, DP=6` on 3,072 GPUs, micro-batch 1, global batch 3,072) uses fine-grained micro-batch **GPipe/1F1B** pipelining to sustain ~49% peak FLOPs.

## Memory system physics: DRAM microarchitecture & 3D-stacked HBM

### How DRAM actually works (variable latency & controllers)

Each DRAM bit is a 1-transistor, 1-capacitor (**1T1C**) cell organized into ~2 Kbit rows; **reading a row is destructive**, discharging the capacitors into the **sense amplifiers (row buffer)** so the row must be written back on precharge:

$$
\boxed{
\text{Row Conflict (worst):}\;\; \underbrace{\text{PRE}}_{\sim 10\text{ ns}} + \underbrace{\text{RAS}}_{\sim 10\text{ ns}} + \underbrace{\text{CAS}}_{\sim 10\text{ ns}} + \text{Burst}
\qquad\text{vs.}\qquad
\text{Open-Row Hit:}\;\; \text{CAS} + \text{Burst}
}
$$

- **Four mechanisms that saturate DRAM pins:**
  1. **Burst mode:** Transfers consecutive columns from the already-open row buffer, amortizing PRE/RAS setup latency across a full 64-byte cache line.
  2. **Multiple banks:** Independent banks inside each DRAM chip allow the controller to precharge/activate Bank 1 while Bank 0 transfers data.
  3. **DIMM byte-interleaving:** 8 DRAM chips × 8-bit pins deliver a 64-bit word in parallel every beat (e.g., DDR4-2400 on i7-7700K: $64\text{ b} \times 1.2\text{ GHz} \times 2\text{ DDR} = 19.2\text{ GB/s} \times 2\text{ ch} = 38.4\text{ GB/s}$).
  4. **FR-FCFS memory controller:** Acts as a hardware scheduler prioritizing **open-row hits** first and coalescing small requests into bursts.

![Eight DRAM chips organized into a single DIMM on a 64-bit memory bus controlled by the CPU memory controller, providing wide aggregate bandwidth with a 64-bit minimum transfer granularity.](../figures/12-dram-dimm-banks.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 12, Slide 57).*

### Why 3D-stacked HBM beats DDR for AI

Traditional CPUs talk over a narrow 64-bit DDR channel. **HBM (High-Bandwidth Memory)** stacks multiple DRAM dies vertically via **Through-Silicon Vias (TSVs)** atop a **logic base die** (memory controller) mounted on a short, dense **silicon interposer** right beside the GPU—expanding bus width to **1024 bits per stack** with lower energy per bit and compact area:
- **AMD Radeon Fury (2015):** $4\times\text{HBM}$ (4,096-bit), 512 GB/s.
- **NVIDIA P100 (2016):** $4\times\text{HBM2}$ (4,096-bit), 720 GB/s, 16 GB.
- **NVIDIA H100 (2022):** **$6\times\text{HBM3}$ (6,144-bit), 3.2 TB/s, 80 GB.**

![3D-stacked High Bandwidth Memory (HBM) connecting vertical DRAM dies via through-silicon vias (TSVs) to a base logic die and a 1024-bit silicon interposer adjacent to the GPU or SoC die.](../figures/12-hbm-3d-stacking.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 12, Slide 5).*

## Core insights

- **Overlap turns scaling cliffs into flat utilization:** As cluster scale shrinks per-chip compute below collective latency, asynchronous compute–communication pipelining (and dataflow AllReduce overlap) becomes mandatory.
- **DRAM is a stateful multi-bank row-buffer machine, not uniform-latency RAM:** Contiguous bursts exploit open-row hits (~10 ns CAS) and FR-FCFS scheduling, while random strided traffic triggers repeated destructive PRE+RAS row conflicts (~30 ns+).
- **Every memory optimization obeys the 1200 pJ vs. 1–20 pJ energy gap:** Fight off-chip traffic by locating data near compute (SRAM/HBM 3D stacking), moving compute near memory (PIM / HBM4 base die), or **recomputing instead of reloading**.

*Based on Stanford CS149 Fall 2025 Lecture 12 (`slices/12_AI_DatacenterMapping.pdf`; DRAM primer recording 2023 L19).*
