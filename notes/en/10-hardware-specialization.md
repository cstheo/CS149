# Hardware Specialization: Tensor Cores, Systolic Arrays & Dataflow

**CS149 Fall 2025 · Part III (GPUs, Data-Parallel & AI Accelerators)** · [中文版](../zh/10-hardware-specialization.md)  
[Recording: 2023 L18](https://www.youtube.com/watch?v=2tAb3EgyjNw) · [Lecture slides](../../slices/10_Specialized.pdf) · [Course page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/accelerators/) · [Assignment 4](../../asst4/README.md)

Review first: [Efficiently evaluating DNNs on GPUs](09-efficient-dnn-evaluation.md).

> **Main idea:** Under hard mobile and datacenter power ceilings ($\text{Ops/s} = (\text{Ops/J}) \times \text{Watts}$), general-purpose CPUs burn nearly all energy on **instruction fetch/decode/register choreography** rather than math—driving specialized AI silicon along a spectrum from **Tensor Cores** and **systolic arrays (TPU)** to instruction-free **reconfigurable dataflow fabrics (RDU)**.

## Why general-purpose CPUs are energy-inefficient

Executing *one* instruction on a modern OoO CPU traverses I-cache, TLB address translation, decode + uop cache, dependency/hazard checks, OoO scheduler, register-file SRAM reads, bypass network, ALU, register writeback, and retirement. The arithmetic itself is tiny; the control choreography dominates:

- **Empirical energy studies:** Hameed et al. (ISCA 2010) on H.264 showed that even with SIMD, functional units consume a small fraction of chip energy while pipeline registers, register fetch, D-cache, control, and instruction fetch dominate. Chung et al. (MICRO 2010) on FFT found an ASIC matches one CPU core at **~1/1000 area** and **~1/100 power** (GPU cores ~5–7× more area-efficient than CPUs).

$$
\boxed{
\text{Performance (Ops/s)} = \underbrace{\text{Energy Efficiency (Ops/J)}}_{\text{unlocked by specialization}} \times \underbrace{\text{Power Cap (J/s = Watts)}}_{\text{fixed thermally}}
}
$$

| Platform | Perf/Watt vs. CPU | Programmability | Architectural Signature & Examples |
| --- | --- | --- | --- |
| **Energy-optimized CPU** | $1\times$ | Highest (general) | Deep OoO, large caches; instruction overhead dominates |
| **Throughput GPU** | **~$10\times$** (data-parallel) | High (CUDA/Triton) | Warps + complex matrix MMA Tensor Cores |
| **DSP (VLIW/SIMD)** | ~$10\text{–}20\times$ | Medium | Qualcomm Hexagon (issues 29 dissimilar RISC ops/clk via VLIW) |
| **Domain Accelerator (TPU)** | **~$20\times$** | Medium (DSLs/XLA) | 256×256 systolic MAC array (~30% die arithmetic), tiny CISC ISA |
| **FPGA (Reconfigurable)** | ~$50\times$ (workload-dep.) | Hard (HDL/HLS) | LUT6 arrays (64-entry tables) + hard DSP/SRAM/ARM blocks (AWS F1/F2) |
| **Fixed-Function ASIC** | **$100\text{–}1000\times$** | None ($10–100M NRE) | Video codecs, neural engines, DE Shaw **Anton 3** (~20× GPU on MD) |

## Amortizing instruction overhead, low precision & NVIDIA Tensor Cores

Amortizing decode and register-file overhead over many MACs per instruction is the exact reason Tensor Cores exist:
- **Instruction-stream overhead (% of useful math):** FP16 scalar FMA = **2000%** $\to$ FP16 4-wide dot (`DP4`) = **500%** $\to$ FP16 $4\times 4$ matrix multiply-accumulate (`MMA`) = **27%** (~74× overhead drop!).
- **Low-precision numerical formats:** **FP32** (1s+8e+23m) $\to$ **BF16** (1s+8e+7m, same dynamic range as FP32) $\to$ **FP8 `E4M3`** (range 0–448) / **`E5M2`** (range 0–57,344). Multiplier area/energy shrinks roughly quadratically with mantissa bits while bandwidth shrinks linearly.
- **NVIDIA GPU Tensor Core evolution (50% → 98% of chip TFLOPs):**
  - **A100 (GA100, 108 SMs):** 64 FP32 ALUs + 4 Tensor Cores/SM (`8×4 × 4×8` FP16→FP32 MMA) = 19.5 FP32 vs. **312 FP16 Tensor TFLOP/s** (89% Tensor Core).
  - **H100 (TSMC 4 nm, 80B transistors, 144 SMs, 80 GB HBM3):** 4th-gen Tensor Core (`16×16×16` MMA) yields **989 FP16 Tensor TFLOP/s** vs. 67 FP32 (94% Tensor Core). Adds **TMA** (single-thread async bulk tensor copy with hardware address generation + `mbarrier`) and **Thread-Block Clusters** (up to 16 co-resident blocks across a CPC sharing 256 KB/SM SMEM).
  - **B100:** Feeds Tensor Cores from SMEM and new dedicated **TMEM**; a **single thread** issues async `tcgen05.mma` batches (`tcgen05.alloc → cp.async.bulk.tensor → tcgen05.mma/commit → tcgen05.fence`)—**no more warps** for Tensor Core work (**98%** of peak TFLOPs).

![NVIDIA H100 Streaming Multiprocessor (SM) featuring four sub-cores, 4th-generation 16x16x16 Tensor Cores, the dedicated Tensor Memory Accelerator (TMA), and 256 KB shared memory and L1.](../figures/10-h100-gpu-sm.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 10, Slide 39).*

## Three AI accelerator architectures: GPU vs. TPU Systolic vs. RDU Dataflow

### Google TPU & systolic array mechanics

TPU v1 devotes **~30% of die area** to a $256\times 256$ systolic MAC matrix unit with a tiny CISC ISA (`read_host_memory`, `read_weights`, `matrix_multiply`, `activate`).
- **Wavefront execution (`y = Wx` on a 4×4 weight-stationary grid):** Load weights $w_{ij}$ into each PE once. At Cycle 1, $x_0$ enters `PE(0,0)` computing $x_0 w_{00}$; at Cycle 2, $x_1$ enters row 0 while $x_0 w_{00}$ passes down to `PE(1,0)` and $x_0$ shifts right to `PE(0,1)`. After $n$ cycles the first output column emerges; after $2n$ cycles all $y_j = \sum_i x_i w_{ij}$ sit in bottom 32-bit accumulators. For **matrix–matrix `C(8×4096) = A(8×8)·B(8×4096)`**, staggered columns of $B$ stream continuously while $A$ stays stationary and 4,096 column accumulators collect $C$ in place.
- **SIMD vs. Systolic:** SIMD is control-driven with centralized decode and global register traffic; systolic arrays are **data-driven wavefronts** with neighbor-local communication and distributed control—delivering vastly higher $\text{perf/mm}^2$ and $\text{perf/W}$.

![Google TPU v1 block diagram from Jouppi et al. 2017 showing the 64K-MAC/cycle Matrix Multiply Unit, Weight FIFO, Unified Buffer, Accumulators, and PCIe host interface.](../figures/10-google-tpu-v1-arch.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 10, Slide 50).*

![Weight-stationary 4x4 systolic array computing Y = WX by streaming activations horizontally and accumulating partial dot-products vertically into 32-bit accumulators.](../figures/10-systolic-array-dataflow.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 10, Slide 58).*

### Reconfigurable Dataflow (Plasticine / SambaNova RDU) & the Ideal AI Accelerator

AI models are **dataflow graphs** (`GEMM → Pool → GEMM → Softmax`). **Reconfigurable Dataflow Units (RDUs)** abolish the instruction stream entirely, laying out the graph **spatially** onto a tiled mesh of **PMUs** (on-chip SRAM scratchpads), **PCUs** (tile GEMM + map/reduce compute), and switches—streaming FlashAttention (`QKᵀ → Mask → Softmax → Dropout → PV`) tile-by-tile neighbor-to-neighbor without HBM round-trips.

| Ideal AI Accelerator Feature | Purpose | NVIDIA H100/B100 | RDU (SN40L) |
| --- | --- | --- | --- |
| **1. Tiled tensors (`16×16`, `32×32`)** | Peak GEMM TFLOPs, minimal control | Yes (Tensor Cores) | Yes (PCUs) |
| **2. Async compute** | Overlap compute & memory | Yes (`mma_async`) | Yes (dataflow) |
| **3. Async memory access** | Hide HBM latency | Yes (`TMA + TMEM`) | Yes (`AGCU`) |
| **4. Async chip-to-chip comm** | Overlap collectives | Partial (TB Cluster) | Yes (streaming) |
| **5. Compute-unit-to-CU streaming** | Whole-layer fusion without HBM | Weak | **Yes (native mesh)** |

## Core insights

- **Specialization is the only remaining lever for Ops/Joule:** Stripping instruction fetch/decode/register choreography yields $10\times$ (GPU) to $1000\times$ (ASIC) efficiency gains over CPUs.
- **Spatial scheduling replaces temporal register-file scheduling:** Systolic arrays eliminate register traffic within one GEMM; RDUs eliminate instructions and HBM intermediates across entire graphs.
- **Beware the Hardware Lottery (Sara Hooker 2020):** Dense-GEMM silicon (TPUs, Tensor Cores) favored Transformers, whose dominance then drove even narrower GEMM specialization—winning architectures co-evolve with available silicon, not pure algorithmic superiority.

*Based on Stanford CS149 Fall 2025 Lecture 10 (`slices/10_Specialized.pdf`) and public Stanford Online recording (2023 L18).*
