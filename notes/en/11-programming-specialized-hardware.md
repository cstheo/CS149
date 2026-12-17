# Programming Specialized AI Hardware: TMA/TMEM, ThunderKittens & Metapipelining

**CS149 Fall 2025 · Part III (GPUs, Data-Parallel & AI Accelerators)** · [中文版](../zh/11-programming-specialized-hardware.md)  
[Background recording: 2023 L18](https://www.youtube.com/watch?v=2tAb3EgyjNw) · [Lecture slides](../../slices/11_SpecializedHardwareProgramming.pdf) · [Course page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/proghardware/) · [Assignment 4](../../asst4/README.md) · [Assignment 5](../../asst5/README.md)

Review first: [Hardware specialization](10-hardware-specialization.md).

> **Main idea:** Modern AI accelerators extract peak silicon utilization through **extreme asynchrony and deep on-chip fusion**, pushing brutal scheduling complexity onto kernel writers—tamed on NVIDIA H100/B100 by tile-centric producer/consumer DSLs (**ThunderKittens**) and on spatial dataflow chips (SambaNova **SN40L**) by **metapipelining**.

## Why kernel engineering matters & systolic dataflow taxonomy

With frontier training runs burning hundreds of millions of dollars on multi-month clusters and 94–98% of GPU FLOPs residing inside Tensor Cores, poor kernels waste billions in silicon: **FlashAttention-2** achieved ~70% MFU on A100 but dropped to **~35% MFU on H100** because synchronous warp kernels could not overlap TMA and async MMAs—taking two years until **FlashAttention-3** climbed back to ~65% MFU.

On systolic accelerators (TPU, Trainium), choosing which tensor stays resident in each PE defines three fundamental **dataflow schedules**:

| Systolic Dataflow | Resident in PE | Streams Through Array | Primary Reuse Goal |
| --- | --- | --- | --- |
| **Weight-Stationary (WS)** | Weights $W$ | Activations $X$ + partial sums | Amortize large weight reads across big batches |
| **Output-Stationary (OS)** | Partial sums $Y$ | Inputs $X$ + weights $W$ | Avoid moving wide FP32 accumulators off-PE |
| **Input-Stationary (IS)** | Activations $X$ | Weights $W$ + partial sums | Reuse input activations across many filters |

## Taming extreme GPU asynchrony: B100 PTX & ThunderKittens

Synchronous tile execution (`LD0 → MMA0 → ST0 → LD1 → MMA1 → ST1`) leaves Tensor Cores idle during every HBM load. Overlapping `LD(k+1)`, `MMA(k)`, and `ST(k-1)` requires **asynchronous hardware engines + explicit barriers**:
- **TMA (Tensor Memory Accelerator):** A single thread issues a bulk async tensor copy (`cp.async.bulk.tensor`) using a hardware copy descriptor; TMA generates all addresses, bypasses L1, and signals an `mbarrier` upon arrival.
- **B100 Tensor Memory (TMEM) PTX flow (*"not your father's CUDA"*):** Because the scalar register file cannot feed Blackwell Tensor Cores fast enough, operands live in SMEM + TMEM and a **single thread** issues async MMAs: `tcgen05.alloc` (allocate TMEM) $\to$ `cp.async.bulk.tensor` + `mbarrier` $\to$ `tcgen05.mma` + `tcgen05.commit` $\to$ `tcgen05.fence`.

### ThunderKittens: tile-level CUDA DSL & producer/consumer matmul

**ThunderKittens** (Spector et al.) wraps raw H100/B100 asynchrony into clean C++ templates built on three principles: (1) **`16×16` tiles as primitive types** (`rt_*` register tiles, `st_*` shared tiles with automatic bank-conflict-free swizzling), (2) **explicit async primitives**, and (3) **built-in warp-specialized producer/consumer coordination**.

In ThunderKittens' 4-stage pipelined BF16 matmul (`INPUT_PIPE_STAGES = 4`, `NUM_CONSUMER_WARPS = 8`):
```cuda
// Producer warp: shrink register budget to 40, stream 64×64 A and 64×256 B tiles via TMA
warpgroup::decrease_registers<40>();
tma::expect(args.inputs_arrived, args.input);
tma::load_async(args.input.a[i], args.globals.A, {blockIdx.x*2+i, args.iter}, args.inputs_arrived);
tma::load_async(args.input.b,    args.globals.B, {args.iter, blockIdx.y},     args.inputs_arrived);

// Consumer warps: claim 232 registers for rt_fl<16,256> accumulators, issue async MMA
warpgroup::increase_registers<232>();
warpgroup::mma_AB(args.state.accum, args.input.a[wg], args.input.b);
warpgroup::mma_async_wait();
if (warpgroup::laneid() == 0) arrive(args.inputs_finished);  // 1 lane releases SMEM slot
```
Reallocating registers from lightweight producer warps (`40`) to compute-heavy consumer warps (`232`) prevents register spilling while keeping TMA and Tensor Cores running concurrently; final outputs bounce through SMEM for coalesced HBM stores.

![NVIDIA Hopper Tensor Memory Accelerator (TMA) offloading 2D tensor address generation and asynchronous global-to-shared copies directly into SMEM while bypassing the L1 cache and register file.](../figures/11-tma-async-copy.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 11, Slide 28).*

## Spatial dataflow programming: SambaNova SN40L & metapipelining

The **SambaNova SN40L RDU** maps AI graphs spatially onto **1,040 PCUs** (16×8 BF16 systolic+SIMD) and **PMUs** (0.5 MB SRAM scratchpads each), delivering **520 MB on-chip SRAM** (~5× H100's ~100 MB), 638 BF16 TFLOP/s, 64 GB HBM, and 1.5 TB DDR through **AGCUs** (Address Generator/Coalescing Units) and a configurable switch mesh—with **zero instruction fetch/decode**.

- **Metapipelining ("pipeline of pipelines"):** Compiles nested parallel-pattern loops (`MM, Map, Zip, Reduce, Gather, Scatter`) into concurrent spatial stages bridged by **double-buffered PMU FIFOs**. Double buffering tolerates uneven stage latencies and layout transposes, enabling stream fusion where classical loop fusion fails:
  ```cpp
  METAPIPE(M / 256, [&]() {                        // outer stream: A row-strips → PMU
      auto a_tile = LOAD_TILE(A, {256, K});
      METAPIPE(N / 64, [&]() {                     // inner stream: B col-tiles → PMU
          auto b_tile = LOAD_TILE(B, {K, 64}, row_par = 4);
          auto c_tile = BUFFER(MAT_MUL(a_tile, b_tile));  // 4 row-parallel PCUs → PMU
          STORE_TILE(C, c_tile);                          // AGCU → HBM
      });
  });
  ```
- **FlashAttention as a streaming wavefront:** Maps `QKᵀ → Mask → Softmax → Dropout → PV` linearly across PCU/PMU pairs; Tiles `0..15` flow concurrently in a skewed wavefront (while Tile 0 finishes `PV`, Tile 4 starts `QKᵀ`) gated by hardware dataflow tokens—zero locks.
- **Llama-3.1 8B decoder fusion (GPU vs. RDU):** On TensorRT-LLM, one decoder splits into **≥10 separate kernels** (`QKV`, `QKᵀ`, `Softmax`, `PV`, `O-proj`, `AllReduce`, `RMSNorm`, `SwiGLU`, `Down-proj`), totaling **~800 kernel launches per token**. On SN40L, 520 MB of on-chip SRAM fuses the **entire decoder into 1 kernel** (**~3 launches/token**—$100\times$ fewer), keeping intermediates on-chip while overlapping HBM weight reads with compute and chip-to-chip AllReduce.

![SambaNova SN40L Reconfigurable Dataflow Unit (RDU) architecture tiling 1,040 Pattern Compute Units (PCUs) and Pattern Memory Units (PMUs) over a reconfigurable switch mesh with 520 MB on-chip SRAM.](../figures/11-sambanova-sn40l-rdu.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 11, Slide 47).*

![FlashAttention mapped as a spatial streaming-dataflow metapipeline across PCUs and PMUs, overlapping QK-transpose, Mask, Softmax, Dropout, and V-multiplication across tiles without lock synchronization.](../figures/11-flashattention-metapipeline.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 11, Slide 54).*

## Core insights

- **Asynchronous overlap is non-negotiable on modern GPUs, and tile DSLs make it tractable:** H100/B100 require decoupling TMA data-movement warps from Tensor Core compute warps; ThunderKittens (`16×16` tiles + producer/consumer templates) restores clarity without giving up peak MFU.
- **Dynamic register reallocation unlocks warp specialization:** Shrinking producer warps to 40 registers directly funds 232-register accumulator tiles in consumer warps.
- **Large on-chip SRAM + spatial metapipelining enables whole-decoder fusion:** Eliminating per-kernel global barriers collapses ~800 GPU kernel launches to ~3 on RDU and frees HBM bandwidth solely for model weights.

*Based on Stanford CS149 Fall 2025 Lecture 11 (`slices/11_SpecializedHardwareProgramming.pdf`, Fall 2025 new lecture; background recording 2023 L18).*
