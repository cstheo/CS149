# GPU Architecture and CUDA Programming

**CS149 Fall 2025 · Part III (GPUs, Data-Parallel & AI Accelerators)** · [中文版](../zh/07-gpu-architecture-and-cuda.md)  
[Recording: 2023 L7](https://www.youtube.com/watch?v=qQTDF0CBoxE) · [Lecture slides](../../slices/07_gpuarch.pdf) · [Course page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/gpuarch/) · [Assignment 3](../../asst3/README.md)

Review first: [A modern multi-core processor (Part I)](02-modern-multicore-processor.md), [Perf optimization II: locality & communication](06-locality-communication-and-contention.md).

> **Main idea:** GPUs evolved from fixed-function 3D pixel-shader pipelines into general-purpose throughput processors exposed through **CUDA**, whose foundational contract—**co-resident cooperating threads inside a block, independent dynamically scheduled blocks across a grid**—delivers effortless scaling across GPU sizes while mapping directly onto SIMT **warps**, **register files**, and on-chip **`__shared__` SRAM**.

## From 3D graphics shaders to CUDA compute mode

The 3D graphics pipeline (`vertex gen → vertex proc → primitive gen → rasterization → fragment shading → pixel ops`) runs a programmer-supplied **shader** (e.g., GLSL) as a pure function independently over millions of fragments—an ideal match for wide SIMD + multi-threaded cores fed by ~1 TB/s memory bandwidth.

- **GPGPU & Brook (2002–2004):** Early researchers hijacked graphics APIs by rendering two screen-covering triangles to invoke a shader per output pixel; Stanford's **Brook** abstracted this as `streams` + `kernels` compiled to shader calls.
- **NVIDIA Tesla & CUDA (2007):** Added a direct non-graphics **compute mode** (allocate device buffers, copy data over PCIe, `launch(kernel, N)` in SPMD). CUDA intentionally preserves **low abstraction distance** so language constructs mirror silicon structures cleanly.

## CUDA execution hierarchy, memory spaces & shared-memory staging

Host code (CPU) runs serial C/C++; device kernels marked `__global__` launch a 1D/2D/3D **grid** of **thread blocks** (`kernel<<<numBlocks, threadsPerBlock>>>(...)`, rounding up grid size and guarding with `if (i < Nx && j < Ny)`).

- **Separate host/device address spaces:** Host pointers cannot be dereferenced on the GPU (and vice versa); explicit `cudaMalloc` + `cudaMemcpy(..., cudaMemcpyHostToDevice)` move data across PCIe.
- **Three device address spaces:**
  1. **Per-thread private (registers / local memory):** Fastest, thread-local lifetime.
  2. **Per-block shared (`__shared__`):** Fast on-chip SRAM visible to all threads in one block; lifetime = block.
  3. **Device global (HBM/GDDR):** Visible to all threads across all blocks; persists across kernel launches.
- **Synchronization:** `__syncthreads()` per-block barrier (all threads in block must reach it), atomic RMWs (`atomicAdd`, `atomicCAS`) on shared/global memory, and implicit global barrier upon kernel return.

![CUDA hierarchical execution model organizing 2D thread blocks inside a grid alongside the host kernel launch syntax.](../figures/07-cuda-thread-hierarchy.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 7, Slide 27).*

![CUDA device memory model separating per-thread private memory, per-block shared memory, and grid-wide device global memory.](../figures/07-cuda-memory-model.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 7, Slide 34).*

### Worked optimization: 1D 3-tap convolution in `__shared__`

Naive `convolve` (128 threads/block reading `input[idx + 0..2]` directly from global memory) issues **$3 \times 128 = 384$ global loads/block**. Cooperatively staging the 128 elements + 2 right-halo elements once into `__shared__` slashes global traffic to **130 loads/block (~3× reduction)**:

```cuda
#define THREADS_PER_BLK 128
__global__ void convolve(int N, float* input, float* output) {
    __shared__ float support[THREADS_PER_BLK + 2];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    support[threadIdx.x] = input[idx];
    if (threadIdx.x < 2)
        support[THREADS_PER_BLK + threadIdx.x] = input[idx + THREADS_PER_BLK];
    __syncthreads();  // barrier: all 130 loads must finish before neighbor reads!
    float sum = 0.f;
    for (int i = 0; i < 3; i++) sum += support[threadIdx.x + i];
    output[idx] = sum / 3.f;
}
```

## NVIDIA V100 SM microarchitecture, warps & dynamic block scheduling

![NVIDIA V100 Streaming Multiprocessor (SM) block diagram detailing four warp-scheduled sub-cores, FP32/INT/FP64/Tensor/LD-ST units, 256 KB register file, and 128 KB shared memory and L1 cache.](../figures/07-v100-gpu-sm.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 7, Slide 50).*

| V100 Component | Hardware Resources | Execution Details |
| --- | --- | --- |
| **Per Sub-Core (4 / SM)** | 1 warp scheduler (≤16 warps) · 64 KB scalar RF · 16 FP32 · 16 INT32 · 8 FP64 · 2 Tensor Cores · LD/ST | Issues 1 **32-thread warp** onto 16-wide FP32 over **2 clocks** |
| **Per SM (80 / Chip)** | 4 sub-cores · **256 KB registers** · **128 KB combined SMEM/L1** · ≤64 resident warps | Up to **2,048 concurrent threads** per SM |
| **Whole V100 Chip** | 80 SMs = 5,120 FP32 ALUs @ 1.245 GHz · 6 MB L2 · 16 GB HBM2 @ 900 GB/s (4096-bit) | 12.7 TFLOP/s FP32 · **163,840** interleaved threads |

- **Warps & SIMT vs. ISPC:** Threads `0..31` form Warp 0, `32..63` Warp 1, etc. (128-thread block = 4 warps). Unlike ISPC (which compiles explicitly to SIMD instructions), CUDA compiles to *scalar* instructions and hardware dynamically detects 32 threads at the same PC to run them in SIMT lockstep—masking divergent branches.
- **Dynamic block scheduler & occupancy walkthrough:** Each compiled kernel binary declares `(instructions, threads/block, per-thread registers, __shared__ bytes/block)` (for `convolve`: 128 threads, 520 B SMEM). On a 2-SM GPU where each SM holds 384 thread contexts and 1.5 KB SMEM, only **2 blocks fit per SM** ($3 \times 520\text{ B} > 1.5\text{ KB}$, even though 384 threads would allow 3 blocks!). As soon as Block 0 finishes, its contexts and SMEM free up and the hardware scheduler drops Block 4 into place.
- **Why co-residency & block independence matter:** Because threads inside a block cooperate via `__shared__` and `__syncthreads()`, **every thread in a block must be allocated registers and SMEM simultaneously before the block starts**. Conversely, blocks are **independent** and may run in any order—letting one binary scale across 6-SM to 144-SM GPUs without `num_cores`.
- **Cross-block deadlock vs. persistent threads:** Histograms (`atomicAdd(&counts[A[i]], 1)`) are safe regardless of block order. Spinning in Block 1 waiting on a flag set by Block 0 **deadlocks** if Block 0 cannot be scheduled until Block 1 exits. Advanced **persistent-thread** kernels launch exactly the max resident blocks (`80 × (2048/128) = 1280` on V100) and pull work via a global `atomicInc` counter—trading portability for explicit control.

## Core insights

- **Block independence buys hardware portability; violating it causes silent deadlocks:** Never assume two thread blocks execute concurrently unless using explicit cooperative-launch/cluster guarantees.
- **Occupancy is constrained by the tightest SM resource:** Register count per thread, `__shared__` bytes per block, and max threads per SM jointly cap resident warps—and resident warps are what hide HBM latency.
- **`__shared__` SRAM is a software-managed cache:** Staging overlapping stencils, GEMM tiles, and attention blocks converts redundant global HBM reads into ultra-fast on-chip hits.
- **Warps are an implementation detail that rules performance:** Coherent branches and contiguous coalesced memory loads across each 32-thread warp govern real GPU throughput.

*Based on Stanford CS149 Fall 2025 Lecture 7 (`slices/07_gpuarch.pdf`) and public Stanford Online recording (2023 L7).*
