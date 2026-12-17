# Efficiently Evaluating DNNs on GPUs: GEMM, Fusion & FlashAttention

**CS149 Fall 2025 · Part III (GPUs, Data-Parallel & AI Accelerators)** · [中文版](../zh/09-efficient-dnn-evaluation.md)  
[Recording: 2023 L10](https://www.youtube.com/watch?v=qbKtU0X6-WU) · [Lecture slides](../../slices/09_dnneval.pdf) · [Course page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/dnninference/) · [Assignment 4](../../asst4/README.md)

Review first: [Perf optimization II: locality & Roofline](06-locality-communication-and-contention.md), [GPU architecture and CUDA](07-gpu-architecture-and-cuda.md).

> **Main idea:** Combining the **Roofline model**, **hierarchical tiling**, and **operator fusion** explains the entire software side of DNN performance—reducing fully-connected layers, convolutions, and attention to dense **GEMM**, and eliminating off-chip intermediate materialization via **implicit GEMM** and **FlashAttention's online softmax**.

## Reducing DNN compute to dense GEMM

Every neuron computes $f(\sum w_i x_i + b)$. Stacking neurons across ConvNets (GoogLeNet/Inception, MobileNet) and Transformers maps overwhelmingly onto **dense matrix-matrix multiply (GEMM)**, where **arithmetic intensity (AI)** governs Roofline placement:

- **Fully-connected layer:** `y = f(Wx + b)` is a matrix-vector product (batched across $B$ inputs: dense GEMM with $B\times$ weight reuse).
- **Batched 2D Convolution (7 nested loops: `N, H, W, K, C, R, S`):** Each output pixel is an inner product over an $R\times S\times C$ receptive field across $K$ filters—offering huge reuse (each weight reused across all $H\cdot W$ spatial positions; each input reused across all $K$ filters).
  - **Explicit GEMM (`im2col`):** Unfolds every $R\times S\times C$ input patch into a column of matrix $X'$ so `Y' = W' · X'` calls tuned cuBLAS/MKL. **Cost:** $X'$ inflates activation storage and DRAM traffic by **$R\cdot S\times$** ($9\times$ for $3\times 3$ conv).
  - **Implicit GEMM (NVIDIA CUTLASS):** Keeps activations in original layout; each thread block computes indices on the fly and materializes **only its active sub-tile** in on-chip `__shared__` memory—zero $R\cdot S\times$ DRAM blowup.
  - **Depthwise separable convolutions (MobileNet):** Factor standard conv into per-channel $3\times 3$ depthwise + $1\times 1$ pointwise (~95% of FLOPs are pure $1\times 1$ GEMMs). Yet layer shapes vary wildly from early high-res/few-channel layers to late low-res/many-channel layers—meaning **no single tiling schedule is optimal for every layer** (e.g., on V100 with 80 SMs, `(N=1, 64×64)` produces only 2 MB and fails to fill the GPU, while `(N=32, 256×256)` produces 1 GB and saturates it).

![Mapping a 4D batched convolution tensor operation onto a 2D dense matrix multiplication (explicit GEMM / im2col) with activation matrix NPQ by RSC and filter matrix RSC by K.](../figures/09-conv-to-explicit-gemm.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 9, Slide 29).*

### Hierarchical GEMM blocking & three SIMD micro-kernels

Naive `C[j][i] += A[j][k] * B[k][i]` streams `B` out of cache on every row of `A`. Tiling `(BJ, BI, BK)` across **L2 → L1/SMEM → Registers → SIMD lanes** keeps tiles of `A, B, C` resident (too big spills cache; too small forfeits reuse). Three inner-loop SIMD patterns emerge:
1. **Splat A, vector B:** Vectorize along `i`; broadcast scalar `A[j][k]` and FMA with contiguous row `B[k][i..i+W]`. Good `B` locality, inflates working set by $W$.
2. **Dot-product with transposed B:** Pre-transpose `B` tile so `k` is contiguous; use `simd_dot` across `A` and $B^\top$ (best when `i` is narrow).
3. **Outer-product on transposed A & C:** Accumulate a full **`W × W` output tile** in registers from vector loads of `A` and `B`—**the native pattern executed by GPU Tensor Cores**.

![Cache-blocked dense matrix multiplication loop nest and tile diagram computing a sub-block of C while matching tiles of A and B remain cache-resident.](../figures/09-blocked-gemm-tiling.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 9, Slide 35).*

## Operator fusion, online softmax & FlashAttention

### Fusing Conv → Scale/Bias → 2×2 MaxPool

Writing 1 GB of Conv outputs to DRAM, re-reading for Scale/Bias, writing back, and re-reading for MaxPool collapses arithmetic intensity. Fusing `tmp * scale[f] + bias[f]` into the Conv write-out and **blocking spatial output loops by 2** keeps the four $2\times 2$ pool inputs in registers—emitting one pooled output in a single streaming pass.

### Online (streaming) softmax & FlashAttention

Naive Transformer attention ($Q, K, V \in \mathbb{R}^{N\times d}$) materializes $N\times N$ matrices $S = QK^\top$ and $P = \operatorname{softmax}(S)$ in HBM ($O(N^2)$ memory; unfused softmax alone performs ~5MN reads + ~3MN writes). **Online softmax** splits a row into chunks $x = [x^{(1)} \mid x^{(2)}]$ and carries running max $m$ and normalizer $\ell$:

$$
\boxed{
m(x) = \max\!\big(m^{(1)},\, m^{(2)}\big),\qquad
f(x) = \Big[e^{m^{(1)}-m(x)}f^{(1)},\;\; e^{m^{(2)}-m(x)}f^{(2)}\Big],\qquad
\ell(x) = e^{m^{(1)}-m(x)}\ell^{(1)} + e^{m^{(2)}-m(x)}\ell^{(2)}
}
$$

**FlashAttention** nests block loops over $K_j, V_j$ columns and $Q_i$ rows inside on-chip SRAM:
```text
for each K_j, V_j tile in HBM:
  for each Q_i tile in HBM:
    load Q_i, K_j, V_j, O_i, (m_i, l_i) into SRAM
    S_ij = Q_i · K_j^T                                    // stays in SRAM!
    M_ij = rowmax(S_ij);  P_ij = exp(S_ij - M_ij);  l_ij = rowsum(P_ij)
    update (m_i, l_i), rescale O_i in place, then O_i += P_ij · V_j
    store O_i, (m_i, l_i)
```
Result: **$O(N)$ HBM memory**, zero $N\times N$ DRAM writes, and only tiny redundant rescaling arithmetic (cheap vs. bandwidth).

![Fused tiled Attention (FlashAttention) streaming blocks of Q, K-transpose, and V on-chip to accumulate O without materializing the N-by-N attention matrix in off-chip memory.](../figures/09-fused-flash-attention.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 9, Slide 64).*

## The DNN software & approximation stack

| Layer / Axis | Representative Tools | Key Role |
| --- | --- | --- |
| **Pre-tuned libraries** | NVIDIA cuDNN, cuBLAS | Per-shape heuristics choosing direct, im2col, implicit GEMM, Winograd, or FFT |
| **Tile building blocks** | CUTLASS, ThunderKittens | Warp/shared-memory GEMM templates, async tile loads, swizzled layouts |
| **Block-level DSLs** | OpenAI Triton, AWS NKI | ~20-line Python "load block → op → store block" kernels with autotuning |
| **Graph compilers** | `torch.compile`, XLA, TVM | Automatic operator graph fusion eliminating intermediate HBM tensors & launches |
| **Low precision & sparsity** | FP16, BF16, FP8, INT8, INT4 | Halving bit-width is "free AI": doubles effective HBM bandwidth & peak TFLOP/s |

## Core insights

- **Dense GEMM + Roofline + Fusion is 90% of DNN software performance:** FC, convolution, and attention all lower to blocked GEMM; tiling lifts AI within an op, and fusion lifts AI across ops.
- **Never materialize what can stay on-chip or be indexed implicitly:** Implicit GEMM removes `im2col`'s $R\cdot S\times$ DRAM bloat, and FlashAttention eliminates attention's $O(N^2)$ HBM wall.
- **Trading extra FLOPs for fewer HBM bytes is a strict speed win:** Online softmax rescales `O_i` repeatedly on-chip to avoid writing `S` and `P` off-chip, beating standard attention in both memory *and* wall-clock time.
- **Why GPUs still leave efficiency on the table:** GPUs pay silicon/power overhead for general-purpose caches, schedulers, and ISAs—motivating the dedicated AI accelerators of Lecture 10.

*Based on Stanford CS149 Fall 2025 Lecture 9 (`slices/09_dnneval.pdf`) and public Stanford Online recording (2023 L10).*
