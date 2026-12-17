# Domain-Specific Languages (Halide) & AI-Driven Auto-Optimization

**CS149 Fall 2025 · Part III (GPUs, Data-Parallel & AI Accelerators)** · [中文版](../zh/13-dsls-and-auto-optimization.md)  
[Recording: 2023 L15](https://www.youtube.com/watch?v=sRuyBNxCkGQ) · [Lecture slides](../../slices/13_autooptimize.pdf) · [Course page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/aiperfoptimization/) · [Assignment 5](../../asst5/README.md)

Review first: [Efficiently evaluating DNNs on GPUs](09-efficient-dnn-evaluation.md), [Programming specialized AI hardware](11-programming-specialized-hardware.md).

> **Main idea:** Hand-tuned SIMD/CUDA kernels are brittle and non-portable; **Domain-Specific Languages (Halide)** sacrifice generality to cleanly separate **algorithm (*what*)** from **schedule (*how*)**—transforming performance tuning into a structured space solvable by **beam-search learned autoschedulers** and **profile-guided LLM kernel agents**.

## The Productivity–Performance–Generality triangle & blur case study

Pat Hanrahan's language triangle places **Performance**, **Productivity**, and **Generality** at three vertices—no general language achieves all three (Python/Java trade performance; C++/CUDA trade productivity). **DSLs** intentionally restrict domain semantics (e.g., regular N-D feed-forward pipelines) so compilers can infer all dependencies, automatically emit threads/SIMD/GPU code, and even guide hardware co-design.

### Motivation: 3×3 box blur — locality vs. recomputation

| Implementation | Arithmetic Work | Intermediate Buffer | Outcome |
| --- | --- | --- | --- |
| **1. Naive 1-pass 2D blur** | $9\cdot W\cdot H$ ($N^2 WH$) | None | High locality, extra arithmetic |
| **2. Two-pass separable (`blurx → blury`)** | $6\cdot W\cdot H$ ($2N WH$) | Full $W\times(H+2)$ `tmp_buf` | Overflows cache $\implies$ **DRAM bandwidth-bound!** |
| **3. Row-chunked (chunk = 1 row)** | $12\cdot W\cdot H$ | Tiny $W\times 3$ scratchpad | Minimal memory, $2\times$ redundant recomputation |
| **4. Chunked (`CHUNK_SIZE = 16`)** | $\approx 6.4\cdot W\cdot H$ ($\to 6WH$) | $W\times 18$ (cache-resident) | Sweet spot; still lacks SIMD + threads |
| **5. Hand-tuned SSE + pthreads (256×32 tiles)** | $\approx 6.4\cdot W\cdot H$ | Tile in L1/regs | **~10× faster**, but unreadable & locked to SSE CPU |

## Halide: separating algorithm from schedule

**Halide** (Ragan-Kelley et al., powering Google HDR+, Portrait Mode, Instagram/Adobe filters) splits a program into two completely independent pieces:

1. **Algorithm (pure DAG of infinite N-D `Func`s — zero loops or storage order):** Scales cleanly from unsharp mask (9 Funcs), Harris (13), Camera RAW (30), and VGG-16 (64) to Google HDR+ (**>2,000 Funcs**).
2. **Schedule (high-level strategy via `tile`, `vectorize`, `parallel`, `unroll`, `compute_at`, `store_at`):** Mechanically lowered by the compiler into pthreads + AVX/NEON/CUDA + boundary handling:

```cpp
// Algorithm (what):
blurx(x, y)  = (in(x-1, y) + in(x, y) + in(x+1, y)) / 3.f;
blury(x, y)  = (blurx(x, y-1) + blurx(x, y) + blurx(x, y+1)) / 3.f;

// Schedule (how) — 2 lines reproduce the ~10× hand-tuned SSE loop nest:
blury.tile(x, y, xi, yi, 256, 32).vectorize(xi, 8).parallel(y);
blurx.compute_at(blury, x).vectorize(x, 8);
```

- **Same algorithm, three radically different schedules for `blurx`:**
  - `blurx.compute_root()` $\to$ materializes entire $W\times(H+2)$ buffer first (zero recomputation, terrible locality).
  - `blurx.compute_at(blury, xi)` $\to$ recomputes 3 `blurx` pixels inside innermost loop (3-float footprint, $2\times$ wasted arithmetic).
  - **`blurx.compute_at(blury, x)`** $\to$ allocates a **$258\times 34$ L1/L2 tile strip** per parallel $256\times 32$ output tile, capturing reuse with tiny boundary recomputation.
- **Measured impact (Ragan-Kelley 2012):** Camera RAW shrank from 463 lines of ARM NEON asm to 2.75× less Halide code while running 5% faster; Bilateral filter (34-line algorithm + 6-line schedule) beat C++ by **5.9× on CPU** and hand-written CUDA by **2× on GPU**.

![Halide algorithm-schedule separation for a two-pass 3x3 blur showing how out.tile and blurx.compute_at generate a cache-local tiled C loop nest allocating only a 256x34 intermediate tile.](../figures/13-halide-schedule-ordering.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 13, Slide 33).*

## Learned autoscheduling & LLM-driven kernel optimization

- **Halide Autoscheduler (Adams et al., SIGGRAPH 2019):** Even inside Google, only a handful of 80+ Halide engineers can write expert schedules. The autoscheduler walks the `Func` DAG backward, running **beam search** over partial schedules (`compute_at` sites, tile sizes, parallel/vector dims) scored by a compact **MLP cost model** (trained on random Halide programs timed on real hardware). Rather than predicting raw runtime directly, the MLP outputs **27 coefficients plugged into a hand-crafted analytic model**—scoring **1.4M schedules in 166 s** and matching or beating expert human schedules on CPU pipelines.
- **LLM Kernel Agents (KernelBench — emerging paradigm):** Treats optimization as a closed profile-guided reflection loop:
  ```text
  PyTorch op → LLM generates CUDA/Triton → execute & profile on H100
             → feed back (correctness, timing, SM util, DRAM util, L2 hit rate)
             → LLM diagnoses bottleneck & edits kernel → repeat
  ```
  Four mechanisms multiply agent capability:
  1. **Tile DSLs (Triton, CUTLASS/CuTe, TileLang):** Raise abstraction so LLMs compose structured tile primitives instead of hallucinating raw PTX/CUDA indexing (training-data scarcity for newer DSLs is shrinking over time).
  2. **Retrieval-augmented experience DB:** Stores solved `(problem, good kernel, optimization trajectory)` tuples; retrieving prior trajectories dramatically widens the gap over bare LLMs as the DB grows.
  3. **Meta-prompt optimization:** A meta-LLM distills durable optimization rules from historical trajectories into an improved system prompt.
  4. **Search + LLM hybrids:** Combine Halide-style structured search with LLM-guided proposals (highest compute cost, strongest results).

![LLM-driven GPU kernel optimization loop via trial-and-error reflection: generating CUDA from PyTorch, profiling SM/DRAM/L2 metrics on an H100, and feeding bottleneck diagnostics back to the model.](../figures/13-llm-reflection-kernelbench.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 13, Slide 46).*

## Core insights

- **Good abstractions serve humans and machines equally:** Halide's small, orthogonal scheduling vocabulary both compressed 400-line assembly kernels into 6 lines *and* made the search space enumerable for beam search + MLPs.
- **Scheduling navigates a three-way Pareto frontier:** Parallelism, producer–consumer locality, and redundant recomputation pull against one another; optimal points depend tightly on cache sizes and target hardware.
- **DSLs and LLM agents amplify each other:** Giving an LLM agent a clean tile DSL (Triton/CuTe) plus real hardware profiler feedback turns open-ended code generation into grounded performance engineering.

*Based on Stanford CS149 Fall 2025 Lecture 13 (`slices/13_autooptimize.pdf`) and public Stanford Online recording (2023 L15).*
