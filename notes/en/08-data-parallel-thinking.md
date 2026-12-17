# Data-Parallel Thinking: Map, Fold, Scan & Segmented Scan

**CS149 Fall 2025 · Part III (GPUs, Data-Parallel & AI Accelerators)** · [中文版](../zh/08-data-parallel-thinking.md)  
[Recording: 2023 L8](https://www.youtube.com/watch?v=Ba3TqxSgnTk) · [Lecture slides](../../slices/08_dataparallel.pdf) · [Course page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/dataparallel/) · [Assignment 3](../../asst3/README.md)

Review first: [GPU architecture and CUDA programming](07-gpu-architecture-and-cuda.md).

> **Main idea:** Shifting from *"what threads do"* to **composing bulk sequence primitives**—`map`, `fold`, `scan`, `segmented scan`, `gather`/`scatter`, and `sort`—converts irregular, lock-contended workloads (SpMV, particle binning, histograms) into regular, massively parallel pipelines whose ultimate ceiling is **memory bandwidth**.

## Core sequence primitives & Work–Span analysis

Modern throughput chips (V100: 163,840 threads) require exposing massive parallelism. Data-parallel libraries (**CUDA Thrust, JAX `vmap`, NumPy, Pandas, Spark**) express computation over an ordered `Sequence<T>` without random mutation, evaluated by **Work** (total ops) and **Span** (longest serial dependency chain):

| Primitive | Semantic Definition | Parallel Condition & Work / Span |
| --- | --- | --- |
| **Map** | `map(f, seq)` applies pure `f :: a → b` to every element | Embarrassingly parallel: $O(N)$ work, $O(1)$ span |
| **Fold / Reduce** | Combines sequence via `f :: (b,a)→b` + associative combiner `comb :: (b,b)→b` | Balanced tree reduction: $O(N)$ work, $O(\log N)$ span |
| **Exclusive / Inclusive Scan** | All prefixes `a0 ⊕ … ⊕ ai` (`+` → prefix sum) | Doubling: $O(N\log N)$ work / $O(\log N)$ span · **Blelloch: $O(N)$ work / $O(\log N)$ span** |
| **Segmented Scan** | Independent scans over ragged sublists encoded with 1-bit start `flag[]` | Flattens nested `for X, for Y in X` into one regular pass |
| **Gather / Scatter** | `out[i] = data[idx[i]]` / `out[idx[i]] = data[i]` | HW gather (AVX2+), scatter (AVX-512), GPU native (costlier than contiguous) |
| **Filter / Sort / GroupBy** | Reshape/cluster irregular keys into contiguous segments | Enables lock-free bulk updates via regular passes |

## Parallel scan: Blelloch vs. multi-level hardware implementations

1. **Naive doubling scan (Hillis & Steele):** For step $d = 0 \dots \log_2 N - 1$, every element adds the value $2^d$ slots to its left. Span is $O(\log N)$, but work inflates to **$O(N \log N)$**—more total ops than sequential scan!
2. **Work-efficient exclusive scan (Blelloch):** Embeds a balanced binary tree in-place across two passes ($O(N)$ work, $O(\log N)$ span):
   ```text
   Up-Sweep (reduce):   for d = 0 .. lg(N)-1:  forall k by 2^(d+1):
                          a[k + 2^(d+1) - 1] += a[k + 2^d - 1]
   Down-Sweep (prefix): a[N - 1] = 0
                        for d = lg(N)-1 .. 0:  forall k by 2^(d+1):
                          tmp = a[k + 2^d - 1]
                          a[k + 2^d - 1]     = a[k + 2^(d+1) - 1]
                          a[k + 2^(d+1) - 1] = tmp + a[k + 2^(d+1) - 1]
   ```
3. **Matching the scan algorithm to every hardware tier:**
   - **2-core / small CPU hybrid:** Each core runs contiguous sequential scan on its half; Core 2 adds Core 1's total to its elements ($\approx 1.5\times$ sequential work, ideal spatial cache locality).
   - **Inside a 32-thread GPU warp (`scan_warp`):** Paradoxically, the **$O(N \log N)$ doubling scan** (5 `__syncwarp()` shift-add steps) *beats* Blelloch because Blelloch leaves most SIMD lanes masked off near the tree root and executes *more* dynamic warp instructions!
   - **Block scan (128–1024 elems):** Each warp runs `scan_warp` $\to$ lane 31 writes warp total to `bases[warp_id]` $\to$ `__syncthreads()` $\to$ Warp 0 scans `bases` $\to$ `__syncthreads()` $\to$ every warp $>0$ adds `bases[warp_id - 1]`.
   - **Grid scan ($\ge$ 1M elems, 3 kernel launches):** Launch 1 scans each 1024-elem block $\to$ Launch 2 scans per-block totals $\to$ Launch 3 adds block offsets back (recursive beyond ~1M).

![Work-efficient O(N) Blelloch parallel exclusive scan on 16 elements showing the binary-tree up-sweep reduction followed by the down-sweep prefix distribution.](../figures/08-work-efficient-scan.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 8, Slide 16).*

## Regularizing irregular problems: SpMV, particle binning & histograms

- **Segmented scan (Blelloch + flags):** Store ragged rows flat (`data = [1,2,3,4,5,6,7,8]`, `flag = [1,0,0,1,0,0,0,0]`). During up-sweep, only add when the right child's flag is `0` and OR flags upward; during down-sweep, reset the right child to `0` whenever `flag_original[k + 2^d] == 1` (segment start).
- **CSR Sparse Matrix–Vector Multiply (`y = Mx`):** (1) `Gather` $x[\text{cols}]$, (2) `Map` multiply `vals * gathered`, (3) build `flags` from `row_starts`, (4) inclusive `Segmented Scan (+)`, (5) extract each segment's final element. Zero thread divergence across uneven row lengths.
- **Scatter with collisions → Sort + Segmented Scan:** Sorting `(index, value)` pairs by `index`, marking segment starts where `index[i] != index[i-1]`, and running segmented scan with `atomicOp` eliminates atomic-lock contention completely.
- **GPU Uniform Grid Particle Binning (1M particles into 16 cells — 5 designs compared):**

| Approach | Parallelism | Synchronization / Contention | Key Verdict |
| --- | --- | --- | --- |
| **1. Per-particle + 1 global lock** | High (1M) | Catastrophic global lock serialization | Unusable |
| **2. Per-particle + per-cell locks** | High (1M) | Still bottlenecks under skewed particle clusters | Poor on real data |
| **3. Per-cell tasks (no locks)** | Tiny (16 tasks) | Zero locks, but **$16\times$ redundant scans** | Starves GPU |
| **4. Per-block partial grids + merge** | Medium | Fast `__shared__` local locks + merge pass | High SMEM cost ($N\times$) |
| **5. Data-parallel (`Map → Sort → Find Starts`)** | **Massive (1M)** | **Zero fine-grained locks** | **Winner on GPUs** (pays sort bandwidth) |

- **Parallel Histogram (`Map → Sort → Find Starts → Bin Sizes`):** Compute `bin_ids[i] = f(in[i])`, sort `bin_ids`, mark `bin_starts[bin_ids[i]] = i` where `bin_ids[i] != bin_ids[i-1]`, and compute bin counts by scanning forward past empty (`-1`) bins to the next non-empty start.

![Sparse matrix-vector multiplication (SpMV) lowered to five lock-free data-parallel steps: gather, element-wise multiply, row-start flag generation, inclusive segmented scan, and segment-end extraction.](../figures/08-spmv-segmented-scan.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 8, Slide 36).*

## Core insights

- **Turn irregular parallelism and fine-grained locks into regular multi-pass primitives:** Composing `map → sort → segmented scan` eliminates locks and branch divergence across millions of GPU threads.
- **Use only as much parallelism as the target hardware tier needs:** Expose sequential scan on 1 CPU core, $O(N\log N)$ doubling inside a 32-lane warp, and work-efficient/3-stage scans across blocks and grids.
- **Segmented scan is the universal flattener for nested irregularity:** Representing variable-length inner loops with a flat array + boundary flag vector unlocks full SIMD/GPU utilization.
- **Bandwidth is the price of multi-pass composition:** Because each sequence primitive streams data through DRAM with low arithmetic intensity, operator fusion (Thrust transform/zip iterators, JIT fusion) is critical to stay off the bandwidth floor.

*Based on Stanford CS149 Fall 2025 Lecture 8 (`slices/08_dataparallel.pdf`) and public Stanford Online recording (2023 L8).*
