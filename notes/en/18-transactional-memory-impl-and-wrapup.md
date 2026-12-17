# Transactional Memory (Part II): STM, HTM (RTM/TCC) & Course Wrap-Up

**CS149 Fall 2025 · Part IV (Coherence, Consistency & Synchronization)** · [中文版](../zh/18-transactional-memory-impl-and-wrapup.md)  
[Recording: 2023 L17 (TM II)](https://www.youtube.com/watch?v=Tbk1vnYLQqI) · [2023 L19 (Wrap-Up)](https://www.youtube.com/watch?v=J7v_ubArrno) · [Lecture slides](../../slices/18_transactionalmem.pdf) · [Course page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/wrapup/)

Review first: [Transactional memory (Part I)](17-transactional-memory-concepts.md), [Cache coherence](14-cache-coherence.md).

> **Main idea:** Pure **Software TM (STM)** incurs crippling single-thread read-barrier overhead ($1.8\text{–}5.6\times$), whereas **Hardware TM (HTM)** repurposes the **L1 cache** as a version buffer and **cache coherence** as a conflict detector for $<10\%$ overhead—yet practical best-effort HTM (**Intel Haswell RTM**) still requires a mandatory software lock fallback.

## Design-space map & Software Transactional Memory (STM)

Real TM implementations span all combinations of versioning and detection: **STM** — Sun TL2 (lazy + optimistic), MS OSTM (lazy + opt-R/pess-W), Intel McRT (eager + opt-R/pess-W or fully pessimistic); **HTM** — Stanford TCC (lazy + optimistic), MIT LTM / Intel VTM (lazy + pessimistic), Wisconsin LogTM (eager + pessimistic).

### Compiler lowering & runtime structures in STM

The compiler rewrites every `atomic { ... }` block into explicit runtime barriers (`tmTxnBegin()`, `tmRd(&a.z)`, `tmWr(&a.x, t1)`, `tmTxnCommit()`) and performs **function cloning** (emitting bare + instrumented copies for functions callable inside or outside transactions):
- **Transaction Descriptor (per thread):** Holds read-set, write-set, undo log / write buffer, and status.
- **Transaction Record (TxR, per datum):** One pointer-sized guard word storing either an unlocked **version timestamp** or a locked **owner pointer**. Mapped via object headers (Java/C#) or address-hashed tables (C/C++) at **object** (cheap, false conflicts), **word/field** (high concurrency, high overhead), or **cache-line** granularity.

![Mapping program objects and structs to STM Transaction Records (TxRs), comparing per-object embedded TxRs in managed languages against global hash tables for C and C++.](../figures/18-stm-txr-mapping.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 18, Slide 15).*

### Intel McRT STM walkthrough (eager versioning + optimistic reads + pessimistic writes)

A 32-bit TxR reserves the LSB as the writer-lock bit (`0` = locked, `1` = unlocked); a **global timestamp** increments by **2** on every writing commit:
1. **Optimistic read:** Read memory directly $\to$ check TxR is unlocked and $\text{ver} \le \text{local\_ts}$ (if not, revalidate the *entire* read-set against a fresh global-timestamp snapshot, aborting if any entry changed or is locked) $\to$ log in read-set.
2. **Pessimistic write:** Validate unlocked & $\text{ver} \le \text{local\_ts}$ $\to$ acquire TxR writer lock $\to$ record old value in undo log $\to$ **write in place**.
3. **Commit:** Atomically bump `global_ts += 2`; if concurrent commits happened since `local_ts`, revalidate read-set; release all write-set locks and stamp their TxRs with the new timestamp.
- **Torn-read prevention trace:** `X1` copies `foo={9,7}` into `bar={0,0}` while `X2` reads `(bar.x, bar.y)`. `X1` acquires `bar`'s TxR lock before its eager in-place write; `X2` observes `bar` locked and aborts/retries after `X1` commits (bumping `bar.hdr` from `5 → 7`)—guaranteeing `X2` sees `[0,0]` or `[9,7]`, never torn `[9,0]`.

### Why STM is slow — and compiler barrier decomposition

On `kmeans` and `vacation`, unoptimized STM adds **$1.8\times\text{–}5.6\times$** single-thread overhead—dominated by **read barriers** (most workloads read far more than they write), plus steep energy waste and prohibitive cost for **strong atomicity** (safe interaction with non-transactional code). **Compiler optimization:** decomposing monolithic `tmWr(&a.x, t1)` into `txnOpenForWrite(a); txnLog(&a.x); a.x = t1;` allows Common Subexpression Elimination (CSE) to hoist `txnOpenForWrite(a)` once across `a.x, a.y, a.z`, slashing single-thread tax to **$<40\%$** ($<30\%$ over locks)—better, yet still a steep baseline tax.

## Hardware Transactional Memory (HTM): cache + coherence = free TM

HTM achieves **$2\times\text{–}7\times$ speedups over STM**, stays within **$<10\%$ of sequential** on 1 thread, and scales nearly linearly out to 16 cores by exploiting two silicon facts:
1. **The L1 cache already buffers versions:** Dirty lines hold uncommitted speculative writes locally.
2. **Cache coherence already detects conflicts:** Adding two bits per L1 cache line—**`R` (read-set)** and **`W` (write-set)**—plus a **register checkpoint** at `Xbegin` turns existing coherence snoops into zero-overhead conflict checks:
   - Remote `BusRd` on local `W=1` $\Rightarrow$ RW conflict.
   - Remote `BusRdX` / `upgradeX` on local `R=1` or `W=1` $\Rightarrow$ WR / WW conflict $\Rightarrow$ **abort** (invalidate all `W=1` lines, gang-reset `R/W` bits, restore register checkpoint).
   - **Lazy-optimistic commit:** Request exclusive ownership (`upgradeX`) for `W`-lines $\to$ atomically **gang-reset all `R/W` bits** so `W`-lines become ordinary dirty `M` lines.

- **Intel Haswell RTM (Restricted Transactional Memory):** Exposes `xbegin <fallback>`, `xend`, `xabort`, tracking read/write sets inside L1. Because **any L1 eviction, syscall, page fault, context switch, or interrupt forces an abort**, progress is *not* guaranteed—programmers **must supply a fallback lock path** (Transactional Lock Elision).
- **Stanford TCC (Transactional Coherence & Consistency):** Replaces standard cache coherence with always-transactional execution: every instruction belongs to a transaction whose lazy-optimistic commit serializes globally and broadcasts its write-set to all cores (aborting any peer whose read-set overlaps).

![Hardware Transactional Memory (HTM) conflict detection and abort using per-cache-line R and W tracking bits, register checkpointing, and snooped upgradeX coherence invalidations.](../figures/18-htm-detect-abort.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 18, Slide 41).*

![3-tier Server (Vacation) scaling comparison showing HTM tracking close to ideal linear speedup and delivering 2x to 7x higher performance than Software Transactional Memory across 1 to 16 processors.](../figures/18-htm-vs-stm-scaling.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 18, Slide 42).*

## CS149 wrap-up: three enduring principles across all hardware scales

From mobile SoCs and AVX multi-core CPUs to H100/B100 GPUs, SambaNova RDUs, and thousand-node AI datacenters, CS149's abstractions (SPMD, data-parallel, fork-join, task graphs, transactions) all converge on three lasting engineering themes:

1. **Identify parallelism (and dependencies):** Restructure algorithms (Red-Black, Blelloch/segmented scan, implicit GEMM, FlashAttention) to expose abundant coherent work.
2. **Schedule efficiently:** Balance load (static vs. work-stealing) while minimizing synchronization, contention, and cache-coherence invalidations.
3. **Exploit locality & minimize data movement:** Keep state close across registers, SRAM/caches, HBM, and cluster interconnects—because moving bits dominates both time and energy at every scale.

*(Recommended Stanford follow-ons: **CS 217** HW Accelerators for ML, **CS/EE 282** Computer Systems Architecture, **CS 348K** Visual Computing Systems.)*

## Core insights

- **Per-access software instrumentation cannot match silicon:** STM's $2\text{–}5\times$ read-barrier penalty proves why fine-grained conflict tracking needs hardware cache-line support (`R`/`W` bits) to stay competitive with tuned locks.
- **Best-effort HTM optimizes the uncontended fast path, never replaces locks:** L1 capacity limits and OS interrupts guarantee aborts will happen, making a clean lock fallback mandatory in real systems like Intel RTM.
- **One unified physics governs the entire parallel stack:** From 8-wide AVX2 lanes and 32-wide CUDA warps to systolic arrays, MESI rings, and 3D-parallel AI clusters, efficiency always reduces to exposing coherent parallelism, overlapping asynchrony, and minimizing off-chip data movement.

*Based on Stanford CS149 Fall 2025 Lecture 18 (`slices/18_transactionalmem.pdf`) and public Stanford Online recordings (2023 L17 & L19).*
