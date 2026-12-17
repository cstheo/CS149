# Cache Coherence: SWMR, MSI/MESI, Directories & False Sharing

**CS149 Fall 2025 · Part IV (Coherence, Consistency & Synchronization)** · [中文版](../zh/14-cache-coherence.md)  
[Recording: 2023 L11](https://www.youtube.com/watch?v=lrCfG2CPDEw) · [Lecture slides](../../slices/14_coherence.pdf) · [Course page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/cachecoherence/)

Review first: [Perf optimization II: locality & communication](06-locality-communication-and-contention.md).

> **Main idea:** Private per-core write-back caches replicate memory, creating the **cache coherence problem** (a *hardware replication* bug that software locks cannot fix); hardware maintains **Single-Writer, Multiple-Reader (SWMR)** via **MSI/MESI** snooping or **directory** protocols—whose cache-line granularity leaks back into software performance as **false sharing**.

## Why coherence is a hardware problem & formal invariants

Consider `int X = 0` across 4 cores with private write-back caches and **no coherence protocol**:
`P1 load X` (miss → 0) $\to$ `P2 load X` (miss → 0) $\to$ `P1 store X←1` (P1$=1, mem=0) $\to$ `P3 load X` (miss → 0) $\to$ `P3 store X←2` (P3$=2) $\to$ **`P2 load X` (cache HIT → returns stale `0`!)** $\to$ `P1 evicts X` (writes back `1` to mem, losing `2`). Wrapping accesses in mutexes does **not** fix this—locks serialize threads, never replicated cache lines.

**Formal definition:** A memory system is **coherent** iff for **every individual address `X`**, there exists a hypothetical serial order of all operations on `X` such that (1) each core's operations appear in program order, and (2) every read returns the value of the most recent write in that order. Hardware enforces this via two invariants across alternating epochs:
1. **SWMR (Single-Writer, Multiple-Reader):** At any instant, a line is either in a **read-write epoch** (exactly 1 writer) or a **read-only epoch** (0 or more readers).
2. **Data-value / write serialization:** The value visible at the start of any epoch equals the value at the end of the previous read-write epoch.

*(A single monolithic shared cache—like Niagara 2's crossbar-connected L2—trivially avoids replication, but suffers contention and quadratic crossbar area.)*

## Snooping protocols (MSI → MESI) & scalable directories

On a broadcast bus, every cache controller reacts to two event streams: local processor ops (`PrRd`, `PrWr`) and snooped bus transactions (`BusRd` = read shared copy, `BusRdX` = read-for-ownership invalidating other caches, `BusWB` = dirty write-back). *(Naive write-through + invalidate works but wastes DRAM bandwidth on every store; real CPUs use write-back invalidation protocols.)*

### MSI & MESI state transitions

| State | Meaning | Transitions (`Event / Bus Action`) |
| --- | --- | --- |
| **I (Invalid)** | Not present | `PrRd (no sharer) / BusRd` $\to$ **E** · `PrRd (shared) / BusRd` $\to$ **S** · `PrWr / BusRdX` $\to$ **M** |
| **E (Exclusive)** | Clean, **sole** copy (MESI) | **`PrWr / --` (silent upgrade!) $\to$ M** · Snooped `BusRd` $\to$ **S** · Snooped `BusRdX` $\to$ **I** |
| **S (Shared)** | Clean, $\ge 1$ caches | `PrRd` hit · `PrWr / BusRdX` (upgrade invalidates others) $\to$ **M** · Snooped `BusRdX` $\to$ **I** |
| **M (Modified)** | Dirty, **sole** owner (mem stale) | `PrRd/PrWr` hit · Snooped `BusRd / BusWB` (flush to mem/peer) $\to$ **S** · Snooped `BusRdX / BusWB` $\to$ **I** |

- **Worked MSI trace on address `x`:** `P1 read` (`BusRd`, P1→S from mem) $\to$ `P3 read` (`BusRd`, P3→S) $\to$ `P3 write` (`BusRdX`, P1→I, P3→M) $\to$ `P1 read` (`BusRd`, P3 flushes & downgrades M→S, P1→S from P3's cache) $\to$ `P1 read` (local hit) $\to$ `P2 write` (`BusRdX`, P1/P3→I, P2→M).
- **Why MESI's `E` state matters:** In MSI, loading and then modifying a *thread-private* variable costs **two** bus transactions (`BusRd` `I→S` + `BusRdX` `S→M`). MESI checks the bus's shared-line wire on a read miss; if no other cache responds, the line loads into **E**, making the subsequent `E→M` write completely **silent** (zero bus traffic).

![Complete MESI write-back invalidation state transition diagram showing processor actions (solid arrows) and snooped bus transactions (red dashed arrows), including the silent E-to-M upgrade.](../figures/14-mesi-state-diagram.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 14, Slide 35).*

### Scaling beyond broadcast: directory-based coherence

Broadcasting every `BusRd`/`BusRdX` saturates interconnects past tens of cores. A **directory** maintains per-line presence bits tracking *which* caches hold each line so invalidations travel **point-to-point (unicast)**. **Intel Core i7** uses its **inclusive shared L3 cache** ($P\text{ cores} \times M\text{ L3 lines}$) as a ring-connected directory—because every L2 line is guaranteed present in L3, L3 tags serialize coherence actions without broadcasts.

![Directory-based cache coherence in Intel Core i7 where the inclusive shared L3 cache over a ring interconnect tracks sharer bits and unicasts coherence messages only to L2 caches holding the line.](../figures/14-core-i7-directory-coherence.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 14, Slide 37).*

## Coherence performance cost & false sharing

Coherence adds communication misses to multiprocessor AMAT (Xeon 5500 latencies: L1 ~4 cyc, L2 ~10, L3 unshared ~40, **L3 shared elsewhere ~65**, **L3 modified elsewhere ~75**, local DRAM ~120, remote NUMA DRAM ~400).

**False sharing** occurs when two cores write *completely independent* variables that happen to sit on the same 64-byte cache line—causing endless `BusRdX` ping-ponging with zero logical sharing:

```c
// BAD: 8 threads on 4 cores incrementing adjacent ints → 14.2 s
int counter[NUM_THREADS];

// GOOD: pad each thread's counter to a full 64-byte cache line → 4.7 s (~3× faster!)
struct alignas(64) PaddedCounter { int val; };
```

- **Cache-line size trade-off (Culler/Singh/Gupta, 1 MB cache):** Growing line size from 8 B $\to$ 256 B cuts cold and capacity misses via spatial locality, but **sharply inflates false-sharing misses** in fine-grained write-heavy apps like Radix Sort.

![False sharing diagram illustrating two processors writing disjoint array elements that reside within the same cache line, causing purely artifactual coherence ping-pong.](../figures/14-false-sharing.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 14, Slide 43).*

## Core insights

- **Coherence solves hardware replication; locks sit above it:** Software locks never fix stale private cache copies—they depend on underlying cache coherence to observe updated lock words.
- **MESI eliminates wasted upgrades on private data:** Separating clean-exclusive (`E`) from shared (`S`) cuts bus traffic in half for the dominant load-then-store pattern on thread-local memory.
- **Directories replace broadcast with unicast—and non-coherent fabrics push coherence to software:** Inclusive L3 directories scale CMPs, while cross-host CXL pods and GPUs often drop hardware coherence entirely, requiring explicit software consistency (e.g., Close-to-Open or explicit flushes).
- **Pad per-thread mutable state (`alignas(64)` / `std::hardware_destructive_interference_size`):** False sharing is pure artifactual coherence traffic that silently destroys multi-core scaling by $3\times$+.

*Based on Stanford CS149 Fall 2025 Lecture 14 (`slices/14_coherence.pdf`) and public Stanford Online recording (2023 L11).*
