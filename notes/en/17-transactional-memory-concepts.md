# Transactional Memory (Part I): Semantics, Composability & Design Space

**CS149 Fall 2025 · Part IV (Coherence, Consistency & Synchronization)** · [中文版](../zh/17-transactional-memory-concepts.md)  
[Recording: 2023 L16](https://www.youtube.com/watch?v=rFFf3WIJ7BA) · [Lecture slides](../../slices/17_transactionalmem.pdf) · [Course page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/transactions/)

Review first: [Locks, fine-grained sync & lock-free structures](16-locks-and-lock-free.md).

> **Main idea:** **Transactional Memory (TM)** elevates synchronization from imperative `lock`/`unlock` plumbing to declarative **`atomic { ... }`** blocks—delivering *coarse-lock simplicity with fine-lock scalability*, **failure atomicity**, and **composability**—structured around two orthogonal design axes: **data versioning** (eager vs. lazy) and **conflict detection** (pessimistic vs. optimistic).

## Between a lock and a hard place: four motivations for TM

Locks force an ugly trade-off: **coarse-grained locks** are easy to verify but serialize disjoint work; **fine-grained locks** scale on 16+ cores (measured on HashMap and balanced trees) but breed races, deadlocks, and hardware-specific tuning. **Transactional Memory** borrows database transactions to offer **declarative** synchronization (`atomic { ... }` states *what* must be atomic, just like `parallel_for` states *what* is parallel):

1. **Optimistic concurrency without false serialization:** In a shared binary tree, hand-over-hand locking down from root `1 → 2` forces a thread updating node `4` to stall behind a thread holding node `2` en route to node `3`. Under TM, Transaction A tracks `read-set={1,2,3}, write-set={3}` and Transaction B tracks `read-set={1,2,4}, write-set={4}`—zero RW/WW overlap, so **both commit concurrently** (only conflicting updates to the *same* node serialize). Hardware TM (Stanford **TCC**) matches or beats fine-grained locks on HashMap and balanced trees while reading like coarse-locked code.
2. **Failure atomicity:** With locks, any uncaught exception inside `transfer(A, B)` leaves partially mutated state or leaked locks unless every `catch` block implements manual undo logic. With `atomic { withdraw(A); deposit(B); }`, any exception simply **aborts the transaction**, rolling back all uncommitted writes automatically.
3. **Composability (solving inverted-order deadlock):** Two independently correct locked functions deadlock when composed as `transfer(A, B, 100)` on T0 vs. `transfer(B, A, 200)` on T1 (`lock(A)→lock(B)` vs. `lock(B)→lock(A)`). Avoiding deadlock demands a *global lock-ordering protocol* that destroys software modularity. With TM, nested `atomic` blocks compose cleanly: conflicting `transfer(A,B)` and `transfer(B,A)` serialize automatically, while disjoint `transfer(A,B)` and `transfer(C,D)` execute in parallel.
4. **Ease of use & performance portability:** Code like doubly-linked list `PushLeft` (updating 4 pointers across two sentinels) becomes a single `atomic { ... }` block that adapts automatically from 4 cores to 64 cores.

### Formal semantics & critical caveats (`atomic ≠ lock/unlock`)

A memory transaction extends single-address cache coherence to **sets of reads and writes**, providing **Atomicity** (all-or-nothing), **Isolation** (partial writes invisible until commit), and **Serializability** (commits appear in some global serial order). Three traps to never confuse:
- **Locks don't guarantee atomicity by themselves** (two threads holding *different* locks get zero mutual exclusion).
- **You cannot mechanically replace `lock`/`unlock` with `atomic { }`:** Locks are also used for cross-thread *signaling/ordering* (e.g., two threads setting flags and spinning on each other inside critical sections cannot both commit under transactional isolation).
- **TM does not fix broken block boundaries:** Splitting one logically atomic operation into `atomic { ptr = A; }` followed by `atomic { B = ptr->field; }` still permits another thread to set `ptr = NULL` in between (**atomicity violation**).

## The TM implementation design space

Every TM implementation tracks per-transaction **read-sets** and **write-sets** (at word, cache-line, or object granularity) and makes two orthogonal policy decisions:

### Axis 1 — Data versioning (where uncommitted writes live)

| Policy | Write `X ← 15` (old `10`) | Commit Cost | Abort Cost & Safety |
| --- | --- | --- | --- |
| **Eager (Undo Log)** | Overwrite `Mem[X] = 15` immediately; push `(X, 10)` to undo log | **Fast:** memory is already updated; discard log | **Slow:** replay undo log backward; crash mid-txn leaves torn memory |
| **Lazy (Write Buffer)** | Leave `Mem[X] = 10` untouched; buffer `(X, 15)` privately (reads check buffer first) | **Slower:** atomically flush write buffer to memory | **Fast & fault-safe:** simply discard private write buffer |

![Side-by-side comparison of Eager versioning (in-place memory update with an undo log for aborts) versus Lazy versioning (private write buffer flushed to memory only on commit).](../figures/17-tm-eager-vs-lazy-versioning.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 17, Slides 42–43).*

### Axis 2 — Conflict detection (when RW / WW conflicts are checked)

- **Pessimistic (per-access detection — check every load/store):** A *contention manager* resolves conflicts immediately (e.g., aggressive *writer-wins*). Four canonical interaction cases on `(T0, T1)`:
  1. *Disjoint sets:* both succeed.
  2. *Early detect & stall:* `T1` writes `A`, `T0` tries to read `A` $\to$ `T0` stalls until `T1` commits, avoiding an abort.
  3. *Early abort:* `T0` reads `A`, `T1` writes `A` $\to$ writer wins, `T0` aborts early without wasting further work.
  4. *Livelock hazard:* `T0` and `T1` alternate writes to `A`, endlessly aborting each other (**no guaranteed forward progress** without backoff/aging policies).
- **Optimistic (commit-time detection — check only at commit):** Committing transaction always wins:
  1. *Disjoint sets:* both commit.
  2. *Late abort:* `T1` writes `A` and commits first; `T0` (which read `A`) fails commit validation, aborts, and retries.
  3. *Non-overlapping commit:* `T0` reads `A` and commits before `T1` writes `A` $\to$ both succeed.
  4. **Forward progress guaranteed:** When `T0` and `T1` race to write `A`, whichever hits commit validation first **always commits**, breaking pessimistic livelock—at the cost of wasted speculative work and potential starvation of long transactions.

![Optimistic commit-time conflict detection across four concurrency cases illustrating when concurrent readers and writers commit cleanly, abort on commit validation, and guarantee forward progress.](../figures/17-tm-optimistic-detection.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 17, Slide 49).*

## Core insights

- **Declarative atomicity restores software composability:** Naming *what* must be atomic eliminates global lock-ordering hierarchies and makes library functions safely nestable.
- **TM generalizes cache coherence from 1 line to arbitrary read/write sets:** Optimistic concurrency extracts fine-grained parallelism automatically whenever read/write sets do not collide.
- **Versioning and conflict detection are independent trade-offs:** Eager vs. lazy trades commit speed against abort speed/safety; pessimistic vs. optimistic trades early work-saving against guaranteed forward progress.
- **Programmers still own transaction boundaries and side effects:** Splitting an invariant across two `atomic` blocks still races, and irreversible I/O or thread-to-thread signaling does not belong inside speculative transactions.

*Based on Stanford CS149 Fall 2025 Lecture 17 (`slices/17_transactionalmem.pdf`) and public Stanford Online recording (2023 L16).*
