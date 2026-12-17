# Implementing Locks, Fine-Grained Synchronization & Lock-Free Structures

**CS149 Fall 2025 · Part IV (Coherence, Consistency & Synchronization)** · [中文版](../zh/16-locks-and-lock-free.md)  
[Recording: 2023 L13](https://www.youtube.com/watch?v=GA1ObImqaMo) · [Lecture slides](../../slices/16_finegrainedlock.pdf) · [Course page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/finegrainedsync/)

Review first: [Cache coherence](14-cache-coherence.md), [Memory consistency](15-memory-consistency.md).

> **Main idea:** Implementing scalable spinlocks is fundamentally a **cache-coherence engineering problem**—evolving from bus-flooding **Test-and-Set** to S-state spinning **TTAS** and FIFO **Ticket Locks**—while unlocking concurrent data-structure throughput demands **hand-over-hand fine-grained locking** or **lock-free CAS algorithms** fortified against **ABA** and **use-after-free** bugs.

## Concurrency hazards & building scalable spinlocks

Distinguish three progress failures: **deadlock** (all threads stuck in circular wait—requires *mutual exclusion, hold-and-wait, no preemption, circular wait*, e.g., two threads pushing to each other's full queues), **livelock** (threads stay active retrying/aborting with zero net progress), and **starvation** (system progresses overall, one thread never wins).

Hardware exposes atomic primitives on coherent caches: **Test-and-Set (`ts`)**, **Compare-and-Swap (`lock cmpxchg` / `cmpxchg16b` on x86)**, and **Load-Linked / Store-Conditional (`LDREX`/`STREX` on ARM)**—where `SC` succeeds only if no coherence invalidation touched the reserved cache line since `LL`. Any custom atomic (`atomic_min`, `atomic_inc`) reduces to a CAS loop (`std::atomic<T>::compare_exchange_strong`).

| Lock Primitive | Implementation Mechanism | Coherence Traffic | Fairness & Verdict |
| --- | --- | --- | --- |
| **Test-and-Set (`TS`)** | `while (test_and_set(l) != 0);` | **`BusRdX` on every poll** ($\sim O(P^3)$ storm) | Unfair; traffic starves even the lock holder trying to unlock! |
| **Test-and-Test-and-Set (`TTAS`)** | `while (*l != 0);` (plain read in **S** state), then `ts(l)` | **0 traffic while held**; $O(P^2)$ release race | Unfair; massive speedup over TS under contention |
| **Ticket Lock** | `my = atomic_inc(&next_ticket); while (my != now_serving);` | **$O(P)$ per release** (1 invalidation, no RMW storm) | **FIFO fair** by construction; low storage (2 ints) |

![Test-and-test-and-set (TTAS) lock coherence traffic timeline: waiting processors spin silently on local shared cache copies until lock release invalidates the line.](../figures/16-ttas-coherence-traffic.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 16, Slide 24).*

## Coarse locking → fine-grained hand-over-hand locking

On a sorted linked list, unsynchronized concurrent `insert`/`delete` corrupt `prev->next` or leave dangling pointers to freed nodes.
1. **Coarse-grained lock:** One lock on `List`—trivial correctness, zero concurrency on disjoint list segments.
2. **Fine-grained hand-over-hand locking:** One lock per `Node`; traversal locks `cur` **before** unlocking `prev` (like a climber moving hand-over-hand):
   ```c
   // Hand-over-hand delete (abbreviated): strict Head → Tail order prevents deadlock
   lock(list->lock); prev = list->head; lock(prev->lock); unlock(list->lock);
   cur = prev->next; if (cur) lock(cur->lock);
   while (cur) {
       if (cur->value == val) {
           prev->next = cur->next;
           unlock(prev->lock); unlock(cur->lock); delete cur; return;
       }
       Node* old = prev; prev = cur; cur = cur->next;
       unlock(old->lock); if (cur) lock(cur->lock);
   }
   unlock(prev->lock);
   ```
   - **Why deadlock-free:** Every thread acquires node locks strictly in head-to-tail order, making circular wait impossible. Disjoint operations (e.g., deleting `10` and `20` simultaneously) proceed in parallel.
   - **Costs:** Lock word per node, plus coherence write traffic (`lock`/`unlock`) at *every single hop* during traversal (middle ground: lock chunks of nodes).

![Fine-grained hand-over-hand (lock coupling) traversal on a sorted linked list allowing Thread 1 and Thread 0 to concurrently lock adjacent pairs (3, 5) and (10, 11) in strict head-to-tail order.](../figures/16-hand-over-hand-locking.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 16, Slide 42).*

## Lock-free (non-blocking) data structures, ABA & memory reclamation

Blocking algorithms halt everyone if a lock holder is preempted, page-faults, or crashes. A **lock-free** algorithm guarantees **system-wide progress** (some thread always finishes in finite steps) regardless of thread stalls—though it does *not* guarantee starvation-freedom or eliminate contention.

- **SPSC queues (no atomic RMW needed!):**
  - *Bounded ring buffer:* Producer updates `tail`, consumer updates `head` (`head == tail` empty, `tail == (head-1) % N` full)—requires **zero CAS/locks**, only memory ordering (`acquire`/`release`).
  - *Unbounded linked list:* Maintains `head`, `tail`, and `reclaim`; producer alone allocates nodes and walks `reclaim` up to `head` to delete consumed nodes—avoiding cross-thread `free()`.
- **Lock-free stack (`push`/`pop` via `CAS(&s->top, old, new)`):**
  - **Bug #1 — The ABA Problem:** `T0` reads `top = A`, `next = B`, then pauses before `CAS(&top, A, B)`. Meanwhile `T1` pops `A`, pops `B`, pushes `D`, mutates and re-pushes `A` (stack is now `A → D → C`, `B` is freed). `T0` resumes; `top == A` holds, so `CAS` succeeds and sets `top = B`—**corrupting the stack and losing `D`!**
    - *Fix:* Store `(top, pop_count)` contiguously and use **Double-Wide CAS** (`cmpxchg8b` / `cmpxchg16b`) so ABA bumps `pop_count` and causes `T0`'s CAS to fail cleanly.
  - **Bug #2 — Use-After-Free:** Between reading `old_top = s->top` and dereferencing `old_top->next`, another thread pops and frees `old_top`, crashing `T0`.
    - *Fix (**Hazard Pointers**):* Each thread publishes `hazard[tid] = old_top` before dereferencing. Popped nodes enter a thread-local `retireList`; periodic reclamation deletes only retired nodes not pointed to by *any* thread's hazard pointer.
- **Lock-free linked-list `insert` vs. `delete`:** `insert_after` uses one `CAS(&prev->next, old_next, n)`, whereas concurrent `delete(B)` + `insert_after(B, E)` can orphan `E` on unlinked `B`—requiring logical deletion via marked pointer bits (Harris 2001) or back-links (Fomitchev 2004).
- **When is lock-free actually worth it (Hunt 2011)?** On dedicated HPC machines where you own every core, tuned fine-grained locks often match or beat lock-free structures with far lower complexity. Lock-free shines in **oversubscribed multi-threaded systems** (databases, web servers) vulnerable to preemption, priority inversion, lock convoying, and faults inside critical sections.

![The ABA problem in a lock-free stack: while Thread 0 pauses before CAS(A to B), Thread 1 pops A, pushes D, and reuses address A, causing Thread 0's CAS to succeed and corrupt the stack by losing D.](../figures/16-aba-problem.png)

*Captured from Stanford CS149 Fall 2025 slides (Lecture 16, Slide 55).*

## Core insights

- **Lock performance is governed by coherence invalidations, not instruction count:** TTAS executes extra loads yet crushes naive TS by keeping spinning cores quietly in cache state `S`.
- **Order lock acquisitions strictly to outlaw deadlock:** Head-to-tail hand-over-hand traversal proves circular wait impossible while unlocking fine-grained list concurrency.
- **CAS alone never builds a safe dynamic lock-free structure:** Every pointer-based lock-free algorithm must jointly solve **ABA** (version tags / DCAS) and **safe memory reclamation** (hazard pointers / epochs / RCU).
- **Lock-free buys preemption resilience, not zero contention:** High-contention CAS retry loops still thrash cache lines; reach for lock-free when blocking hazards justify the engineering cost.

*Based on Stanford CS149 Fall 2025 Lecture 16 (`slices/16_finegrainedlock.pdf`) and public Stanford Online recording (2023 L13).*
