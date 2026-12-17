# 锁实现、细粒度同步与无锁数据结构（ABA 与 Hazard Pointers）

**CS149 Fall 2025 · Part IV（一致性与同步）** · [English](../en/16-locks-and-lock-free.md)  
[课程录像：2023 L13](https://www.youtube.com/watch?v=GA1ObImqaMo) · [课程幻灯片](../../slices/16_finegrainedlock.pdf) · [课程主页](https://gfxcourses.stanford.edu/cs149/fall25/lecture/finegrainedsync/)

前置复习：[缓存一致性](14-cache-coherence.md)、[内存一致性模型](15-memory-consistency.md)。

> **核心主旨：** 设计可扩展自旋锁本质上是**缓存一致性工程问题**——从打爆总线的 **Test-and-Set** 演进至 S 态安静自旋的 **TTAS** 与公平 **Ticket Lock**；而释放共享数据结构并发度则依赖**手递手细粒度锁**，或同时攻克 **ABA** 与 **Use-After-Free** 陷阱的**无锁 CAS 数据结构**。

## 并发故障辨析与可扩展自旋锁演进

先区分三类进展失败：**死锁**（全员循环等待，需同时满足*互斥、占有且等待、不可抢占、循环等待*——如两线程互向对方已满队列压入任务）、**活锁**（线程不停忙碌重试/中止却无实质进展）、**饥饿**（整体在推进但个别线程长期拿不到资源）。

硬件在一致性缓存上提供原子指令：**Test-and-Set（`ts`）**、**Compare-and-Swap（x86 `lock cmpxchg` / `cmpxchg16b`）**与 **Load-Linked / Store-Conditional（ARM `LDREX`/`STREX`）**——其中 `SC` 仅在 `LL` 之后无任意一致性失效触及该缓存行时才成功。任何定制原子操作（`atomic_min`、`atomic_inc`）均可降级为 CAS 重试循环（C++11 `std::atomic<T>::compare_exchange_strong`）。

| 锁原语 | 实现机制 | 一致性总线流量 | 公平性与工程 verdict |
| --- | --- | --- | --- |
| **Test-and-Set（`TS`）** | `while (test_and_set(l) != 0);` | **每次轮询发 `BusRdX`**（$\sim O(P^3)$ 风暴） | 不公平；连持锁者解锁时都要在总线上被等待者饿死！ |
| **Test-and-Test-and-Set（`TTAS`）** | `while (*l != 0);`（**S 态**纯读自旋），见 `0` 再 `ts` | **持锁期零流量**；释放竞态 $O(P^2)$ | 不公平；高争用下比 TS 快出数个量级 |
| **Ticket Lock（取号锁）** | `my = atomic_inc(&next_ticket); while (my != now_serving);` | **每次释放 $O(P)$**（单次失效广播，无 RMW 风暴） | **天然 FIFO 公平**；仅占 2 个整型字段 |

![TTAS 自旋锁一致性总线流量时间线：等待核在本地 Shared 缓存副本上静默读自旋，仅在锁释放触发失效时才竞争 BusRdX。](../figures/16-ttas-coherence-traffic.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 16，Slide 24）。*

## 粗粒度锁 → 细粒度手递手锁

在有序链表上，无同步并发 `insert`/`delete` 会破坏 `prev->next` 或遗留指向已释放节点的悬垂指针。
1. **粗粒度单锁：** 整条 `List` 一把锁——正确性显然，但完全串行化不相交区段的操作。
2. **细粒度手递手锁（Hand-over-Hand Locking）：** 每个 `Node` 自带一把锁，遍历时**先锁 `cur` 再解 `prev`**（如攀岩者手递手交替抓握）：
   ```c
   // 手递手删除（简略）：严格 Head → Tail 加锁序彻底杜绝死锁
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
   - **为何无死锁：** 所有线程严格遵循从头到尾单向加锁序，循环等待不可能成立；不相交区间的删除（如同时删 `10` 与 `20`）真正并行。
   - **代价：** 每节点多占一个锁字，且遍历**每一跳**都付出加/解锁一致性写流量（折中方案：按节点块分片加锁）。

![有序链表细粒度手递手（锁耦合）加锁：T1 持有节点 (3, 5) 的同时 T0 可并发持有节点 (10, 11)，严格按头到尾顺序杜绝死锁。](../figures/16-hand-over-hand-locking.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 16，Slide 42）。*

## 无锁（Lock-Free）数据结构、ABA 与安全内存回收

阻塞算法中一旦持锁线程被抢占、缺页或崩溃，全体线程跟着停摆。**无锁（Lock-Free）**算法保证无论任何线程被挂起，**全系统在有限步内至少有一个线程取得进展**——但并不保证单个线程无饥饿，也不消除热点争用。

- **SPSC 队列（零原子 RMW！）：**
  - *有界环形缓冲：* 单生产者推进 `tail`、单消费者推进 `head`（`head == tail` 为空、`tail == (head-1) % N` 为满）——**无需任何 CAS 或锁**，仅需正确内存序（`acquire`/`release`）。
  - *无界链表队列：* 维护 `head`、`tail` 与 `reclaim`；仅由生产者分配节点并推动 `reclaim` 追赶 `head` 回收旧节点，彻底避免跨线程 `free()`。
- **无锁栈（以 `CAS(&s->top, old, new)` 实现 `push`/`pop`）：**
  - **陷阱 #1 —— ABA 问题：** `T0` 读出 `top = A`、`next = B` 后在 `CAS(&top, A, B)` 前挂起；此时 `T1` 弹出 `A`、弹出 `B`、压入 `D` 并复用节点地址重新压回 `A`（栈变为 `A → D → C`，`B` 已释放）。`T0` 恢复后见 `top == A` 令 `CAS` 成功并把 `top` 设为已释放的 `B`——**栈结构彻底损坏且 `D` 静默丢失！**
    - *解法：* 将 `(top, pop_count)` 连续打包并用**双字宽 CAS**（`cmpxchg8b` / `cmpxchg16b`）联合比较，任何弹出都会递增 `pop_count` 使过期 CAS 干净失败。
  - **陷阱 #2 —— Use-After-Free：** `T0` 读出 `old_top = s->top` 后、解引用 `old_top->next` 前，他核可能已弹出并 `free(old_top)` 导致崩溃。
    - *解法（**Hazard Pointers 风险指针**）：* 线程解引用前先向全局可见槽位公示 `hazard[tid] = old_top`；被弹出的节点暂挂线程私有 `retireList`，周期扫描仅释放**不被任何线程 `hazard` 指向**的节点。
- **无锁链表 `insert` vs. `delete`：** `insert_after` 仅需单次 `CAS(&prev->next, old_next, n)`，而并发 `delete(B)` + `insert_after(B, E)` 可能把 `E` 挂到已被摘链的 `B` 上导致丢失——工业实现需引入指针低位逻辑删除标记（Harris 2001）或回指链（Fomitchev 2004）。
- **工程权衡（Hunt 2011 实证）：** 在独占核心的 HPC 环境下，精调细粒度锁常追平甚至反超无锁实现且复杂度低得多；无锁真正大显身手的是**高超卖多线程服务**（数据库、Web 服务器），用以免疫抢占、优先级反转、锁护航与临界区缺页崩溃。

![无锁栈中的 ABA 经典缺陷：T0 在 CAS(A→B) 前暂停期间，T1 弹出 A、压入 D 并复用地址 A，导致 T0 的 CAS 误判成功并永久丢失节点 D。](../figures/16-aba-problem.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 16，Slide 55）。*

## 核心洞察

- **锁的扩展性由一致性失效数决定，而非指令数：** TTAS 虽然多执行纯读指令，却让等待核静静停在缓存 `S` 态零总线流量，高争用下完胜朴素 TS。
- **固定全局加锁序是根除死锁的利器：** 手递手头到尾顺序证明循环等待不可达，同时打开链表并发度。
- **单靠 CAS 永远写不出安全的动态无锁结构：** 凡涉及动态节点复用，必须同时攻克 **ABA（标签/DCAS）** 与 **延迟内存安全回收（Hazard Pointers / Epoch / RCU）**。
- **无锁换取的是抗抢占鲁棒性，而非消除争用：** 高争用 CAS 依然剧烈自旋冲刷缓存行，唯有阻塞风险不可接受时才值得引入其工程复杂度。

*基于 Stanford CS149 Fall 2025 Lecture 16（`slices/16_finegrainedlock.pdf`）与公开录像（2023 L13）整理。*
