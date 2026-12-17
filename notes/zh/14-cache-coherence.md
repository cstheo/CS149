# 缓存一致性：SWMR、MSI/MESI、目录协议与伪共享

**CS149 Fall 2025 · Part IV（一致性与同步）** · [English](../en/14-cache-coherence.md)  
[课程录像：2023 L11](https://www.youtube.com/watch?v=lrCfG2CPDEw) · [课程幻灯片](../../slices/14_coherence.pdf) · [课程主页](https://gfxcourses.stanford.edu/cs149/fall25/lecture/cachecoherence/)

前置复习：[性能优化（二）：局部性与通信](06-locality-communication-and-contention.md)。

> **核心主旨：** 各核心私有写回缓存对同一地址产生多份副本，酿成**缓存一致性问题**（这是*硬件副本问题*，软件加锁绝无用处）；硬件依靠 **MSI/MESI 监听协议**或**目录协议**守住**单写多读（SWMR）**不变量，而缓存行粒度的一致性会反过来以**伪共享**形态反噬软件性能。

## 为何一致性是硬件职责及形式化不变量

考虑 `int X = 0` 在四核私有写回缓存且**无一致性协议**下的轨迹：
`P1 读 X`（缺失 → 0）$\to$ `P2 读 X`（缺失 → 0）$\to$ `P1 写 X←1`（P1$=1, mem=0）$\to$ `P3 读 X`（缺失 → 0）$\to$ `P3 写 X←2`（P3$=2）$\to$ **`P2 读 X`（缓存命中 → 读到过期旧值 `0`！）** $\to$ `P1 驱逐 X`（写回 `1` 覆盖内存，彻底丢失 `2`）。即便外层加互斥锁也**无法修复**——锁只串行化线程，管不到过期的私有缓存副本。

**形式化定义：** 存储系统满足**一致性（Coherence）**，当且仅当对**每一个独立地址 `X`** 均存在假想全局串行序，满足 ① 各核对 `X` 的操作保持自身程序序；② 每次读均返回该序中最近一次写的值。硬件通过两条不变量在交替周期（Epoch）上等价落实：
1. **SWMR（Single-Writer, Multiple-Reader）：** 任意时刻，每条缓存行要么处于**读写独占期**（恰有 1 个写者），要么处于**只读共享期**（0 个或多个读者）。
2. **数据值 / 写序列化不变量：** 每个周期伊始可见的值，恒等于上一读写周期结束时的最新值。

*（单一全局共享缓存如 Niagara 2 的交叉开关共享 L2 虽天然无副本，但受限于热点争用与平方级交叉开关面积。）*

## 监听协议（MSI → MESI）与可扩展目录协议

共享总线上每个缓存控制器同时响应两路事件：本核请求（`PrRd`、`PrWr`）与总线监听事务（`BusRd` 读共享副本、`BusRdX` 独占意图读并使他核失效、`BusWB` 脏行写回）。*（朴素写直达 + 广播失效虽正确，但每次写都打向 DRAM，带宽不可接受；现代 CPU 一律采用写回失效协议。）*

### MSI 与 MESI 状态迁移表

| 缓存行状态 | 语义含义 | 状态迁移（`事件 / 总线动作`） |
| --- | --- | --- |
| **I（Invalid）** | 无效 / 未命中 | `PrRd（无共享者）/ BusRd` $\to$ **E** · `PrRd（已共享）/ BusRd` $\to$ **S** · `PrWr / BusRdX` $\to$ **M** |
| **E（Exclusive）** | 干净且**唯一副本**（MESI） | **`PrWr / --`（静默升级！）$\to$ M** · 监听 `BusRd` $\to$ **S** · 监听 `BusRdX` $\to$ **I** |
| **S（Shared）** | 干净，$\ge 1$ 核共享 | `PrRd` 命中 · `PrWr / BusRdX`（升级并令他核失效）$\to$ **M** · 监听 `BusRdX` $\to$ **I** |
| **M（Modified）** | 脏且**唯一所有者**（内存过期） | `PrRd/PrWr` 命中 · 监听 `BusRd / BusWB`（冲刷给内存/对端）$\to$ **S** · 监听 `BusRdX / BusWB` $\to$ **I** |

- **地址 `x` 上的 MSI 完整轨迹：** `P1 读`（`BusRd`，内存供数，P1→S）$\to$ `P3 读`（`BusRd`，P3→S）$\to$ `P3 写`（`BusRdX`，P1→I，P3→M）$\to$ `P1 读`（`BusRd`，P3 冲刷并降级 M→S，P1 从 P3 缓存得数进入 S）$\to$ `P1 读`（本地命中）$\to$ `P2 写`（`BusRdX`，P1/P3→I，P2→M）。
- **MESI 新增 `E` 状态的价值：** 在 MSI 中，对*线程私有*变量做“先读后写”被迫消耗**两次**总线事务（`BusRd` `I→S` + `BusRdX` `S→M`）。MESI 在读缺失时探测总线共享信号线，若无他核应答则直接进入 **E**，随后的 `E→M` 写入完全**静默（零总线流量）**。

![完整 MESI 写回失效协议状态迁移图：实线表示本地处理器事件、红虚线表示总线监听事务，核心优化为无总线流量的 E→M 静默升级。](../figures/14-mesi-state-diagram.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 14，Slide 35）。*

### 突破广播瓶颈：目录一致性（Directory Coherence）

每条 `BusRd`/`BusRdX` 全核广播在数十核以上迅速打爆总线。**目录协议**为每条缓存行维护持有者位图，仅向真实持有核发送**点对点单播失效**。**Intel Core i7** 直接将**包含式共享 L3**（$P\text{ 核} \times M\text{ L3 行}$）作为环形总线上的集中式目录——由于任意 L2 缓存行必在 L3 中，L3 标签天然序列化该行的一切一致性事务。

![Intel Core i7 目录式缓存一致性架构：环形互联上的包含式共享 L3 充当序列化点与目录，仅向持有副本的 L2 单播失效消息。](../figures/14-core-i7-directory-coherence.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 14，Slide 37）。*

## 一致性性能税与伪共享（False Sharing）

多核一致性显着抬高 AMAT（Xeon 5500 实测：L1 ~4 周期、L2 ~10、L3 未共享 ~40、**他核共享 L3 ~65**、**他核已修改 L3 ~75**、本地 DRAM ~120、远端 NUMA DRAM ~400）。

**伪共享**指不同核心高频改写**逻辑上毫无关系**的变量，却因它们同居一条 64 B 缓存行而持续引发 `BusRdX` 失效乒乓：

```c
// 差：4 核 8 线程狂增相邻 int → 耗时 14.2 s
int counter[NUM_THREADS];

// 优：每线程计数器按 64 B 缓存行填充对齐 → 耗时 4.7 s（快 ~3×！）
struct alignas(64) PaddedCounter { int val; };
```

- **缓存行宽度权衡（Culler/Singh/Gupta，1 MB 缓存）：** 行宽从 8 B 增至 256 B 可靠空间局部性压低冷缺失与容量缺失，但会在基数排序（Radix Sort）等细粒度写密集应用中**急剧放大伪共享缺失**。

![伪共享（False Sharing）示意图：P1 与 P2 写入逻辑上独立却落在同一缓存行内的不同地址，引发纯粹的伪通信缓存行乒乓。](../figures/14-false-sharing.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 14，Slide 43）。*

## 核心洞察

- **一致性解决硬件副本，锁建立在一致性之上：** 软件互斥锁无法拯救过期缓存副本，反而依赖底层缓存一致性传递锁字更新。
- **MESI 消除私有数据的冗余升级：** 分离干净独占（`E`）与共享（`S`），令占代码绝大多数的线程私有“先读后写”节省一半总线事务。
- **目录以单播替代广播，非一致互连则把责任上移给软件：** 包含式 L3 目录支撑现代多核 CPU 扩展，而跨主机 CXL 内存池与 GPU 常直接放弃硬件一致性，转由系统软件管理显式同步或弱一致协议。
- **高频写每线程状态务必缓存行对齐（`alignas(64)` / `std::hardware_destructive_interference_size`）：** 伪共享是纯伪通信流量，常在不经意间吞噬 $3\times$ 以上吞吐。

*基于 Stanford CS149 Fall 2025 Lecture 14（`slices/14_coherence.pdf`）与公开录像（2023 L11）整理。*
