# 性能优化（二）：局部性、通信、争用与 Roofline

**CS149 Fall 2025 · Part II（并行性能优化）** · [English](../en/06-locality-communication-and-contention.md)  
[课程录像：2023 L6](https://www.youtube.com/watch?v=Mhdny2JNhmc) · [课程幻灯片](../../slices/06_progperf2.pdf) · [课程主页](https://gfxcourses.stanford.edu/cs149/fall25/lecture/perfopt2/) · [Assignment 2](../../asst2/README.md)

前置复习：[性能优化（一）：负载均衡与调度](05-work-distribution-and-scheduling.md)。

> **核心主旨：** 通信是贯通整个**广义存储层级**（从 L1 缓存到多路 NUMA 与 InfiniBand 集群）的统一物理现象；要榨干并行机性能，必须靠**二维分块、缓存分块与循环融合**抬升**算术强度**、消除**伪通信流量**、用**非阻塞异步**重叠通信，并依靠 **Roofline 模型**与**高水位线实验**精准定性瓶颈。

## 共享地址空间互联、NUMA 与消息传递

### 共享地址空间底层互联微架构

- **环形总线（Intel Kaby Lake）：** 4 核 + 核显 + 4×2 MB L3 切片 + 系统代理经四条环（请求、监听、应答、32 B 数据）互联。核到 L3 的理论峰值（3.4 GHz 下 ~435 GB/s）仅当各核命中**本地 L3 切片**时可达——因此即便单路 CPU 内部也存在轻度 **NUMA**（远端 L3 切片多跳）。
- **交叉开关（Sun Niagara 2）：** 核心与 L2 Bank 全互联消除跳数争用，但交叉开关本身占据约 1 整颗核心的面积，随核数平方级膨胀难以扩展。
- **多路 NUMA：** 每个 Socket 挂载本地内存控制器与 DRAM，跨路访问须经过 QPI/UPI 互联，延迟飙升、带宽骤降。

![多路 NUMA 共享内存硬件架构：各插槽挂载本地内存控制器并通过互联相连，导致不同核心访问同一地址的延迟与带宽并不一致。](../figures/06-numa-architecture.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 6，Slide 8）。*

### 显式消息传递（`send` / `recv`）与避开死锁

无硬件共享内存的集群上，每个 Rank 持有**私有地址空间**，通过显式 `send(buf, bytes, dst, tag)` / `recv(buf, bytes, src, tag)` 交换边界**幽灵行（Ghost Rows）**，归约、标志与屏障均承载于消息之上。

- **同步阻塞死锁陷阱：** 阻塞式 `send` 需等对端匹配 `recv`。若所有 Rank 齐先调 `send` 再调 `recv`，全集群立即死锁。解法一（阻塞）：**打破对称性**——偶数 Rank 先 `sendDown/recvDown` 再 `sendUp/recvUp`，奇数 Rank 先 `recvUp/sendUp` 再 `recvDown/sendDown`（阶梯调度，但仍串行等待通信）。
- **解法二（非阻塞异步重叠）：** `isend`/`irecv` 立即返回句柄（`checksend`/`wait` 完成前不得改写缓冲区）。进程在异步收发边界幽灵行的同时**并行计算内部网格行**，将通信延迟彻底隐藏在算力背后。

## 固有通信 vs. 伪通信与四大局部性杠杆

将任何一次访存都视为沿广义存储层级向外逐级探寻：`寄存器 → 本地 L1 → 本地 L2 → 邻核 L2 → 共享 L3 → 本地 DRAM → 远端 DRAM（1 跳）→ 远端节点（N 跳）`。

1. **固有通信（由任务分配几何形状决定）：** 对 $P$ 处理器上的 $N\times N$ 网格：
   - **一维交错行条带：** 每行邻居都在他核 $\implies \text{AI} \propto N/P$（极差）。
   - **一维连续行块：** 计算 $N^2/P$，边界 2 行 $2N \implies \text{AI} \propto N/P$。
   - **二维方阵分块（$\sqrt{P}\times\sqrt{P}$）：** 计算 $N^2/P$，4 条边 $4N/\sqrt{P} \implies$ **$\text{AI} \propto N/\sqrt{P}$**（渐近 $O(\sqrt{P})$ 优势！）。
2. **伪通信（Artifactual，由缓存硬件强加）：**
   - **缓存行最小传输粒度：** 读 1 个 4 B 浮点数会搬整条 64 B 行（跨步访问放大 $16\times$）。
   - **写分配（Write-Allocate）：** 覆写整条缓存行前须先把旧行从内存*读*入缓存再写回（$2\times$ 流量）。
   - **容量缺失（网格扫描推演）：** 4 元素缓存行、24 元素（6 行）缓存下，按行优先扫完第 $r$ 行后，第 $r-1$ 行已被驱逐，导致**每 4 个输出被迫触发 3 次缓存行加载**。改用**循环分块（Loop Tiling）**令 $B\times B$ 子块驻留缓存，流量骤降至 **每 6 个输出 2 次加载（节省 $2.25\times$ 带宽）**。
3. **循环融合（Loop Fusion）：** `E = D + (A + B) * C` 若拆成三次数组库调用（`add → mul → add`），中间结果 `tmp1`、`tmp2` 往返 DRAM，算术强度仅 $\text{AI} = 1/3$；融合为单循环后升至 **$\text{AI} = 3/5$**——这正是 `torch.compile`、JAX 与 Halide 的存在根基。
4. **同地部署与避开争用：** 将共享数据的线程同核/同 NUMA 节点调度，令“通信”留在 L1/L2；面对热点排队争用（答疑排队比喻），采用**树形归约**（$O(\log P)$ 深度取代 $O(P)$）与**分布式工作窃取队列**化解。

![N×N 网格的二维分块划分：每核通信量按 N/sqrt(P) 次线性增长，算术强度显著优于一维行条带划分。](../figures/06-inherent-comm-2d-blocking.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 6，Slide 34）。*

## 性能诊断工具箱：Roofline、高水位线实验与扩展陷阱

$$
\boxed{
\text{可达吞吐量（FLOP/s）} = \min\!\Big(\text{峰值算力},\;\; \text{峰值内存带宽} \times \text{算术强度}\Big)
}
$$

- **先测量再优化的标准流程：**
  1. 先写出最简并行版，用硬件性能计数器（**Intel PCM、VTune、PAPI**——切勿轻信 OS `% CPU`）抓底数。
  2. 执行**四项高水位线对照探针**框定瓶颈上限：
     - *人为增加纯算术：* 耗时随运算量线性上升 $\implies$ **算力受限**。
     - *删去算术保留访存：* 耗时几乎不降 $\implies$ **带宽受限**。
     - *将所有访存重定向到 `A[0]`：* 测出局部性优化的理论加速天花板。
     - *临时剥离所有锁/原子操作：* 测出同步优化的理论加速天花板。
  3. 在 **Roofline** 图上同时标出标量/SIMD 顶棚与各级缓存/DRAM 带宽斜坡，一眼定位真实硬件墙。
- **固定规模强扩展陷阱（SGI Origin 2000 案例）：** 加速比分母必须是*最优串行算法*。问题**过小**（32 核跑 $258\times 258$）令 $N/\sqrt{P}$ 萎缩使通信淹没计算；问题**单核缓存装不下但 $P$ 核总缓存刚好装下**会产生虚幻的**超线性加速**。务必结合**弱扩展**（问题规模随 $P$ 增长）交叉验证。

![Roofline 性能模型（Williams 等）：以算术强度为横轴，清晰划分带宽斜坡与标量/SIMD 算力顶棚对应的优化区域。](../figures/06-roofline-model.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 6，Slide 56）。*

## 核心洞察

- **一套局部性法则统御缓存、NUMA 与集群网络：** 广义层级每向外一层都伴随更高延迟与更低带宽，分块、融合与同地部署在 L1 与 InfiniBand 上同等有效。
- **划分几何决定渐近可扩展性：** 从一维行条带切到二维方阵块将通信/计算比增速从 $O(P/N)$ 压至 $O(\sqrt{P}/N)$。
- **过度模块化天然损害算术强度：** 逐个发射细碎数组/张量算子会把中间值反复刷向 DRAM，算子融合是带宽受限硬件的必选项。
- **先诊断，后重构：** 5 分钟高水位线探针与 Roofline 定位，能避免在被 DRAM 锁死的核函数里徒劳折腾向量指令。

*基于 Stanford CS149 Fall 2025 Lecture 6（`slices/06_progperf2.pdf`）与公开录像（2023 L6）整理。*
