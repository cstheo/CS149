# 并行化思维流程：分解、分配、编排与映射

**CS149 Fall 2025 · Part I（CPU 架构与并行抽象）** · [English](../en/04-parallel-programming-basics.md)  
[课程录像：2023 L4](https://www.youtube.com/watch?v=0-ztm8SKq70) · [课程幻灯片](../../slices/04_progbasics.pdf) · [课程主页](https://gfxcourses.stanford.edu/cs149/fall25/lecture/thoughtprocess/) · [Assignment 1](../../asst1/README.md)

前置复习：[现代多核架构（下）与 ISPC](03-multicore-bandwidth-and-ispc.md)。

> **核心主旨：** 将串行问题转化为可扩展并行程序遵循四个清晰阶段——**分解、分配、编排与映射**——受制于 **Amdahl 定律**的硬天花板；面对数据依赖时，真正破局往往需要**改写算法**（红黑着色重排），并通过**以小内存换少屏障**削减同步开销。

## 并行化四阶段管线与 Amdahl 定律

沿用 Culler、Singh & Gupta 的经典框架，任何问题到并行执行都历经四个阶段（分别由程序员、编译器、运行时或硬件承担）：

| 阶段 | 核心职责 | 常见承担者 | 首要目标 |
| --- | --- | --- | --- |
| **1. 分解（Decomposition）** | 将计算拆分为可并行子任务 | **程序员**（通用自动并行化仍未解决） | 暴露充足并行度，消灭串行尾段 |
| **2. 分配（Assignment）** | 将任务派发给逻辑工作者（**静态**或**动态**） | 程序员或运行时（ISPC `foreach`、`launch[N] task`） | 负载均衡并降低跨核通信 |
| **3. 编排（Orchestration）** | 组织通信、同步、内存布局与任务调度 | 程序员 / 运行时 / 编译器 | 压缩同步开销、提升缓存局部性 |
| **4. 映射（Mapping）** | 将工作者映射到物理核、SIMD 通道或 GPU SM | OS 调度器、SIMD 编译器或 GPU 块调度器 | 共享者同核部署，或计算/带宽互补混部 |

![构建并行程序的四阶段流程（源自 Culler、Singh 与 Gupta）：任务分解、任务分配、通信编排与硬件映射。](../figures/04-parallelization-workflow.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 4，Slide 30）。*

### Amdahl 定律与归约并行化的必要性

若总计算量中有比例 $S$ 固有串行，则 $P$ 处理器上的最大加速比被严格封顶：

$$
\boxed{
\operatorname{Speedup}(P) \le \frac{1}{S + \frac{1-S}{P}} \xrightarrow{P \to \infty} \frac{1}{S}
}
$$

- **$N\times N$ 图像处理推导：** 步骤 1 将所有像素翻倍（完全并行，开销 $N^2$）；步骤 2 求全部像素均值（开销 $N^2$）。串行总耗时 = $2N^2$。
  - 若只并行化步骤 1：$T(P) = N^2/P + N^2 \implies \operatorname{Speedup}(P) < 2\times$，堆再多核也徒劳！
  - 将步骤 2 改写为**树形并行归约**：$T(P) = N^2/P + (N^2/P + \log P)$，当 $N^2 \gg P$ 时恢复近似线性 $P\times$ 加速。
- **超算尺度的残酷现实：** 哪怕仅剩 **$S = 0.1\%$** 串行尾段，也会令拥有 1.48 亿 ALU 的 Summit 超算加速比封顶在 **$\le 1000\times$**，超 99.9% 的硬件在串行段闲置。

## 实战案例：二维 Gauss-Seidel 网格求解器

考虑在 $(N+2)\times(N+2)$ 网格上反复执行原地五点模板，直至平均变化量小于 `TOLERANCE`：

```c
for (int i = 1; i <= n; i++)
  for (int j = 1; j <= n; j++) {
    float prev = A[i][j];
    A[i][j] = 0.2f * (A[i][j] + A[i][j-1] + A[i-1][j] + A[i][j+1] + A[i+1][j]);
    diff += fabs(A[i][j] - prev);
  }
```

### 依赖剖析与红黑着色算法改造

- **原始依赖 DAG：** 原地更新令单元 `(i,j)` 依赖*本轮已更新*的左邻 `(i,j-1)` 与上邻 `(i-1,j)`，同时读取*上轮*的右邻与下邻。同轮内仅有**反斜对角线**（$i+j = d$）上的单元独立——整趟扫描需 $2n-1$ 次串行同步，且首尾角落并行度低至 1。
- **算法级破局 —— 红黑着色（Red-Black Reordering）：** 按棋盘格将网格染为红黑两色。任一红格的四邻全为黑格，反之亦然。将每轮拆为**阶段 1：全并行更新所有红格** $\to$ 屏障 $\to$ **阶段 2：全并行更新所有黑格** $\to$ 屏障，瞬间释放每阶段 $N^2/2$ 路平坦并行。数值分析保证该重排仍收敛至等价解（虽与原序非逐比特一致）。
- **划分几何预告：** 行分块每核仅跨界交换 2 行，列分块交换 2 列，二维棋盘块进一步压缩周长/面积比（详见 Lecture 6）。

![二维红黑网格求解器中分块分配与交错分配的通信边界对比：分块分配大幅减少了每轮迭代发送给相邻处理器的边界行数据。](../figures/04-red-black-grid-solver.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 4，Slide 54）。*

## 数据并行 vs. 共享地址空间（SPMD）编排对比

- **数据并行模型：** 单一逻辑控制流配合 `for_all (red cells)` 与内建 `reduceAdd(diff, ...)`；分配交由系统决定，循环结束处存在**隐式屏障**。
- **共享地址空间 SPMD 模型：** 所有线程运行 `solve(A)` 共享 `A`、`diff`、`myLock` 与 `myBarrier`，按 `tid` 划分连续行区间 `[myMin, myMax)`：

```c
while (!done) {
    float myDiff = 0.f;
    diff = 0.f;
    barrier(myBarrier, P);                 // (1) 确保所有线程先看到 diff=0 再开始累加
    for (j = myMin; j < myMax; j++)
        for (i : red cells in row j) { /* 更新 A[i][j]; myDiff += fabs(...); */ }
    lock(myLock); diff += myDiff; unlock(myLock);  // 局部归约，每轮每线程仅全局加锁一次！
    barrier(myBarrier, P);                 // (2) 等待全体线程完成 diff 贡献
    if (diff / (n * n) < TOLERANCE) done = true;
    barrier(myBarrier, P);                 // (3) 防止快线程抢跑进入下轮提前把 diff 清零！
}
```

### 编排层的两项关键精炼

1. **为何引入 `myDiff` 且每线程仅加锁一次？** 若在内层 `(i,j)` 循环里直接加锁更新 `diff`，全部 $N^2$ 次迭代都会在单锁上排队串行化。先在线程私有 `myDiff` 局部累加、循环外一次性加锁合并（**局部归约，全局合并**），可将锁争用直降 $N^2/P$ 倍。
2. **为何需要 3 个屏障，如何砍成 1 个？** 屏障 (1) 与 (3) 全部源于跨轮复用单个标量 `diff` 的读写反依赖。改用轮转 **3 槽数组 `diff[0..2]`**（`idx = iter % 3`），在唯一屏障前顺手将下一槽 `diff[(idx + 1) % 3]` 清零，即可**用区区 8 字节内存砍掉 2/3 全局屏障**。

## 核心洞察

- **先拔除串行尾段，再抠局部微优化：** 在 Amdahl 定律面前，未并行化的归约、初始化或收敛判定会迅速吞噬大集群的全部算力。
- **依赖与硬件冲突时，敢于改变算法：** 红黑着色是经典范本——依靠领域知识重构算法能释放任何编译器调度都无法从原循环中榨出的并行度。
- **局部归约、全局合并是并发编程通解：** 线程私有累加器配单次临界区（或树形归约）能根除共享归约锁竞争。
- **逐一审视每道屏障，用轮转缓冲打破反依赖：** 屏障是最保守的全局同步，多槽轮转/双缓冲常能无痛消灭冗余同步点。

*基于 Stanford CS149 Fall 2025 Lecture 4（`slices/04_progbasics.pdf`）与公开录像（2023 L4）整理。*
