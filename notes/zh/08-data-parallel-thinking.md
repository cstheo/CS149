# 数据并行思维：Map、Fold、Scan 与分段扫描

**CS149 Fall 2025 · Part III（GPU、数据并行与 AI 加速器）** · [English](../en/08-data-parallel-thinking.md)  
[课程录像：2023 L8](https://www.youtube.com/watch?v=Ba3TqxSgnTk) · [课程幻灯片](../../slices/08_dataparallel.pdf) · [课程主页](https://gfxcourses.stanford.edu/cs149/fall25/lecture/dataparallel/) · [Assignment 3](../../asst3/README.md)

前置复习：[GPU 架构与 CUDA 编程模型](07-gpu-architecture-and-cuda.md)。

> **核心主旨：** 将心智模型从*“单个线程怎么做”*切换为**组合批量序列原语**——`map`、`fold`、`scan`、`segmented scan`、`gather`/`scatter` 与 `sort`——能把不规则、重锁争用的问题（SpMV、粒子分箱、直方图）转化为高度规则的大规模并行流水，其最终瓶颈收敛于**内存带宽**。

## 核心序列原语与 Work–Span 复杂度分析

现代吞吐芯片（V100 达 163,840 并发线程）需要暴露海量并行度。数据并行库（**CUDA Thrust、JAX `vmap`、NumPy、Pandas、Spark**）围绕有序不可变序列 `Sequence<T>` 组合纯原语，用 **Work（总操作量）** 与 **Span（最长串行依赖链）** 度量算法品质：

| 序列原语 | 语义定义 | 并行条件与 Work / Span |
| --- | --- | --- |
| **Map** | `map(f, seq)` 对全序列逐元素施加纯函数 `f :: a → b` | 天然完全并行：$O(N)$ Work，$O(1)$ Span |
| **Fold / Reduce** | 用 `f :: (b,a)→b` 与满足结合律的合并子 `comb :: (b,b)→b` 归约 | 平衡树归约：$O(N)$ Work，$O(\log N)$ Span |
| **前缀扫描（Scan）** | 求全部前缀 `a0 ⊕ … ⊕ ai`（`+` 即前缀和） | 倍增法：$O(N\log N)$ Work / $O(\log N)$ Span · **Blelloch：$O(N)$ Work / $O(\log N)$ Span** |
| **分段扫描（Segmented Scan）** | 借助 1 比特段首标记 `flag[]` 同步扫描多个不等长分段 | 把不规则嵌套 `for X, for Y in X` 拍平为单遍规则扫描 |
| **Gather / Scatter** | `out[i] = data[idx[i]]` / `out[idx[i]] = data[i]` | AVX2 支持 Gather、AVX-512 支持 Scatter、GPU 原生（仍慢于连续访存） |
| **Filter / Sort / GroupBy** | 重排与聚类不规则键值至连续分段 | 用批量规则操作取代细粒度原子锁 |

## 并行扫描：Blelloch 树与多层级硬件实现

1. **朴素倍增扫描（Hillis & Steele）：** 每轮 $d = 0 \dots \log_2 N - 1$，每个元素加上左侧距离 $2^d$ 的值。Span 仅 $O(\log N)$，但总 Work 膨胀至 **$O(N \log N)$**——总运算量远超串行算法。
2. **工作高效排他扫描（Blelloch）：** 在原数组上虚拟嵌入平衡二叉树，两趟完成（$O(N)$ Work、$O(\log N)$ Span）：
   ```text
   上扫（Up-Sweep 归约）：  for d = 0 .. lg(N)-1:  forall k 步进 2^(d+1):
                              a[k + 2^(d+1) - 1] += a[k + 2^d - 1]
   下扫（Down-Sweep 分发）：a[N - 1] = 0
                            for d = lg(N)-1 .. 0:  forall k 步进 2^(d+1):
                              tmp = a[k + 2^d - 1]
                              a[k + 2^d - 1]     = a[k + 2^(d+1) - 1]
                              a[k + 2^(d+1) - 1] = tmp + a[k + 2^(d+1) - 1]
   ```
3. **按硬件层级精准选型：**
   - **双核 / 小多核 CPU 混合法：** 两核分别对各自半区跑连续顺序扫描，右核再统一加左半总和（总工作量仅 ~1.5× 串行，极佳空间局部性）。
   - **32 线程 GPU Warp 内部（`scan_warp`）：** 反直觉地，**$O(N \log N)$ 倍增扫描**（5 步 `__syncwarp()` 移位相加）*完胜* Blelloch，因为 Blelloch 树顶大量 SIMD 通道被掩码空置，动态 Warp 指令数反而更多！
   - **线程块级扫描（128–1024 元素）：** 各 Warp 跑 `scan_warp` $\to$ 31 号通道将各 Warp 总和写入 `bases[warp_id]` $\to$ `__syncthreads()` $\to$ Warp 0 扫描 `bases` $\to$ `__syncthreads()` $\to$ 其余 Warp 回加 `bases[warp_id - 1]`。
   - **网格级扫描（≥100 万元素，3 次 Kernel 启动）：** 启动 1 块内扫描 1024 元素 $\to$ 启动 2 扫描各块总和 $\to$ 启动 3 各块回加基址偏移（更大规模递归处理）。

![16 元素 Blelloch 工作高效 O(N) 排他并行扫描：上半部分为二叉树上扫归约，下半部分置零根部并执行下扫前缀分发。](../figures/08-work-efficient-scan.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 8，Slide 16）。*

## 将不规则问题规则化：SpMV、粒子分箱与直方图

- **分段扫描（Blelloch + 标志位）：** 把不等长二维列表拍平为一维 `data = [1,2,3,4,5,6,7,8]` 与段首 `flag = [1,0,0,1,0,0,0,0]`。上扫时仅当右子标志为 `0` 才相加并将标志向上按位或；下扫时若原始标志 `flag_original[k + 2^d] == 1`（遇新段首）则将右子清零重置。
- **CSR 稀疏矩阵向量乘（`y = Mx`）：** ① `Gather` 收集 $x[\text{cols}]$；② `Map` 逐项算 `vals * gathered`；③ 由 `row_starts` 生成 `flags`；④ 执行含自身 `Segmented Scan (+)`；⑤ 读取各段末元素即得 $y$。彻底消灭不等长行导致的 Warp 分歧。
- **带冲突 Scatter → 排序 + 分段扫描：** 将 `(index, value)` 按 `index` 排序，在 `index[i] != index[i-1]` 处打段首标志，再按 `atomicOp` 分段扫描——彻底用规则批量操作替代高争用原子写。
- **GPU 均匀网格粒子分箱（100 万粒子分入 16 格 —— 5 套方案横向对比）：**

| 方案设计 | 并行度 | 同步 / 争用表现 | 工程评判 |
| --- | --- | --- | --- |
| **1. 按粒子并行 + 1 把全局锁** | 高（100 万） | 灾难性全局串行锁争用 | 完全不可用 |
| **2. 按粒子并行 + 每格 1 把锁** | 高（100 万） | 粒子扎堆偏斜分布下仍打爆单格锁 | 真实分布下很差 |
| **3. 按格子并行（无锁）** | 极低（仅 16 任务） | 零锁，但全数组 **$16\times$ 重复扫描** | 严重喂不饱 GPU |
| **4. 块内私有网格 + 归并** | 中 | 锁限于高速 `__shared__` + 归并遍 | 显存/SMEM 放大 $N\times$ |
| **5. 数据并行（`Map → Sort → Find Starts`）** | **海量（100 万）** | **零细粒度锁** | **GPU 胜出方案**（支付排序带宽） |

- **并行直方图（`Map → Sort → Find Starts → Bin Sizes`）：** 先算 `bin_ids[i] = f(in[i])` 并排序，邻元比较标记各非空桶起点 `bin_starts`，最后各桶向前跳过空桶（`-1`）做差即可求得全部计数。

![基于分段扫描的稀疏矩阵向量乘（SpMV）：通过 Gather、逐元素乘、构建行起始标志、包含式分段扫描与提取各段末元素实现零锁并行。](../figures/08-spmv-segmented-scan.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 8，Slide 36）。*

## 核心洞察

- **用多遍规则原语换取零细粒度锁与零分支分歧：** 组合 `map → sort → segmented scan` 能让百万级 GPU 线程平滑消化原本高度不规则的稀疏与分箱负载。
- **只暴露当前硬件层级真正需要的并行度：** 单 CPU 核跑顺序扫描，32 宽 Warp 内跑 $O(N\log N)$ 倍增扫描，块级与网格级再切回工作高效/三阶段分层扫描。
- **分段扫描是拍平不规则嵌套结构的万能工具：** 扁平数组配 1 比特段首标志让变长列表直接吃满 SIMD/GPU 宽度。
- **多遍数据并行的代价是内存带宽：** 每遍原语都以低算术强度扫过 DRAM，必须结合算子融合（Thrust 融合迭代器、JIT 编译）才能守住带宽底线。

*基于 Stanford CS149 Fall 2025 Lecture 8（`slices/08_dataparallel.pdf`）与公开录像（2023 L8）整理。*
