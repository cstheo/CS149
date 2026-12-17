# 现代多核架构（下）：延迟/带宽与 ISPC SPMD 抽象

**CS149 Fall 2025 · Part I（CPU 架构与并行抽象）** · [English](../en/03-multicore-bandwidth-and-ispc.md)  
[课程录像：2023 L3](https://www.youtube.com/watch?v=F4bVSyz_jxo) · [课程幻灯片](../../slices/03_multicore2-ispc.pdf) · [课程主页](https://gfxcourses.stanford.edu/cs149/fall25/lecture/multicore2/) · [Assignment 1](../../asst1/README.md)

前置复习：[现代多核处理器（上）](02-modern-multicore-processor.md)。

> **核心主旨：** 现代吞吐硬件绝大多数时候受限于**内存带宽**——一旦总线饱和，缩短延迟或增加在途请求均带来零加速；同时 **ISPC** 确立了 CS149 最核心的软件工程纪律：严格区分**抽象语义**（SPMD）与**硬件实现**（SIMD）。

## 延迟 vs. 带宽与流水线物理

- **延迟（Latency）**是单个操作端到端耗时（旧金山到斯坦福 50 km @ 100 km/h = 0.5 h；单次 DRAM 读取 ~250 周期）；**带宽/吞吐（Bandwidth）**是单位时间完成速率（辆/小时、字节/秒、指令/周期）。
- **提升吞吐的三条正交途径：** ① 提速（200 km/h 同时降延迟并翻倍吞吐）；② 增加并行通道（翻倍吞吐，延迟不变）；③ **流水线化（Pipelining）**——重叠不同任务的独立阶段（洗衣 45 m + 烘干 60 m + 叠衣 15 m 总延迟仍 2 小时，但稳态吞吐由**最慢级**决定：1 桶 / 60 分钟）。
- **串联瓶颈法则：** 100 L/s 水管串接 50 L/s 水管，整条管线带宽封顶为 $\min(100, 50) = 50\text{ L/s}$。
- **CPU 指令流水线：** 处理器并非 1 周期就能算完一条乘法——其**吞吐**靠深度流水线（经典 `IF → D → EX → WB`，现代 x86 达 ~15–20 级）做到 1 条/周期，而单条指令**延迟**仍需多周期（依赖关系靠转发与互锁解决）。

## 带宽受限稳态分析

逐元素乘法 `C[i] = A[i] * B[i]` 每做 1 次 FP32 乘法就需搬运 **12 字节**（2 读 + 1 写）。即便代码 100% 并行且零分支：

$$
\boxed{
\text{V100 ALU 带宽需求} = 5120 \times 1.6\text{ GHz} \times 12\text{ B} \approx 98\text{ TB/s}
\quad\text{vs.}\quad
\text{HBM2 供给} = 900\text{ GB/s} \;\Longrightarrow\; \text{ALU 利用率 } <1\%
}
$$

8 核 Xeon E5v4（76 GB/s）利用率也仅 ~3%。反直觉的是，GPU 此时仍比 CPU 快 ~10×——并非算力用得好，纯粹因为其 HBM2 带宽宽了 ~12×。

### 逐周期稳态推演

设线程循环执行 `X = load 64B; Y = X + X; Z = X + Y`（每 64 B 加载配 2 次算术），核心速率 1 算术/周期，内存总线速率 8 B/周期（每 64 B 占 8 周期），最多允许 3 个在途请求：
- 一旦 3 个在途加载填满，内存总线进入 **100% 满载稳态**，每 8 周期吐出 1 个 64 B 块。
- 核心仅工作 2 周期便**停顿 6 周期（ALU 利用率 25%）**。
- **核心结论：** 此时无论缩短 DRAM 延迟还是放开至 10 个在途加载，**加速比严格为 0**！唯一出路只有：① 扩宽内存带宽（如 HBM）、② **时间局部性复用**（缓存/寄存器）、③ **跨线程共享数据**（分块/Tiling），或 ④ **用重计算替代重载**。

![带宽受限稳态执行时间线：内存总线 100% 满载传输时，红色停顿区间完全由访存带宽而非延迟决定。](../figures/03-bandwidth-bound-execution.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 3，Slide 20）。*

## 抽象与实现分离：ISPC（SPMD → SIMD）

混淆**语义**（程序数学上计算什么结果）与**实现**（硬件以何种顺序、在哪些线程/SIMD 通道上执行）是并行编程头号雷区。**ISPC**（Intel SPMD Program Compiler，Matt Pharr 等）精准刻画了这条边界：

- **抽象（SPMD —— 单程序多数据）：** 从 C/C++ 调用 `export` ISPC 函数会派生一组含 `programCount` 个并发逻辑实例的 **Gang**，各实例拥有独立 `programIndex`（`0..programCount-1`）及默认 **`varying`** 私有变量；**`uniform`** 声明全组共享标量（仅为性能提示，允许分配标量寄存器并省去掩码，不影响正确性）。
- **实现（SIMD）：** 编译器将整个 Gang 降级至**单个 CPU 线程**上的硬件 SIMD 指令（如 8 宽 AVX2 / 4 宽 NEON），遇到分支自动生成掩码执行。跨多核扩展则依靠另一套 **`launch[N] task`** 任务池抽象。

### 相同语义，迥异代价：交错 vs. 分块分配

| 分配方式 | ISPC 循环索引写法 | 硬件访存指令 | 实测性能 |
| --- | --- | --- | --- |
| **交错分配（跨通道连续）** | `for (uniform int i=0; i<N; i+=programCount) { int idx = i + programIndex; ... }` | **单条打包向量加载**（`vmovaps` / `_mm256_load_ps`） | **极快**（完美空间局部性） |
| **分块分配（单通道连续）** | `uniform int c = N/programCount; int idx = programIndex*c + i;` | **8 路跨步 gather**（`vgatherdps` / `_mm256_i32gather_ps`） | **极慢**（8 条离散地址） |

![ISPC 程序实例组调度对比：交错分配编译为高效连续向量加载（vmovaps），而分块分配退化为代价更高的跨步 gather 指令（vgatherdps）。](../figures/03-ispc-interleaved-vs-blocked.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 3，Slides 39–40）。*

### 声明式 `foreach`、跨通道原语与抽象泄漏

`foreach (i = 0 ... N) { result[i] = sinx(x[i]); }` 为**整个 Gang** 声明独立迭代空间，授权编译器从四种合法策略（单通道串行、**静态交错**[默认]、分块、或原子计数器动态分配）中择优实现。

因 `varying` 包含每通道独立副本，直接返回 `varying` 或将其加到 `uniform` 均触发编译报错；通道间协作**只能**借助跨实例原语（`reduce_add`、`reduce_min`、`broadcast`、`rotate`、`shift`）：

```c
// 标准归约范式：每通道局部累加 + 水平跨通道 reduce_add
export uniform float sum_array(uniform int N, uniform float* x) {
    float partial = 0.0f;            // varying：每 SIMD 通道独立槽位
    foreach (i = 0 ... N) partial += x[i];
    return reduce_add(partial);      // 水平折叠为 uniform 标量
}

// 利用 shift() 实现 programCount == 8 的 3 步树形连乘
float v = x[programIndex];
if (programIndex % 2 == 0) v *= shift(v, 1);
if (programIndex % 4 == 0) v *= shift(v, 2);
if (programIndex == 0)     *result = v * shift(v, 4);
```

- **ISPC 的设计张力：** 暴露 `programIndex`/`programCount` 赋予专家写出高效跨通道协作的能力，但也允许写出绑定特定宽度（`programCount == 8`）或产生未定义写竞争（如 `y[i-1] = x[i]`）的危险代码。更高层的集合抽象（NumPy、PyTorch、JAX）则彻底隐藏通道编号。

## 核心洞察

- **算术极便宜，喂饱 ALU 才是硬骨头：** 低算术强度流式算子让 >95% 的 GPU/CPU ALU 空转，高性能的核心永远是拉高每字节片外访存所承载的有效算术。
- **切勿混淆延迟瓶颈与带宽瓶颈：** 隐藏延迟（增加 Warp、预取、乱序）仅在带宽未饱和时有效；一旦总线达到 100%，唯有削减搬运字节数能提速。
- **时刻在脑中隔离语义与调度：** 交错与分块 ISPC 语义丝毫不差，底层却天壤之别（连续向量加载 vs. 昂贵 gather）。
- **SIMD 通道间通信必须显式化：** 硬件向量通道无法共享普通栈变量，归约（`reduce_add`）与洗牌（`shift`/`rotate`）是跨通道协作的唯一合法缝隙。

*基于 Stanford CS149 Fall 2025 Lecture 3（`slices/03_multicore2-ispc.pdf`）与公开录像（2023 L3）整理。*
