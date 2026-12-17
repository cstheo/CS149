# 领域专用语言（Halide）与 AI 驱动自动性能优化

**CS149 Fall 2025 · Part III（GPU、数据并行与 AI 加速器）** · [English](../en/13-dsls-and-auto-optimization.md)  
[课程录像：2023 L15](https://www.youtube.com/watch?v=sRuyBNxCkGQ) · [课程幻灯片](../../slices/13_autooptimize.pdf) · [课程主页](https://gfxcourses.stanford.edu/cs149/fall25/lecture/aiperfoptimization/) · [Assignment 5](../../asst5/README.md)

前置复习：[GPU 高效 DNN 执行](09-efficient-dnn-evaluation.md)、[专用 AI 硬件编程](11-programming-specialized-hardware.md)。

> **核心主旨：** 手写 SIMD/CUDA 核函数晦涩脆弱且难以跨平台迁移；**领域专用语言（Halide）**主动让渡通用性，将**算法（算什么）**与**调度（怎么算）**彻底解耦——进而把性能调优变成可由**束搜索学习型自动调度器**与**性能剖析驱动的 LLM 核函数智能体**自动求解的结构化空间。

## 生产力–性能–通用性三角与 3×3 模糊案例

Pat Hanrahan 的语言三角指出没有通用语言能同时站稳**性能、生产力与通用性**三极（Python/Java 牺牲性能，C++/CUDA 牺牲生产力）。**DSL** 有意限定领域语义（如规则 N 维前馈管线），让编译器精确推导全部数据依赖、自动生成多线程/SIMD/GPU 代码甚至协同硬件设计。

### 动机推演：3×3 盒式模糊的局部性与重计算权衡

| 实现方案 | 算术总量 | 中间缓冲 | 性能表现 |
| --- | --- | --- | --- |
| **1. 朴素单遍 2D 模糊** | $9\cdot W\cdot H$（$N^2 WH$） | 无 | 局部性好，算术偏多 |
| **2. 两遍可分离（`blurx → blury`）** | $6\cdot W\cdot H$（$2N WH$） | 整幅 $W\times(H+2)$ `tmp_buf` | 溢出缓存 $\implies$ **沦为 DRAM 带宽受限！** |
| **3. 逐行交错（chunk = 1 行）** | $12\cdot W\cdot H$ | 极小 $W\times 3$ 缓冲 | 内存最小，但 $2\times$ 冗余重计算 |
| **4. 分块两遍（`CHUNK_SIZE = 16`）** | $\approx 6.4\cdot W\cdot H$（$\to 6WH$） | $W\times 18$（驻留缓存） | 甜点区间；仍未向量化与多线程 |
| **5. 手写 SSE + pthreads（256×32 块）** | $\approx 6.4\cdot W\cdot H$ | 块驻留 L1/寄存器 | **提速 ~10×**，但不可读且锁死 SSE CPU |

## Halide：算法与调度彻底分离

**Halide**（Ragan-Kelley 等，支撑 Google HDR+、人像模式与 Adobe/Instagram 滤镜）将程序清晰拆为两份独立表达：

1. **算法（无限 N 维纯函数 `Func` 构成的 DAG —— 不含任何循环或存储顺序）：** 从 9 个 Func 的锐化、13 个 Func 的 Harris、30 个 Func 的 Camera RAW、64 个 Func 的 VGG-16，一路扩展至 Google HDR+ 的 **>2,000 个 Func**。
2. **调度（用 `tile`、`vectorize`、`parallel`、`unroll`、`compute_at`、`store_at` 勾勒执行策略）：** 编译器机械降级为 pthreads + AVX/NEON/CUDA + 边界处理：

```cpp
// 算法（算什么）：
blurx(x, y)  = (in(x-1, y) + in(x, y) + in(x+1, y)) / 3.f;
blury(x, y)  = (blurx(x, y-1) + blurx(x, y) + blurx(x, y+1)) / 3.f;

// 调度（怎么算）—— 2 行代码等价生成 ~10× 手写 SSE 嵌套循环：
blury.tile(x, y, xi, yi, 256, 32).vectorize(xi, 8).parallel(y);
blurx.compute_at(blury, x).vectorize(x, 8);
```

- **同一算法下 `blurx` 的三种调度落点：**
  - `blurx.compute_root()` $\to$ 先物化整幅 $W\times(H+2)$ 缓冲（零重算，局部性极差）。
  - `blurx.compute_at(blury, xi)` $\to$ 在最内层像素循环按需重算 3 个 `blurx`（仅 3 浮点空间，$2\times$ 冗余算术）。
  - **`blurx.compute_at(blury, x)`** $\to$ 在每个并行 $256\times 32$ 输出块内分配 **$258\times 34$ 驻留 L1/L2 的条带**，精准兼顾复用与极低边界重算。
- **实测战果（Ragan-Kelley 2012）：** Camera RAW 从 463 行 ARM NEON 汇编缩减 2.75× 且再快 5%；双边滤波（34 行算法 + 6 行调度）CPU 超手写 C++ **5.9×**、GPU 超手写 CUDA **2×**。

![Halide 算法与调度分离示例：通过 out.tile 与 blurx.compute_at 生成循环嵌套树与等价 C 代码，仅需分配 256×34 片上中间缓冲块。](../figures/13-halide-schedule-ordering.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 13，Slide 33）。*

## 学习型自动调度与 LLM 驱动核函数优化

- **Halide 自动调度器（Adams et al., SIGGRAPH 2019）：** 即便在 Google 内部，80 余名 Halide 工程师里也仅有寥寥数人擅长手写顶尖调度。自动调度器反向遍历 `Func` DAG，对局部调度树（`compute_at` 位置、分块尺寸、并行/向量维）执行**束搜索（Beam Search）**，并用随机程序在真机实测训练的小型 **MLP 代价模型**打分——MLP 不直接回归耗时，而是输出**解析代价模型的 27 个系数**，**166 秒内评估 140 万种调度**，在 CPU 图像管线上追平乃至超越顶尖专家。
- **LLM 核函数智能体（KernelBench —— 新兴范式）：** 构建剖析反馈闭环：
  ```text
  PyTorch 算子 → LLM 生成 CUDA/Triton → 在 H100 上运行并抓 Profiler
               → 喂回（正确性、耗时、SM 利用率、DRAM 利用率、L2 命中率）
               → LLM 诊断瓶颈并修改核函数 → 迭代
  ```
  四条增强路径显著放大智能体战力：
  1. **块级 DSL（Triton、CUTLASS/CuTe、TileLang）：** 抬高抽象层让 LLM 组合块原语而非凭空编造裸 PTX/CUDA 索引（新 DSL 语料偏少的短板正随时间缩小）。
  2. **检索增强经验库：** 沉淀已解 `(问题, 优质核函数, 优化轨迹)` 三元组；随库增长，检索增强智能体大幅甩开裸 LLM 基线。
  3. **元提示自我优化：** 由元 LLM 审视历史优化轨迹，提炼持久准则更新系统提示。
  4. **结构搜索 + LLM 融合：** 结合 Halide 式系统搜索与 LLM 启发提案（搜索算力最高，上限最强）。

![基于反思循环的 LLM 核函数自动优化：从 PyTorch 生成 CUDA 代码、在 H100 上采集 SM/DRAM/L2 剖析指标并将瓶颈诊断反馈迭代改写。](../figures/13-llm-reflection-kernelbench.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 13，Slide 46）。*

## 核心洞察

- **好抽象同时成就人类与机器搜索：** Halide 精炼正交的调度原语既把 400 行汇编压成 6 行，又把优化空间塑造成了束搜索与 MLP 可枚举的对象。
- **调度始终在并行度、局部性与重计算三元前沿上权衡：** 最优解高度依赖目标芯片缓存容量与宽向量架构，不存在静态万能编译遍。
- **DSL 与 LLM 智能体互为放大器：** 用块级 DSL 约束动作空间、用硬件 Profiler 计数器锚定迭代反思，是自动核函数生成的必然交汇点。

*基于 Stanford CS149 Fall 2025 Lecture 13（`slices/13_autooptimize.pdf`）与公开录像（2023 L15）整理。*
