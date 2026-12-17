# GPU 高效 DNN 执行：GEMM、算子融合与 FlashAttention

**CS149 Fall 2025 · Part III（GPU、数据并行与 AI 加速器）** · [English](../en/09-efficient-dnn-evaluation.md)  
[课程录像：2023 L10](https://www.youtube.com/watch?v=qbKtU0X6-WU) · [课程幻灯片](../../slices/09_dnneval.pdf) · [课程主页](https://gfxcourses.stanford.edu/cs149/fall25/lecture/dnninference/) · [Assignment 4](../../asst4/README.md)

前置复习：[性能优化（二）：局部性与 Roofline](06-locality-communication-and-contention.md)、[GPU 架构与 CUDA](07-gpu-architecture-and-cuda.md)。

> **核心主旨：** 贯通 **Roofline 模型**、**层级分块（Hierarchical Tiling）**与**算子融合（Operator Fusion）**，即完整掌握现代 DNN 软件性能工程——将全连接、卷积与注意力悉数归约为稠密 **GEMM**，并借助**隐式 GEMM** 与 **FlashAttention 在线 Softmax** 彻底消除片外大矩阵物化。

## 将 DNN 核心计算归约为稠密 GEMM

每个神经元计算 $f(\sum w_i x_i + b)$。跨 ConvNet（GoogLeNet/Inception、MobileNet）与 Transformer，绝大多数算力均归约为**稠密矩阵乘（GEMM）**，而**算术强度（AI）**决定其在 Roofline 上的落点：

- **全连接层：** `y = f(Wx + b)` 是矩阵向量乘（跨 $B$ 样本批处理即稠密 GEMM，权重获 $B\times$ 复用）。
- **批处理二维卷积（7 层嵌套循环：`N, H, W, K, C, R, S`）：** 每个输出像素是 $R\times S\times C$ 局部窗口点积，复用潜力极大（每个权重跨 $H\cdot W$ 空间位置复用，每个输入跨 $K$ 滤波器复用）。
  - **显式 GEMM（`im2col`）：** 将每个 $R\times S\times C$ 窗口展开为矩阵 $X'$ 的一列，令 `Y' = W' · X'` 直接调用 cuBLAS/MKL。**代价：** 激活存储与 DRAM 流量暴涨 **$R\cdot S\times$**（$3\times 3$ 卷积达 $9\times$）。
  - **隐式 GEMM（NVIDIA CUTLASS）：** 保留输入张量原布局，每个线程块在线计算偏移并**仅在片上 `__shared__` 中物化当前活跃子块**——零额外 DRAM 膨胀。
  - **深度可分离卷积（MobileNet）：** 拆分为逐通道 $3\times 3$ 深度卷积 + $1\times 1$ 逐点卷积（~95% FLOPs 为纯 $1\times 1$ GEMM）。但同一网络浅层高分辨少通道与深层低分辨多通道差异巨大，**不存在通吃全网的单一分块调度**（如 V100 80 SM 上 `(N=1, 64×64)` 仅产 2 MB 输出喂不饱机器，`(N=32, 256×256)` 产 1 GB 方能打满）。

![4D 批量卷积到 2D 稠密矩阵乘（显式 GEMM / im2col）的维度映射：激活张量展开为 NPQ×RSC 矩阵并与 RSC×K 权重矩阵相乘。](../figures/09-conv-to-explicit-gemm.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 9，Slide 29）。*

### 层级 GEMM 分块与三种 SIMD 微内核模式

朴素 `C[j][i] += A[j][k] * B[k][i]` 每换一行 `A` 就把 `B` 冲出缓存。沿 **L2 → L1/SMEM → 寄存器 → SIMD 通道** 逐级分块 `(BJ, BI, BK)` 可令子块驻留片上（块过大溢出缓存，过小丧失复用）。最内层 SIMD 微内核呈现三种范式：
1. **广播 A 乘向量 B（Splat A, Vec B）：** 沿 `i` 向量化，广播标量 `A[j][k]` 与连续行 `B[k][i..i+W]` 做 FMA；`B` 空间局部性佳，但工作集放大 $W$ 倍。
2. **转置 B 点积（Dot-Product）：** 预先转置 `B` 子块使 `k` 连续，用 `simd_dot` 求 `A` 与 $B^\top$ 点积（适合窄 `i`）。
3. **转置 A/C 外积累加（Outer-Product）：** 从 `A`、`B` 向量加载并在寄存器累加整块 **`W × W` 输出块**——**正是 GPU Tensor Core 的原生硬件模式**。

![分块稠密矩阵乘（Blocked GEMM）循环结构与数据块复用示意：让 A、B、C 的子块驻留缓存以大幅抬升算术强度。](../figures/09-blocked-gemm-tiling.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 9，Slide 35）。*

## 算子融合、在线 Softmax 与 FlashAttention

### 融合 Conv → Scale/Bias → 2×2 MaxPool

若在层间把 1 GB 卷积输出写入 DRAM、再读出做 Scale/Bias、再写回、再读出做池化，算术强度彻底崩盘。将 `tmp * scale[f] + bias[f]` 融入卷积写出，并**将空间输出循环按 2 分块**令 4 个 $2\times 2$ 池化输入留驻寄存器，即可一趟流式直出池化结果。

### 在线（流式）Softmax 与 FlashAttention

朴素 Transformer 注意力（$Q, K, V \in \mathbb{R}^{N\times d}$）在 HBM 中物化 $N\times N$ 矩阵 $S = QK^\top$ 与 $P = \operatorname{softmax}(S)$（$O(N^2)$ 显存；未融合 Softmax 自身就要 ~5MN 读 + ~3MN 写）。**在线 Softmax** 将长行切块 $x = [x^{(1)} \mid x^{(2)}]$ 并携带滑动最大值 $m$ 与归一化分母 $\ell$：

$$
\boxed{
m(x) = \max\!\big(m^{(1)},\, m^{(2)}\big),\qquad
f(x) = \Big[e^{m^{(1)}-m(x)}f^{(1)},\;\; e^{m^{(2)}-m(x)}f^{(2)}\Big],\qquad
\ell(x) = e^{m^{(1)}-m(x)}\ell^{(1)} + e^{m^{(2)}-m(x)}\ell^{(2)}
}
$$

**FlashAttention** 在片上 SRAM 中嵌套遍历 $K_j, V_j$ 列块与 $Q_i$ 行块：
```text
for HBM 中每个 K_j, V_j 块:
  for HBM 中每个 Q_i 块:
    将 Q_i, K_j, V_j, O_i, (m_i, l_i) 载入片上 SRAM
    S_ij = Q_i · K_j^T                                    // 留在 SRAM，永不落盘 HBM！
    M_ij = rowmax(S_ij);  P_ij = exp(S_ij - M_ij);  l_ij = rowsum(P_ij)
    在线更新 (m_i, l_i)，原地重缩放 O_i 后累加 O_i += P_ij · V_j
    写回 O_i, (m_i, l_i)
```
收益：**$O(N)$ HBM 显存**、零 $N\times N$ 片外写入，仅付出极廉价的片上重缩放算术。

![融合分块注意力（FlashAttention）：流式加载 Q、K^T 与 V 子块并在片上在线缩放累加 O，彻底避免在片外显存物化 N×N 注意力矩阵。](../figures/09-fused-flash-attention.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 9，Slide 64）。*

## DNN 软件工具链与近似加速轴

| 层次 / 维度 | 代表工具 | 核心职责 |
| --- | --- | --- |
| **预调优算子库** | NVIDIA cuDNN、cuBLAS | 依形状启发式挑选直接卷积、im2col、隐式 GEMM、Winograd 或 FFT |
| **分块构建积木** | CUTLASS、ThunderKittens | Warp/共享内存 GEMM 模板、异步块搬运与 Swizzle 布局 |
| **块级 DSL** | OpenAI Triton、AWS NKI | ~20 行 Python 表达“载块 → 块算 → 存块”并自动调优 |
| **计算图编译器** | `torch.compile`、XLA、TVM | 自动融合算子图，消除中间 HBM 张量与逐算子启动开销 |
| **低精度与稀疏** | FP16、BF16、FP8、INT8、INT4 | 位宽减半即“免费提升 AI”：有效 HBM 带宽与峰值算力同步翻倍 |

## 核心洞察

- **稠密 GEMM + Roofline + 融合构成 DNN 软件性能 90% 的内核：** 全连接、卷积、注意力均归约为分块 GEMM；分块拉高算子内 AI，融合拉高跨算子 AI。
- **凡能留在片上或隐式索引的绝不落盘：** 隐式 GEMM 消灭 `im2col` 的 $R\cdot S\times$ DRAM 膨胀，FlashAttention 消灭注意力的 $O(N^2)$ HBM 墙。
- **用多余片上 FLOPs 换取少搬 HBM 字节严格提速：** 在线 Softmax 反复重缩放 `O_i` 换取不写 `S`/`P`，同时赢得显存与墙钟速度。
- **GPU 依然背负通用性包袱：** 缓存、调度器与通用指令集消耗大量面积功耗——顺理成章引出 Lecture 10 的专用 AI 硬件加速器。

*基于 Stanford CS149 Fall 2025 Lecture 9（`slices/09_dnneval.pdf`）与公开录像（2023 L10）整理。*
