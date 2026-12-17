# GPU 架构与 CUDA 编程模型

**CS149 Fall 2025 · Part III（GPU、数据并行与 AI 加速器）** · [English](../en/07-gpu-architecture-and-cuda.md)  
[课程录像：2023 L7](https://www.youtube.com/watch?v=qQTDF0CBoxE) · [课程幻灯片](../../slices/07_gpuarch.pdf) · [课程主页](https://gfxcourses.stanford.edu/cs149/fall25/lecture/gpuarch/) · [Assignment 3](../../asst3/README.md)

前置复习：[现代多核处理器（上）](02-modern-multicore-processor.md)、[性能优化（二）：局部性与通信](06-locality-communication-and-contention.md)。

> **核心主旨：** GPU 从固定功能 3D 渲染管线演化为通用高吞吐计算引擎并由 **CUDA** 暴露给程序员；其基石契约——**块内线程同驻协作、块间完全独立并由硬件动态调度**——既让同一二进制无缝横跨任意规模 GPU，又以极低抽象距离直连底层 SIMT **Warp**、**寄存器文件**与片上 **`__shared__` SRAM**。

## 从 3D 着色器到 CUDA 计算模式

3D 渲染管线（`顶点生成 → 顶点处理 → 图元装配 → 光栅化 → 片元着色 → 像素操作`）对数百万片元并行运行无副作用的**着色器（Shader，如 GLSL）**纯函数——天然数据并行负载促使 GPU 堆叠海量 SIMD + 多线程核与 ~1 TB/s 显存带宽。

- **GPGPU 与 Brook（2002–2004）：** 早期学者把通用计算伪装成“画两个铺满屏幕的三角形”触发每像素着色器；斯坦福 **Brook** 将其抽象为 `streams + kernels` 编译为着色器调用。
- **NVIDIA Tesla 与 CUDA（2007）：** 增加独立于图形管线的**通用计算模式**（分配设备缓冲、经 PCIe 拷贝、`launch(kernel, N)` SPMD 启动）。CUDA 刻意追求**低抽象距离**，让语法构造与硬件实体一一对应。

## CUDA 执行层级、存储空间与共享内存协作

主机端（CPU）运行串行 C/C++，设备端 `__global__` 核函数以 1D/2D/3D **网格（Grid）**与**线程块（Thread Block）**启动（`kernel<<<numBlocks, threadsPerBlock>>>(...)`，网格向上取整并在核内用 `if (i < Nx && j < Ny)` 越界保护）。

- **主机/设备分离地址空间：** CPU 不可直接解引用设备指针（反之亦然），须通过 `cudaMalloc` 与 `cudaMemcpy(..., cudaMemcpyHostToDevice)` 显式搬运。
- **设备端三级地址空间：**
  1. **线程私有（寄存器 / 局部内存）：** 最快，生命周期随线程。
  2. **块内共享（`__shared__`）：** 片上高速 SRAM，同块线程共享可见，生命周期随线程块。
  3. **设备全局（Global HBM/GDDR）：** 全网格可见，跨核函数持久留存。
- **同步机制：** 块内屏障 `__syncthreads()`（块内全部线程须抵达）、共享/全局内存原子操作（`atomicAdd`、`atomicCAS`）及核函数返回处的隐式全局屏障。

![CUDA 并发线程层级模型：Grid 由二维 Thread Block 组成、Block 内含多维 Thread，右侧给出主机端核函数启动语法。](../figures/07-cuda-thread-hierarchy.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 7，Slide 27）。*

![CUDA 设备存储模型：明确区分线程私有内存、线程块级共享内存与全体线程可见的设备全局内存。](../figures/07-cuda-memory-model.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 7，Slide 34）。*

### 实战优化：一维 3 点卷积的 `__shared__` 协作缓存

朴素 `convolve`（128 线程/块直读 `input[idx + 0..2]`）每块发射 **$3 \times 128 = 384$ 次全局加载**；全块协同将 128 个元素 + 2 个右边界元素一次性载入 `__shared__`，全局访存直降至 **130 次（~3× 带宽缩减）**：

```cuda
#define THREADS_PER_BLK 128
__global__ void convolve(int N, float* input, float* output) {
    __shared__ float support[THREADS_PER_BLK + 2];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    support[threadIdx.x] = input[idx];
    if (threadIdx.x < 2)
        support[THREADS_PER_BLK + threadIdx.x] = input[idx + THREADS_PER_BLK];
    __syncthreads();  // 屏障：确保全部 130 次加载落盘后再读邻元！
    float sum = 0.f;
    for (int i = 0; i < 3; i++) sum += support[threadIdx.x + i];
    output[idx] = sum / 3.f;
}
```

## NVIDIA V100 SM 微架构、Warp 与动态块调度器

![NVIDIA V100 流式多处理器（SM）微架构图：包含 4 个 Warp 调度子核、FP32/INT/FP64/Tensor/访存功能单元、256 KB 寄存器堆与 128 KB 共享内存/L1。](../figures/07-v100-gpu-sm.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 7，Slide 50）。*

| V100 硬件层级 | 核心资源规格 | 执行机制 |
| --- | --- | --- |
| **单个子核（4 / SM）** | 1 Warp 调度器（≤16 Warp）· 64 KB 标量 RF · 16 FP32 · 16 INT32 · 8 FP64 · 2 Tensor Core · LD/ST | 每 **2 周期**在 16 宽 FP32 上发射 1 条 **32 线程 Warp** 指令 |
| **单个 SM（80 / 片）** | 4 子核 · **256 KB 寄存器** · **128 KB 融合 SMEM/L1** · ≤64 驻留 Warp | 每 SM 至多 **2,048 并发线程** |
| **整颗 V100 芯片** | 80 SMs = 5,120 FP32 ALU @ 1.245 GHz · 6 MB L2 · 16 GB HBM2 @ 900 GB/s（4096-bit） | 12.7 TFLOP/s FP32 · **163,840** 交错并发线程 |

- **Warp 与 SIMT vs. ISPC：** 线程 `0..31` 组成 Warp 0、`32..63` 组成 Warp 1（128 线程块 = 4 Warps）。与 ISPC 显式编译为向量指令不同，CUDA 二进制保持*标量*，硬件动态发现同 PC 的 32 个线程并以 SIMT 锁步执行，遇到分支分歧则掩码串行。
- **动态块调度与占用率推演：** 编译产物附带资源声明（每块线程数、单线程寄存器、每块 `__shared__` 字节数，如 `convolve` 需 128 线程 + 520 B SMEM）。在每 SM 仅容 384 线程上下文与 1.5 KB SMEM 的 2-SM GPU 上，**每 SM 仅能驻留 2 块**（$3 \times 520\text{ B} > 1.5\text{ KB}$，即便线程槽位尚有余量！）。一旦 Block 0 完工释放上下文与 SMEM，硬件调度器立即塞入 Block 4。
- **同驻契约与块独立性：** 因块内线程依赖 `__shared__` 与 `__syncthreads()` 协作，**块内全体线程的资源必须在块启动前一次性全额分配**；相反，**块间彼此独立**、可按任意顺序调度，从而无需在代码中硬编码 `num_cores` 即可横跨 6 SM 到 144 SM 芯片。
- **跨块死锁 vs. 持久化线程（Persistent Threads）：** 直方图 `atomicAdd(&counts[A[i]], 1)` 无关块序完全合法；但若 Block 1 自旋等待 Block 0 置位标志，在仅能并发少量块的 GPU 上会立即**死锁**。持久化线程模式精准启动刚好填满芯片的块数（V100 为 `80 × (2048/128) = 1280`）并通过全局 `atomicInc` 拉取任务，以牺牲可移植性换取显式调度控制。

## 核心洞察

- **块独立性换来跨代硬件可移植性，违背即死锁：** 除非启用显式协作启动或集群保障，否则绝不可假设两个线程块同时在片上运行。
- **占用率受限于最先耗尽的 SM 资源：** 单线程寄存器、每块 `__shared__` 与线程槽位三者取木桶短板决定驻留 Warp 数，而驻留 Warp 才是隐藏 HBM 延迟的本钱。
- **`__shared__` 是程序员显式控制的片上缓存：** 将重叠模板、GEMM 分块与注意力块搬进 `__shared__`，可把高延迟全局访存转化为极高带宽片上命中。
- **Warp 虽属实现细节，却支配实测性能：** 32 线程粒度的无分歧分支与连续合并访存直接决定 GPU 能否跑出峰值吞吐。

*基于 Stanford CS149 Fall 2025 Lecture 7（`slices/07_gpuarch.pdf`）与公开录像（2023 L7）整理。*
