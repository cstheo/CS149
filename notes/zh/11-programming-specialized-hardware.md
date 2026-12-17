# 专用 AI 硬件编程：TMA/TMEM、ThunderKittens 与元流水线

**CS149 Fall 2025 · Part III（GPU、数据并行与 AI 加速器）** · [English](../en/11-programming-specialized-hardware.md)  
[背景录像：2023 L18](https://www.youtube.com/watch?v=2tAb3EgyjNw) · [课程幻灯片](../../slices/11_SpecializedHardwareProgramming.pdf) · [课程主页](https://gfxcourses.stanford.edu/cs149/fall25/lecture/proghardware/) · [Assignment 4](../../asst4/README.md) · [Assignment 5](../../asst5/README.md)

前置复习：[硬件专用化](10-hardware-specialization.md)。

> **核心主旨：** 现代 AI 加速器依靠**极致异步重叠与深度片上融合**榨干硅片峰值，但也把极高的调度复杂度转嫁给核函数作者——NVIDIA H100/B100 端由以块为中心的生产者/消费者 DSL（**ThunderKittens**）驯服，空间数据流芯片（SambaNova **SN40L**）则由**元流水线（Metapipelining）**化解。

## 核函数工程的价值与脉动阵列数据流分类

在耗资数亿美元的前沿训练集群上，94–98% 的 GPU FLOPs 锁定在 Tensor Core 内，低效核函数等同白烧天价算力：**FlashAttention-2** 在 A100 跑出 ~70% MFU，迁上 H100 后因同步 Warp 核函数无法重叠 TMA 与异步 MMA 暴跌至 **~35% MFU**，耗费两年才由 **FlashAttention-3** 爬回 ~65% MFU。

在脉动加速器（TPU、Trainium）中，选择哪类张量常驻 PE 决定了三种核心**数据流调度**：

| 脉动数据流 | 常驻 PE 张量 | 流经阵列张量 | 核心复用目标 |
| --- | --- | --- | --- |
| **权重固定（WS）** | 权重 $W$ | 激活 $X$ + 部分和 | 在大 Batch 上摊薄大权重加载成本 |
| **输出固定（OS）** | 部分和累加值 $Y$ | 输入 $X$ + 权重 $W$ | 避免高精度 FP32 累加器反复进出 PE |
| **输入固定（IS）** | 激活 $X$ | 权重 $W$ + 部分和 | 跨多组滤波器或专家复用同一输入激活 |

## 驯服 GPU 极致异步：B100 PTX 与 ThunderKittens

同步执行（`LD0 → MMA0 → ST0 → LD1 → MMA1 → ST1`）在每次 HBM 加载期令 Tensor Core 干等。实现 `LD(k+1)`、`MMA(k)`、`ST(k-1)` 三级重叠离不开**异步硬件引擎与显式屏障**：
- **TMA（Tensor Memory Accelerator）：** 单线程依据硬件拷贝描述符发射异步张量块搬运（`cp.async.bulk.tensor`）；TMA 自动生成全部地址、绕过 L1 并在就绪后通知 `mbarrier`。
- **B100 张量内存（TMEM）PTX 流程（*“早已不是父辈的 CUDA”*）：** 标量寄存器带宽已喂不饱 Blackwell Tensor Core，操作数改驻 SMEM + TMEM，由**单线程**发射异步 MMA 批次：`tcgen05.alloc`（分配 TMEM）$\to$ `cp.async.bulk.tensor` + `mbarrier` $\to$ `tcgen05.mma` + `tcgen05.commit` $\to$ `tcgen05.fence`。

### ThunderKittens：块级 CUDA DSL 与生产者/消费者矩阵乘

**ThunderKittens**（Spector 等）把 H100/B100 裸异步封装为清晰的 C++ 模板库，奉行三条原则：① **`16×16` 分块作为第一类原语**（寄存器块 `rt_*`、共享内存块 `st_*`，自动管理无 Bank 冲突的 Swizzle 布局）；② **全链路显式异步原语**；③ **内建 Warp 专业化生产者/消费者协作模板**。

在 ThunderKittens 四级流水 BF16 矩阵乘（`INPUT_PIPE_STAGES = 4`，`NUM_CONSUMER_WARPS = 8`）中：
```cuda
// 生产者 Warp：压缩寄存器配额至 40，借 TMA 异步流式预取 64×64 A 与 64×256 B 块
warpgroup::decrease_registers<40>();
tma::expect(args.inputs_arrived, args.input);
tma::load_async(args.input.a[i], args.globals.A, {blockIdx.x*2+i, args.iter}, args.inputs_arrived);
tma::load_async(args.input.b,    args.globals.B, {args.iter, blockIdx.y},     args.inputs_arrived);

// 消费者 Warp：申请 232 寄存器容纳 rt_fl<16,256> 累加器，持续发射异步 MMA
warpgroup::increase_registers<232>();
warpgroup::mma_AB(args.state.accum, args.input.a[wg], args.input.b);
warpgroup::mma_async_wait();
if (warpgroup::laneid() == 0) arrive(args.inputs_finished);  // 单通道释放 SMEM 槽位
```
把轻量 TMA 生产者的寄存器让渡给重计算的 Tensor Core 消费者（`40` vs. `232`），既消灭寄存器溢出又维持 TMA 与 Tensor Core 双满载；结果最终经 SMEM 合并写回 HBM。

![Hopper 张量内存加速器（TMA）：由硬件描述符接管二维张量地址生成与全局到共享内存的异步搬运，绕过寄存器堆与 L1 缓存直达 SMEM。](../figures/11-tma-async-copy.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 11，Slide 28）。*

## 空间数据流编程：SambaNova SN40L 与元流水线

**SambaNova SN40L RDU** 将计算图空间展开在 **1,040 个 PCU**（16×8 BF16 脉动+SIMD）与 **PMU**（每单元 0.5 MB SRAM 草稿纸）网格上，拥有 **520 MB 片上 SRAM**（约 H100 ~100 MB 的 $5\times$）、638 BF16 TFLOP/s、64 GB HBM 与 1.5 TB DDR，经 **AGCU** 与可编程开关网格衔接片外存储——**完全没有取指与译码单元**。

- **元流水线（Metapipelining，“流水线中的流水线”）：** 把嵌套并行模式（`MM, Map, Zip, Reduce, Gather, Scatter`）编译为以**双缓冲 PMU FIFO** 衔接的空间并发阶段。双缓冲可吸收各阶段耗时不均并支持访问模式转置，实现传统循环融合无法完成的流式融合：
  ```cpp
  METAPIPE(M / 256, [&]() {                        // 外层流：A 行条带 → PMU
      auto a_tile = LOAD_TILE(A, {256, K});
      METAPIPE(N / 64, [&]() {                     // 内层流：B 列块 → PMU
          auto b_tile = LOAD_TILE(B, {K, 64}, row_par = 4);
          auto c_tile = BUFFER(MAT_MUL(a_tile, b_tile));  // 4 行并行 PCU → PMU
          STORE_TILE(C, c_tile);                          // AGCU → HBM
      });
  });
  ```
- **FlashAttention 流式波前：** 将 `QKᵀ → Mask → Softmax → Dropout → PV` 线性展开在 PCU/PMU 链上；Tile `0..15` 错拍并发流动（Tile 0 算 `PV` 时 Tile 4 已入 `QKᵀ`），完全由数据流令牌门控——零锁同步。
- **Llama-3.1 8B 解码器融合（GPU vs. RDU）：** TensorRT-LLM 在 GPU 上把单层解码器拆成 **≥10 个独立核函数**（`QKV`、`QKᵀ`、`Softmax`、`PV`、`O-proj`、`AllReduce`、`RMSNorm`、`SwiGLU`、`Down-proj`），每 token 触发 **~800 次核函数启动**；SN40L 凭 520 MB 片上 SRAM 将**整层解码器融合为 1 个核函数**（**~3 次启动/token**，直降 $100\times$），中间激活永不落盘且将 HBM 权重加载、计算与片间 AllReduce 全面重叠。

![SambaNova SN40L 可重构数据流处理器（RDU）架构：1,040 个模式计算单元（PCU）与模式存储单元（PMU）经网格开关互联，配 520 MB 片上 SRAM。](../figures/11-sambanova-sn40l-rdu.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 11，Slide 47）。*

![FlashAttention 空间流式元流水线映射：各分块在 PCU/PMU 阵列上并行流水执行 QK^T、Mask、Softmax、Dropout 与乘 V，由数据令牌驱动而无需锁同步。](../figures/11-flashattention-metapipeline.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 11，Slide 54）。*

## 核心洞察

- **前沿 GPU 必须异步重叠，而块级 DSL 是避免复杂度崩溃的救生圈：** H100/B100 迫使开发者拆分 TMA 搬运 Warp 与 Tensor Core 计算 Warp，ThunderKittens 以 `16×16` 块原语与生产者/消费者模板在保住峰值 MFU 的同时恢复可读性。
- **动态寄存器重分配释放 Warp 专业化潜力：** 压低生产者配额（40 寄存器）直接换取消费者超大累加器（232 寄存器）。
- **超大片上 SRAM + 空间元流水线解锁整层融合：** 取消核函数边界全局屏障把 ~800 次 GPU 启动压缩至 ~3 次，让珍贵的 HBM 带宽几乎 100% 服务于模型权重。

*基于 Stanford CS149 Fall 2025 Lecture 11（`slices/11_SpecializedHardwareProgramming.pdf`，Fall 2025 新增讲次；背景录像 2023 L18）整理。*
