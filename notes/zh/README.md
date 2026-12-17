# CS149 Fall 2025 课程学习笔记（中文版）

**授课教师：** Kayvon Fatahalian & Kunle Olukotun · [English Index](../en/README.md)  
**官方资料：** [CS149 Fall 2025 官网](https://gfxcourses.stanford.edu/cs149/fall25/) · [仓库总览](../../README.md) · [YouTube 官方播放列表（2023 公开录像）](https://www.youtube.com/playlist?list=PLoROMvodv4rMp7MTFr4hQsDEcX7Bx6Odp)

> **结合 `PLAN.md` 与 `Blueprint.md`（打通“硬件架构 → 系统软件 → AI 负载”全栈视野）的精读建议：** 优先吃透标注 **`★ 核心`** 的讲次——覆盖多核 CPU/SIMD/多线程与性能模型（`01–06`）、GPU/CUDA 与 DNN/AI 专用加速器及 DRAM/HBM 物理机制（`07–12`）、缓存一致性/内存一致性/无锁并发（`14–16`）；随后通读 **`视野`** 讲次（`13`、`17–18`）补齐 Halide/LLM 自动调优与事务内存。

## 全课程章节笔记目录（Lectures 01–18）

| 编号 | 模块 | 专题（中文版） | English | 官方幻灯片（Fall 2025） | 公开录像（2023） | 优先级 |
| --- | --- | --- | --- | --- | --- | --- |
| 01 | I · CPU 架构与抽象 | [为何并行？为何追求效率？](01-why-parallelism-and-efficiency.md) | [EN](../en/01-why-parallelism-and-efficiency.md) | [01_efficiency.pdf](../../slices/01_efficiency.pdf) | [L1](https://www.youtube.com/watch?v=V1tINV2-9p4) | ★ 核心 |
| 02 | I · CPU 架构与抽象 | [现代多核处理器（上）：多核、SIMD 与硬件多线程](02-modern-multicore-processor.md) | [EN](../en/02-modern-multicore-processor.md) | [02_basicarch.pdf](../../slices/02_basicarch.pdf) | [L2](https://www.youtube.com/watch?v=CKmNpAO5rS4) | ★ 核心 |
| 03 | I · CPU 架构与抽象 | [现代多核架构（下）：延迟/带宽与 ISPC SPMD 抽象](03-multicore-bandwidth-and-ispc.md) | [EN](../en/03-multicore-bandwidth-and-ispc.md) | [03_multicore2-ispc.pdf](../../slices/03_multicore2-ispc.pdf) | [L3](https://www.youtube.com/watch?v=F4bVSyz_jxo) | ★ 核心 |
| 04 | I · CPU 架构与抽象 | [并行化思维流程：分解、分配、编排与映射](04-parallel-programming-basics.md) | [EN](../en/04-parallel-programming-basics.md) | [04_progbasics.pdf](../../slices/04_progbasics.pdf) | [L4](https://www.youtube.com/watch?v=0-ztm8SKq70) | ★ 核心 |
| 05 | II · 并行性能优化 | [性能优化（一）：负载均衡、动态调度与工作窃取](05-work-distribution-and-scheduling.md) | [EN](../en/05-work-distribution-and-scheduling.md) | [05_progperf1.pdf](../../slices/05_progperf1.pdf) | [L5](https://www.youtube.com/watch?v=mmO2Ri_dJkk) | ★ 核心 |
| 06 | II · 并行性能优化 | [性能优化（二）：局部性、通信、争用与 Roofline](06-locality-communication-and-contention.md) | [EN](../en/06-locality-communication-and-contention.md) | [06_progperf2.pdf](../../slices/06_progperf2.pdf) | [L6](https://www.youtube.com/watch?v=Mhdny2JNhmc) | ★ 核心 |
| 07 | III · GPU 与 AI 硬件 | [GPU 架构与 CUDA 编程模型](07-gpu-architecture-and-cuda.md) | [EN](../en/07-gpu-architecture-and-cuda.md) | [07_gpuarch.pdf](../../slices/07_gpuarch.pdf) | [L7](https://www.youtube.com/watch?v=qQTDF0CBoxE) | ★ 核心 |
| 08 | III · GPU 与 AI 硬件 | [数据并行思维：Map、Fold、Scan 与分段扫描](08-data-parallel-thinking.md) | [EN](../en/08-data-parallel-thinking.md) | [08_dataparallel.pdf](../../slices/08_dataparallel.pdf) | [L8](https://www.youtube.com/watch?v=Ba3TqxSgnTk) | ★ 核心 |
| 09 | III · GPU 与 AI 硬件 | [GPU 高效 DNN 执行：GEMM、算子融合与 FlashAttention](09-efficient-dnn-evaluation.md) | [EN](../en/09-efficient-dnn-evaluation.md) | [09_dnneval.pdf](../../slices/09_dnneval.pdf) | [L10](https://www.youtube.com/watch?v=qbKtU0X6-WU) | ★ 核心 |
| 10 | III · GPU 与 AI 硬件 | [硬件专用化：Tensor Core、脉动阵列与数据流架构](10-hardware-specialization.md) | [EN](../en/10-hardware-specialization.md) | [10_Specialized.pdf](../../slices/10_Specialized.pdf) | [L18](https://www.youtube.com/watch?v=2tAb3EgyjNw) | ★ 核心 |
| 11 | III · GPU 与 AI 硬件 | [专用 AI 硬件编程：TMA/TMEM、ThunderKittens 与元流水线](11-programming-specialized-hardware.md) | [EN](../en/11-programming-specialized-hardware.md) | [11_SpecializedHardwareProgramming.pdf](../../slices/11_SpecializedHardwareProgramming.pdf) | [L18](https://www.youtube.com/watch?v=2tAb3EgyjNw) *（背景）* | ★ 核心 |
| 12 | III · GPU 与 AI 硬件 | [AI 数据中心映射：HBM、DRAM 物理机制与多芯片并行](12-ai-datacenter-and-memory-systems.md) | [EN](../en/12-ai-datacenter-and-memory-systems.md) | [12_AI_DatacenterMapping.pdf](../../slices/12_AI_DatacenterMapping.pdf) | [L19](https://www.youtube.com/watch?v=J7v_ubArrno) *（DRAM）* | ★ 核心 |
| 13 | III · GPU 与 AI 硬件 | [领域专用语言（Halide）与 AI 驱动自动性能优化](13-dsls-and-auto-optimization.md) | [EN](../en/13-dsls-and-auto-optimization.md) | [13_autooptimize.pdf](../../slices/13_autooptimize.pdf) | [L15](https://www.youtube.com/watch?v=sRuyBNxCkGQ) | 视野 |
| 14 | IV · 一致性与同步 | [缓存一致性：SWMR、MSI/MESI、目录协议与伪共享](14-cache-coherence.md) | [EN](../en/14-cache-coherence.md) | [14_coherence.pdf](../../slices/14_coherence.pdf) | [L11](https://www.youtube.com/watch?v=lrCfG2CPDEw) | ★ 核心 |
| 15 | IV · 一致性与同步 | [内存一致性模型：SC、TSO/PSO/弱序、内存屏障与 SC-for-DRF](15-memory-consistency.md) | [EN](../en/15-memory-consistency.md) | [15_consistency.pdf](../../slices/15_consistency.pdf) | [L12](https://www.youtube.com/watch?v=nFXWmo9MFiY) | ★ 核心 |
| 16 | IV · 一致性与同步 | [锁实现、细粒度同步与无锁数据结构（ABA 与 Hazard Pointers）](16-locks-and-lock-free.md) | [EN](../en/16-locks-and-lock-free.md) | [16_finegrainedlock.pdf](../../slices/16_finegrainedlock.pdf) | [L13](https://www.youtube.com/watch?v=GA1ObImqaMo) | ★ 核心 |
| 17 | IV · 一致性与同步 | [事务内存（上）：声明式语义、可组合性与设计空间](17-transactional-memory-concepts.md) | [EN](../en/17-transactional-memory-concepts.md) | [17_transactionalmem.pdf](../../slices/17_transactionalmem.pdf) | [L16](https://www.youtube.com/watch?v=rFFf3WIJ7BA) | 视野 |
| 18 | IV · 一致性与同步 | [事务内存（下）：STM/HTM 实现（RTM/TCC）与全课总结](18-transactional-memory-impl-and-wrapup.md) | [EN](../en/18-transactional-memory-impl-and-wrapup.md) | [18_transactionalmem.pdf](../../slices/18_transactionalmem.pdf) | [L17](https://www.youtube.com/watch?v=Tbk1vnYLQqI) · [L19](https://www.youtube.com/watch?v=J7v_ubArrno) | 视野 |

*说明：本套中英双语笔记严格基于 Stanford CS149 Fall 2025 官方 PDF 幻灯片（`slices/01_efficiency.pdf` – `18_transactionalmem.pdf`）、Fall 2025 课程官网及官网指定的 Stanford Online 2023 公开录像整理，并配有 `../figures/` 中截取自官方 Fall 2025 课件的 47 张架构与原理图。*
