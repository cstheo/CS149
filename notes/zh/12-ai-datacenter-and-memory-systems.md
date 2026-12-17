# AI 数据中心映射：HBM、DRAM 物理机制与多芯片并行

**CS149 Fall 2025 · Part III（GPU、数据并行与 AI 加速器）** · [English](../en/12-ai-datacenter-and-memory-systems.md)  
[相关录像（DRAM 基础）：2023 L19](https://www.youtube.com/watch?v=J7v_ubArrno) · [课程幻灯片](../../slices/12_AI_DatacenterMapping.pdf) · [课程主页](https://gfxcourses.stanford.edu/cs149/fall25/lecture/aidatacenter/)

前置复习：[专用 AI 硬件编程](11-programming-specialized-hardware.md)、[性能优化（二）：局部性与通信](06-locality-communication-and-contention.md)。

> **核心主旨：** 将 AI 从单芯片扩展至千卡数据中心，硅片底层受制于 **DRAM 行缓冲物理特性与 3D 堆叠 HBM 带宽**，集群顶层则取决于将 **DP/TP/PP/EP** 精准映射到纵向扩展（Scale-Up）与横向扩展（Scale-Out）互连，并实现激进的**计算–通信重叠**。

## 数据中心拓扑、AI 并行谱系与计算–通信重叠

前沿 AI 集群——例如 **DGX SuperPOD**（1,024 卡 = 128 节点 × 8 卡）——融合机内超高带宽 **Scale-Up** 域（NVLink 3/4/5）与机间 **Scale-Out** 网络（200–800 Gb/s InfiniBand/RoCE 胖树，配自适应路由与 SHARP 网内归约卸载，计算网与存储网物理隔离）：

| 并行维度 | 切分对象 | 集合通信原语 | 主要系统约束 |
| --- | --- | --- | --- |
| **数据并行（DP）** | Mini-batch 样本 | `AllReduce` 或 `ReduceScatter + AllGather` | 临界批大小；无 ZeRO 时整份权重冗余 |
| **张量并行（TP）** | 层内隐藏维/权重 | 每层阻塞式 `AllReduce` / `RS+AG` | 强依赖机内高带宽 Scale-Up（NVLink） |
| **流水线并行（PP）** | 跨阶段模型层 | 点对点 `Send` / `Recv` | 启动/排空气泡（靠微批次 1F1B 压缩） |
| **专家并行（EP）** | 跨卡 MoE 专家 | `All-to-All` Token 分发 | 专家负载倾斜与跨节点网络拥塞 |
| **序列/上下文并行（SP/CP）** | 序列长度维 | Ring / `AllGather` + `ReduceScatter` | 长上下文激活与 KV Cache 显存扩展 |

![AI 模型多维并行切分全景：数据并行（Batch）、张量并行（Hidden）、序列/上下文并行（Sequence）、流水线并行（Layer）与专家并行（MoE）。](../figures/12-ai-cluster-parallelism.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 12，Slide 36）。*

### 计算–通信重叠量化（844.44 TFLOP 分布式 GEMM）

将 `A[24576×131072] · B[131072×8192]` 沿 $K$ 维切分到 $S$ 颗 RDU，每芯片算局部 `[M×N]` 后经 $S$ 路 `ReduceScatter` 合并：

| RDU 芯片数 | 系统总算力（TFLOP/s） | 计算理论耗时（ms） | 满链路 `ReduceScatter`（ms） | 无重叠理论峰值 | **启用重叠实测利用率** |
| --- | --- | --- | --- | --- | --- |
| **8** | 12,744 | 66.3 | 8.6 | 88.5% | **72%** |
| **16** | 25,488 | 33.1 | 9.7 | 77.0% | **75%** |
| **32** | 50,976 | **16.5** | **15.0** | **52.0%** | **79%** |

若不重叠，32 芯片时通信（15 ms）几乎追平计算（16.5 ms），利用率腰斩至 52%；将流水化 `ReduceScatter` 与 GEMM/权重加载直接重叠后，实测利用率稳步**攀升至 79%**。同理，万亿参数 3D 训练（3,072 卡：`TP=8, PP=64, DP=6`，微批 1、全局批 3,072）依靠细粒度 **GPipe/1F1B** 流水调度维持 ~49% 峰值算力。

## 存储系统物理底层：DRAM 微架构与 3D 堆叠 HBM

### DRAM 真实工作原理（可变延迟与调度器）

每个 DRAM 比特由 1 晶体管 + 1 电容（**1T1C**）构成，约 2 Kbits 排成一行；**读操作具有破坏性**，放电读入**感应放大器（行缓冲 Row Buffer）**后必须在预充电阶段回写原行，故延迟极度依赖行缓冲命中状态：

$$
\boxed{
\text{行冲突（最坏）：}\;\; \underbrace{\text{PRE}}_{\sim 10\text{ ns}} + \underbrace{\text{RAS}}_{\sim 10\text{ ns}} + \underbrace{\text{CAS}}_{\sim 10\text{ ns}} + \text{Burst}
\qquad\text{vs.}\qquad
\text{开行命中（最优）：}\;\; \text{CAS} + \text{Burst}
}
$$

- **榨干 DRAM 引脚带宽的四大机制：**
  1. **突发模式（Burst Mode）：** 从已开行缓冲连续传输多个列节拍，将 PRE/RAS 开销摊薄至整条 64 B 缓存行。
  2. **多 Bank 流水线：** 芯片内独立 Bank 允许控制器在 Bank 0 传输数据时并行对 Bank 1 执行预充电/行激活。
  3. **DIMM 字节交错：** 8 颗 8-bit DRAM 芯片每拍并行吐出 64-bit 字（如 i7-7700K 的 DDR4-2400：$64\text{ b} \times 1.2\text{ GHz} \times 2\text{ DDR} = 19.2\text{ GB/s} \times 2\text{ 通道} = 38.4\text{ GB/s}$）。
  4. **FR-FCFS 内存控制器：** 本质是硬件调度器，优先放行**已开行命中**请求并将碎请求合并为连续突发。

![8 颗 DRAM 芯片组成 64-bit 总线 DIMM 模组架构：由内存控制器统一寻址 bank/row/column，提升聚合带宽并形成 64-bit 最小传输粒度。](../figures/12-dram-dimm-banks.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 12，Slide 57）。*

### 为何 3D 堆叠 HBM 完胜 DDR

传统 CPU 仅拥 64-bit 窄 DDR 通道。**HBM（高带宽内存）**通过**硅通孔（TSV）**将多层 DRAM 晶粒垂直堆叠在**逻辑底座（内存控制器）**之上，经高密短距**硅中介层（Interposer）**紧邻 GPU 互联——将单栈总线暴扩至 **1024-bit**，同时降低每比特能耗与封装面积：
- **AMD Radeon Fury（2015）：** $4\times\text{HBM}$（4,096-bit），512 GB/s。
- **NVIDIA P100（2016）：** $4\times\text{HBM2}$（4,096-bit），720 GB/s，16 GB。
- **NVIDIA H100（2022）：** **$6\times\text{HBM3}$（6,144-bit），3.2 TB/s，80 GB。**

![3D 堆叠高带宽内存（HBM）封装结构：多层 DRAM 芯片通过硅通孔（TSV）与逻辑底座垂直互连，再经 1024-bit 硅中介层紧邻耦合至 GPU/SoC。](../figures/12-hbm-3d-stacking.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 12，Slide 5）。*

## 核心洞察

- **计算–通信重叠抹平强扩展断崖：** 当集群扩张令单卡计算时间缩短至逼近集合通信时间，异步重叠（及数据流 AllReduce 流水）直接决定集群利用率停在 52% 还是 79%。
- **DRAM 是有状态的多 Bank 行缓冲状态机，绝非等延迟随机内存：** 连续突发尽享 ~10 ns CAS 开行命中与 FR-FCFS 红利，随机跨步则反复触发 ~30 ns+ 破坏性 PRE+RAS 冲突。
- **一切访存优化均服从 1200 pJ vs. 1–20 pJ 的能耗悬崖：** 破局只有三条路——把数据放近（SRAM/3D HBM）、把计算搬近数据（PIM / HBM4 逻辑底座），或**以重计算替代重载**。

*基于 Stanford CS149 Fall 2025 Lecture 12（`slices/12_AI_DatacenterMapping.pdf`；DRAM 基础对应录像 2023 L19）整理。*
