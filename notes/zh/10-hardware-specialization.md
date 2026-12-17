# 硬件专用化：Tensor Core、脉动阵列与数据流架构

**CS149 Fall 2025 · Part III（GPU、数据并行与 AI 加速器）** · [English](../en/10-hardware-specialization.md)  
[课程录像：2023 L18](https://www.youtube.com/watch?v=2tAb3EgyjNw) · [课程幻灯片](../../slices/10_Specialized.pdf) · [课程主页](https://gfxcourses.stanford.edu/cs149/fall25/lecture/accelerators/) · [Assignment 4](../../asst4/README.md)

前置复习：[GPU 高效 DNN 执行](09-efficient-dnn-evaluation.md)。

> **核心主旨：** 在移动端与数据中心的刚性功耗封顶下（$\text{Ops/s} = (\text{Ops/J}) \times \text{Watts}$），通用 CPU 几乎把所有能量耗费在**取指/译码/寄存器编排**而非算术本身——推动 AI 专用硅片沿能效谱系演进为 **Tensor Core**、**脉动阵列（TPU）**与无指令的**可重构数据流架构（RDU）**。

## 通用 CPU 为何能效极低

现代乱序 CPU 执行*单条*指令须穿越 I-Cache、TLB 地址翻译、译码/微操作缓存、依赖检查、乱序调度器、寄存器文件 SRAM 读、旁路网络、ALU、写回与退休。真正算术电路微乎其微，控制编排吞噬了绝大部分能量：

- **经典实证剖析：** Hameed 等（ISCA 2010）在 H.264 上测得，即便启用 SIMD，功能单元（FU）功耗占比仍极小，大头全在流水寄存器、寄存器读、数据缓存、控制与取指；Chung 等（MICRO 2010）在 FFT 上表明，ASIC 仅用 CPU 单核约 **1/1000 面积**与 **1/100 功耗**即可达成同等算力（GPU 核面积效率约 CPU 的 5–7×）。

$$
\boxed{
\text{性能（Ops/s）} = \underbrace{\text{能效（Ops/J）}}_{\text{唯有专用化可突破}} \times \underbrace{\text{功耗预算（J/s = Watts）}}_{\text{散热与供电刚性锁死}}
}
$$

| 硬件平台 | 相对 CPU 能效 | 可编程性 | 架构特征与典型代表 |
| --- | --- | --- | --- |
| **高能效 CPU** | $1\times$ | 最高（通用） | 深度乱序 + 大缓存；指令控制能耗占主导 |
| **高吞吐 GPU** | **~$10\times$**（数据并行） | 高（CUDA/Triton） | Warp 锁步 + 复合矩阵 MMA Tensor Core |
| **DSP（VLIW/SIMD）** | ~$10\text{–}20\times$ | 中 | Qualcomm Hexagon（VLIW 每周期发射 29 条异构 RISC 操作） |
| **领域加速器（TPU）** | **~$20\times$** | 中（DSL/XLA） | 256×256 脉动 MAC 阵列（占芯片 ~30% 面积）+ 极简 CISC ISA |
| **FPGA（可重构逻辑）** | ~$50\times$（视负载） | 难（HDL/HLS） | 6 输入 LUT6（64 项查表）+ 硬核 DSP/SRAM/ARM（AWS F1/F2） |
| **固定功能 ASIC** | **$100\text{–}1000\times$** | 无（$10–100M NRE） | 视频编解码器、神经引擎、DE Shaw **Anton 3**（分子动力学快 GPU ~20×） |

## 摊薄指令开销、低精度与 NVIDIA Tensor Core 演进

用单条复合指令驱动海量 MAC 以摊薄译码与寄存器访问，正是 Tensor Core 诞生的底层动因：
- **指令流开销占比（相对有效算术）：** 标量 FP16 FMA = **2000%** $\to$ 4 宽点积 `DP4` = **500%** $\to$ $4\times 4$ 矩阵乘加 `MMA` = **27%**（开销骤降 ~74×！）。
- **低精度数值格式：** **FP32**（1s+8e+23m）$\to$ **BF16**（1s+8e+7m，保持 FP32 动态范围）$\to$ **FP8 `E4M3`**（范围 0–448）/ **`E5M2`**（范围 0–57,344）。乘法器面积与能耗近似随尾数位宽平方缩减，带宽则线性减半。
- **NVIDIA GPU Tensor Core 演进（芯片算力占比 50% → 98%）：**
  - **A100（GA100，108 SMs）：** 每 SM 64 FP32 ALU + 4 Tensor Core（`8×4 × 4×8` FP16→FP32 MMA）= 19.5 FP32 vs. **312 FP16 Tensor TFLOP/s**（89% 来自 Tensor Core）。
  - **H100（TSMC 4 nm，800 亿晶体管，144 SMs，80 GB HBM3）：** 第 4 代 Tensor Core（`16×16×16` MMA）达 **989 FP16 Tensor TFLOP/s** vs. 67 FP32（94%）。引入 **TMA**（单线程异步批量张量拷贝引擎 + 硬件地址生成 + `mbarrier`）与**线程块簇（Thread-Block Cluster）**（跨 CPC 至多 16 个同驻块共享 256 KB/SM SMEM）。
  - **B100：** Tensor Core 由 SMEM 与新增专用 **TMEM** 直接喂数，**单线程**即可发射异步 `tcgen05.mma` 批次（`tcgen05.alloc → cp.async.bulk.tensor → tcgen05.mma/commit → tcgen05.fence`）——不再依赖 Warp 驱动张量计算（峰值算力占比高达 **98%**）。

![NVIDIA H100 SM 微架构：4 个子核配备第四代 16×16×16 Tensor Core、专用张量内存加速器（TMA）及 256 KB 共享内存/L1。](../figures/10-h100-gpu-sm.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 10，Slide 39）。*

## 三大 AI 加速器硬件架构横评：GPU vs. TPU 脉动阵列 vs. RDU 数据流

### Google TPU 与脉动阵列工作原理

TPU v1 把 **~30% 芯片面积**直接倾注在 $256\times 256$ 脉动 MAC 矩阵单元上，控制区极小，指令集仅含 `read_host_memory`、`read_weights`、`matrix_multiply`、`activate` 等寥寥几条。
- **波前执行推演（4×4 权重固定网格算 `y = Wx`）：** 权重 $w_{ij}$ 预先常驻各 PE。第 1 拍 $x_0$ 进入 `PE(0,0)` 算 $x_0 w_{00}$；第 2 拍 $x_1$ 进入第 0 行，同时 $x_0 w_{00}$ 下传至 `PE(1,0)`、$x_0$ 右传至 `PE(0,1)`。经 $n$ 拍首列输出就绪，经 $2n$ 拍全部 $y_j = \sum_i x_i w_{ij}$ 汇聚至底部 32 位累加器。推广到**矩阵乘 `C(8×4096) = A(8×8)·B(8×4096)`**：将 $B$ 的多列错拍连续流过固定权重 $A$，由 4,096 组列累加器原地收集 $C$。
- **SIMD vs. 脉动阵列：** SIMD 由集中指令流驱动并反复经全局寄存器通信；脉动阵列则是**数据驱动波前**、分布式控制与近邻直连，单位面积与单位瓦特算力远胜 SIMD。

![Google TPU v1 硬件架构框图（Jouppi 等 2017）：包含每周期 64K MAC 的矩阵乘法单元、权重 FIFO、统一片上缓冲与累加器流水线。](../figures/10-google-tpu-v1-arch.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 10，Slide 50）。*

![权重固定 4×4 脉动阵列执行 Y = WX 的波前数据流：激活值横向脉动传递，部分和纵向逐拍累加并汇入底部 32 位累加器。](../figures/10-systolic-array-dataflow.png)

*截取自 Stanford CS149 Fall 2025 课件（Lecture 10，Slide 58）。*

### 可重构数据流（Plasticine / SambaNova RDU）与“理想 AI 加速器”

AI 模型天然是**数据流图**（`GEMM → Pool → GEMM → Softmax`）。**可重构数据流单元（RDU）**彻底废除指令流，将计算图**空间展开**在由 **PMU**（片上 SRAM 草稿纸）、**PCU**（块级 GEMM + Map/Reduce 计算单元）与可编程开关组成的二维网格上——让 FlashAttention（`QKᵀ → Mask → Softmax → Dropout → PV`）像流水线一样逐块邻接流过，零 HBM 往返。

| 理想 AI 加速器五项特质 | 核心作用 | NVIDIA H100/B100 | RDU（SN40L） |
| --- | --- | --- | --- |
| **1. 分块张量原语（`16×16` / `32×32`）** | 榨干 GEMM TFLOPs、压缩控制开销 | 是（Tensor Core） | 是（PCU） |
| **2. 异步计算** | 重叠算术与访存 | 是（`mma_async`） | 是（数据流） |
| **3. 异步访存** | 隐藏 HBM 延迟 | 是（`TMA + TMEM`） | 是（`AGCU`） |
| **4. 异步片间通信** | 重叠集合通信 | 部分（TB Cluster） | 是（流式直通） |
| **5. 计算单元间流式直连** | 无 HBM 往返整层融合 | 较弱 | **是（原生网格）** |

## 核心洞察

- **专用化是提升 Ops/Joule 的唯一剩余杠杆：** 剥离取指/译码/寄存器编排可带来 $10\times$（GPU）直至 $1000\times$（ASIC）的能效跃升。
- **空间排布取代时间轴寄存器调度：** 脉动阵列在单次 GEMM 内消灭寄存器往返，RDU 进一步在整张计算图尺度消灭指令与片外中间张量。
- **警惕“硬件彩票”（Hardware Lottery，Sara Hooker 2020）：** 极度擅长稠密 GEMM 的 TPU/GPU 托举了 Transformer 胜出，后者又反向驱动硅片进一步特化——主流模型架构往往反映的是硅片生态位，而非绝对算法最优。

*基于 Stanford CS149 Fall 2025 Lecture 10（`slices/10_Specialized.pdf`）与公开录像（2023 L18）整理。*
