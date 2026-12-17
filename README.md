# CS149: Parallel Computing

Course materials, lecture slides, bilingual study notes, and programming assignments for **Stanford CS149 (Fall 2025)**, taught by Kayvon Fatahalian and Kunle Olukotun.

- **Course Website:** [gfxcourses.stanford.edu/cs149/fall25](https://gfxcourses.stanford.edu/cs149/fall25/) ([Lectures & Readings](https://gfxcourses.stanford.edu/cs149/fall25/lecture/))
- **Official GitHub Organization:** [github.com/stanford-cs149](https://github.com/stanford-cs149)
- **YouTube Playlist (Stanford Online 2023 — officially linked by Fall 2025):** [CS149 Parallel Computing](https://www.youtube.com/playlist?list=PLoROMvodv4rMp7MTFr4hQsDEcX7Bx6Odp)

## Repository Layout

- `notes/` — Symmetric bilingual (`en/` & `zh/`) study notes for Lectures 01–18 with 47 shared slide captures from the official Fall 2025 decks in `notes/figures/` ([Bilingual Portal](notes/README.md) · [English](notes/en/README.md) · [中文版](notes/zh/README.md)).
- `slices/` — Official Fall 2025 PDF lecture slide decks (`01_efficiency.pdf` – `18_transactionalmem.pdf`).
- `asst1/` — Assignment 1: Analyzing Parallel Program Performance on a Quad-Core CPU (`stanford-cs149/asst1`).
- `asst2/` — Assignment 2: Building a Task Execution Library from the Ground Up (`stanford-cs149/asst2`).
- `asst3/` — Assignment 3: A Simple CUDA Renderer (`stanford-cs149/asst3`).
- `asst4/` — Assignment 4: Programming a Machine Learning Accelerator — Trainium2 (`stanford-cs149/asst4-trainium2`).
- `asst5/` — Assignment 5: Write a Fast CUDA Kernel (`stanford-cs149/asst5-kernels`).

## Assignments

| # | Due (Fall 2025) | Topic | Starter Code | Upstream |
| --- | --- | --- | --- | --- |
| 1 | Oct 6 | Performance Analysis on a Quad-Core CPU (pthreads, ISPC, AVX) | [asst1/](asst1/README.md) | [asst1](https://github.com/stanford-cs149/asst1) |
| 2 | Oct 16 | Building a Task Execution Library (task graph runtime & scheduling) | [asst2/](asst2/README.md) | [asst2](https://github.com/stanford-cs149/asst2) |
| 3 | Oct 30 | A Circle Renderer in CUDA (prefix sum, shared memory, GPU parallelism) | [asst3/](asst3/README.md) | [asst3](https://github.com/stanford-cs149/asst3) |
| 4 | Nov 13 | Fused Conv+MaxPool on AWS Trainium2 Accelerator (NKI) | [asst4/](asst4/README.md) | [asst4-trainium2](https://github.com/stanford-cs149/asst4-trainium2) |
| 5 | Dec 4 | Write a Fast Kernel (high-performance CUDA kernel engineering) | [asst5/](asst5/README.md) | [asst5-kernels](https://github.com/stanford-cs149/asst5-kernels) |

## Lectures (Fall 2025)

| # | Date | Topic | Slides | Course Page | Recording (2023) | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| 01 | Sep 23 | Why Parallelism? Why Efficiency? | [01_efficiency.pdf](slices/01_efficiency.pdf) | [Page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/efficiency/) | [YouTube L1](https://www.youtube.com/watch?v=V1tINV2-9p4) | [EN](notes/en/01-why-parallelism-and-efficiency.md) · [中文](notes/zh/01-why-parallelism-and-efficiency.md) |
| 02 | Sep 25 | A Modern Multi-Core Processor (Part I) | [02_basicarch.pdf](slices/02_basicarch.pdf) | [Page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/multicore1/) | [YouTube L2](https://www.youtube.com/watch?v=CKmNpAO5rS4) | [EN](notes/en/02-modern-multicore-processor.md) · [中文](notes/zh/02-modern-multicore-processor.md) |
| 03 | Sep 30 | Multi-Core Architecture (Part II) + ISPC | [03_multicore2-ispc.pdf](slices/03_multicore2-ispc.pdf) | [Page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/multicore2/) | [YouTube L3](https://www.youtube.com/watch?v=F4bVSyz_jxo) | [EN](notes/en/03-multicore-bandwidth-and-ispc.md) · [中文](notes/zh/03-multicore-bandwidth-and-ispc.md) |
| 04 | Oct 02 | Parallelizing Code: An Example Thought Process | [04_progbasics.pdf](slices/04_progbasics.pdf) | [Page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/thoughtprocess/) | [YouTube L4](https://www.youtube.com/watch?v=0-ztm8SKq70) | [EN](notes/en/04-parallel-programming-basics.md) · [中文](notes/zh/04-parallel-programming-basics.md) |
| 05 | Oct 07 | Program Optimization 1: Work Distribution & Scheduling | [05_progperf1.pdf](slices/05_progperf1.pdf) | [Page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/perfopt1/) | [YouTube L5](https://www.youtube.com/watch?v=mmO2Ri_dJkk) | [EN](notes/en/05-work-distribution-and-scheduling.md) · [中文](notes/zh/05-work-distribution-and-scheduling.md) |
| 06 | Oct 09 | Program Optimization 2: Locality, Communication & Contention | [06_progperf2.pdf](slices/06_progperf2.pdf) | [Page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/perfopt2/) | [YouTube L6](https://www.youtube.com/watch?v=Mhdny2JNhmc) | [EN](notes/en/06-locality-communication-and-contention.md) · [中文](notes/zh/06-locality-communication-and-contention.md) |
| 07 | Oct 14 | GPU Architecture and CUDA Programming | [07_gpuarch.pdf](slices/07_gpuarch.pdf) | [Page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/gpuarch/) | [YouTube L7](https://www.youtube.com/watch?v=qQTDF0CBoxE) | [EN](notes/en/07-gpu-architecture-and-cuda.md) · [中文](notes/zh/07-gpu-architecture-and-cuda.md) |
| 08 | Oct 16 | Data-Parallel Thinking | [08_dataparallel.pdf](slices/08_dataparallel.pdf) | [Page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/dataparallel/) | [YouTube L8](https://www.youtube.com/watch?v=Ba3TqxSgnTk) | [EN](notes/en/08-data-parallel-thinking.md) · [中文](notes/zh/08-data-parallel-thinking.md) |
| 09 | Oct 21 | Efficiently Evaluating DNNs on GPUs | [09_dnneval.pdf](slices/09_dnneval.pdf) | [Page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/dnninference/) | [YouTube L10](https://www.youtube.com/watch?v=qbKtU0X6-WU) | [EN](notes/en/09-efficient-dnn-evaluation.md) · [中文](notes/zh/09-efficient-dnn-evaluation.md) |
| 10 | Oct 23 | Hardware Specialization | [10_Specialized.pdf](slices/10_Specialized.pdf) | [Page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/accelerators/) | [YouTube L18](https://www.youtube.com/watch?v=2tAb3EgyjNw) | [EN](notes/en/10-hardware-specialization.md) · [中文](notes/zh/10-hardware-specialization.md) |
| 11 | Oct 28 | Programming Systems for Specialized Hardware | [11_SpecializedHardwareProgramming.pdf](slices/11_SpecializedHardwareProgramming.pdf) | [Page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/proghardware/) | [YouTube L18](https://www.youtube.com/watch?v=2tAb3EgyjNw) *(bg)* | [EN](notes/en/11-programming-specialized-hardware.md) · [中文](notes/zh/11-programming-specialized-hardware.md) |
| 12 | Oct 30 | Mapping AI Applications to the Datacenter Computer | [12_AI_DatacenterMapping.pdf](slices/12_AI_DatacenterMapping.pdf) | [Page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/aidatacenter/) | [YouTube L19](https://www.youtube.com/watch?v=J7v_ubArrno) *(DRAM)* | [EN](notes/en/12-ai-datacenter-and-memory-systems.md) · [中文](notes/zh/12-ai-datacenter-and-memory-systems.md) |
| 13 | Nov 06 | Domain-Specific Systems & AI-Driven Optimization | [13_autooptimize.pdf](slices/13_autooptimize.pdf) | [Page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/aiperfoptimization/) | [YouTube L15](https://www.youtube.com/watch?v=sRuyBNxCkGQ) | [EN](notes/en/13-dsls-and-auto-optimization.md) · [中文](notes/zh/13-dsls-and-auto-optimization.md) |
| 14 | Nov 11 | Cache Coherence | [14_coherence.pdf](slices/14_coherence.pdf) | [Page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/cachecoherence/) | [YouTube L11](https://www.youtube.com/watch?v=lrCfG2CPDEw) | [EN](notes/en/14-cache-coherence.md) · [中文](notes/zh/14-cache-coherence.md) |
| 15 | Nov 13 | Implementing Synchronization + Memory Consistency | [15_consistency.pdf](slices/15_consistency.pdf) | [Page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/sync_consistency/) | [YouTube L12](https://www.youtube.com/watch?v=nFXWmo9MFiY) | [EN](notes/en/15-memory-consistency.md) · [中文](notes/zh/15-memory-consistency.md) |
| 16 | Nov 20 | Fine-Grained Locking & Lock-Free Programming | [16_finegrainedlock.pdf](slices/16_finegrainedlock.pdf) | [Page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/finegrainedsync/) | [YouTube L13](https://www.youtube.com/watch?v=GA1ObImqaMo) | [EN](notes/en/16-locks-and-lock-free.md) · [中文](notes/zh/16-locks-and-lock-free.md) |
| 17 | Dec 02 | Transactional Memory (Part I) | [17_transactionalmem.pdf](slices/17_transactionalmem.pdf) | [Page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/transactions/) | [YouTube L16](https://www.youtube.com/watch?v=rFFf3WIJ7BA) | [EN](notes/en/17-transactional-memory-concepts.md) · [中文](notes/zh/17-transactional-memory-concepts.md) |
| 18 | Dec 04 | Transactional Memory (Part II) + Course Wrap-Up | [18_transactionalmem.pdf](slices/18_transactionalmem.pdf) | [Page](https://gfxcourses.stanford.edu/cs149/fall25/lecture/wrapup/) | [L17](https://www.youtube.com/watch?v=Tbk1vnYLQqI) · [L19](https://www.youtube.com/watch?v=J7v_ubArrno) | [EN](notes/en/18-transactional-memory-impl-and-wrapup.md) · [中文](notes/zh/18-transactional-memory-impl-and-wrapup.md) |
