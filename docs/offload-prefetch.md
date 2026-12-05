---
title: DistMuon offload 预取与双槽位生命周期
---

# DistMuon offload 预取与双槽位生命周期

[手册目录](index.md) · [独占资源的调度对照](exclusive-pipeline.md) · [Activation offload](activation-offload.md)

数据传输能否与计算重叠，除了资源条件，还取决于缓冲区什么时候可以重用。TorchTitan #6453 为 DistMuon 的 CPU offload 加入异步通信和双槽位传输流水线。本文核对合并提交 `a6a82b01`，并用独立 CPU 算例检查槽位生命周期。该功能不属于项目固定的 v0.4.0。 [官方改动](https://github.com/pytorch/torchtitan/pull/6453)

## 两层预取，不同的等待条件

外层 bucket 调度器可以提前提交下一组输入交换，CPU 参数存储自动启用异步 bucket 通信；lookahead 可以跨过 local-only bucket。结果消费和缓冲区复用前仍有等待。内层在 CPU 存储且 `ns_device="accelerator"` 时，把 Newton–Schulz 计算所需视图搬到 accelerator，再将结果送回 CPU。动量、参数、梯度和 redistribution 缓冲区仍在存储设备上。 [DistMuon 的适用条件](https://github.com/pytorch/torchtitan/blob/a6a82b012327a3041ea1c3cf190855ed42294062/torchtitan/distributed/flex_shard/dist_muon.py#L217-L232) · [bucket lookahead](https://github.com/pytorch/torchtitan/blob/a6a82b012327a3041ea1c3cf190855ed42294062/torchtitan/distributed/flex_shard/_optimizer_reshard_runtime.py#L459-L535)

`_HostComputeStager` 使用两个槽位、各自复用一个 pinned host buffer，并为 H2D 和 D2H 创建 stream。NS 使用调用 `run` 时的当前计算 stream。其依赖如下：

| 阶段 | 必须等什么 | 完成后记录什么 |
| --- | --- | --- |
| 复用同一槽位 | 旧任务 D2H 完成，旧结果已由 finalize 消费 | 可以准备下一份输入 |
| H2D | 槽位可用；传输 stream 的已有工作 | `ready` |
| NS 计算 | `ready` | `computed` |
| D2H | `computed` | `done` |
| 主机 finalize | `done` | 结果已消费 |

`finish()` 等待完成事件后调用 finalize；pending 达到两项时就先消费最早一项。所有回调在调用线程运行，预取不依靠新增 Python executor。容量在构造和加载 checkpoint 时准备；step 结束可释放 accelerator scratch，而 pinned host 容量保留。 [双槽位及事件实现](https://github.com/pytorch/torchtitan/blob/a6a82b012327a3041ea1c3cf190855ed42294062/torchtitan/distributed/flex_shard/_optimizer_reshard_runtime.py#L950-L1046)

因此 `non_blocking=True` 不是可以立即覆写 host 输入的依据。这里同一个 host buffer 服务输入和输出，其正确性依赖传输顺序、事件和消费完成共同约束。

## 四个任务的独立 CPU 算例

假设 H2D、计算、D2H 三个引擎独立，每任务分别需 2、3、1 个虚拟秒，prepare/finalize 耗时为零。两个槽位交替使用，直到 D2H 完成才释放。这个小模型没有实现上游的 Gloo 通信、真实 stream、分配器或优化器数学。

| 任务 | 槽位 | H2D | 计算 | D2H |
| --- | --- | --- | --- | --- |
| 0 | 0 | 0–2 | 2–5 | 5–6 |
| 1 | 1 | 2–4 | 5–8 | 8–9 |
| 2 | 0 | 6–8 | 8–11 | 11–12 |
| 3 | 1 | 9–11 | 11–14 | 14–15 |

任务 2 不能在第 4 秒直接重用槽位 0，要等任务 0 在第 6 秒完成 D2H。单槽位时四任务依次完成，需要 `4 × (2 + 3 + 1) = 24` 秒；此双槽位假设下为 15 秒。这个差值是算例结果，不能用来预测实际 DistMuon 加速比。

```bash
python3 demo_staging_slots.py
```

脚本核对手算时间点，并检查 1、4、8 个任务分别使用一或两个槽位的六组资源/生命周期案例：各引擎内部不交叠，计算不早于 H2D，D2H 不早于计算，同槽位不提前复用。

## 怎样记录内存与性能证据

Pinned host 容量和 accelerator scratch 应分开记。例如每槽预留 32 MiB，两个槽的 host 预算就是 64 MiB；它不会因为某一步 accelerator scratch 释放而自动消失。真实容量来自所需形状、dtype 和计划的最大需求，并非这个示例值。

实际对照还应同时记录 bucket 布局、参数存储设备、NS 设备、调用 stream、慢 rank 的优化器耗时、完整 step 耗时，以及 allocated/reserved/pinned host 容量。上游已报告硬件实验，本项目只核对公开实现和运行独立 CPU 算例，未复现那些 GPU/NPU 测量。下一步将把可校准的共享速率与明确的缓冲区生命周期一起纳入对照。
