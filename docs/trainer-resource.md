---
title: 理想重叠是否需要同时占用同一资源
---

# 理想重叠是否需要同时占用同一资源

[手册目录](index.md) · [整合 rollout 实验](cpu-rollout-pipeline.md)

前面的 CPU 模型允许计算、优化器与 push 按各自固定时长独立推进。现在先做一个资源可行性检查：如果三者都必须独占同一训练器资源，原时间线还能成立吗？这个假设是一种严格的对照，不能直接当成真实 GPU、HBM 或 PCIe 的资源模型。

## 从已有 trace 检查交叠

`audit_trainer_resource.py` 读取整合实验的 JSON。把 `compute_start–compute_end` 与 `optimizer_start–optimizer_end` 归为训练区间，把 `publish_start–push_end` 归为 push 区间；不计等待区间、pull 和生成。所有区间采用左闭右开边界，前一段结束与后一段开始的同一时刻不算冲突。

脚本用事件扫描计算三类量：所有任务时长之和 `resource_service_seconds`、至少一个任务在运行的时间 `resource_busy_seconds`、训练与 push 同时运行的时间 `train_push_overlap_seconds`。它另外检查每类任务内部没有交叠。在这两类各最多一个任务的前提下，`服务总量 = 忙碌并集 + 交叠时间`。

这里检查的是排程中的资源需求。公开 v0.4.0 控制器确实允许上一轮 push 与下一轮前向反向重叠，但“控制依赖允许并行”还需要结合实际资源占用判断收益。 [上游控制依赖](https://github.com/pytorch/torchtitan/blob/45e33cd413b64cb37a7840cfd3c9765d3c639ae1/torchtitan/rl/controller/controller.py#L1175-L1220)

## 九组可复算结果

沿用 24 个 group、两个生成 worker、一个慢任务；计算 1 秒、优化器 1 秒、push 3 秒、pull 0 秒。每一组都需要 `24 × (1 + 1 + 3) = 120` 资源服务秒。若这三类操作必须独占同一资源，则整个作业总时间至少为 120 秒。这个下界没有另加启动、生成空等或最终排空。

| target | 模式 | 原模拟总秒数 | 资源忙碌并集 | 训练/push 交叠 | 同时使用者峰值 |
| --- | --- | --- | --- | --- | --- |
| 0 | combined | 178 | 120 | 0 | 1 |
| 0 | split | 178 | 120 | 0 | 1 |
| 0 | inline_push | 178 | 120 | 0 | 1 |
| 1 | combined | 102 | 98 | 22 | 2 |
| 1 | split | 102 | 98 | 22 | 2 |
| 1 | inline_push | 124 | 120 | 0 | 1 |
| 3 | combined | 99 | 97 | 23 | 2 |
| 3 | split | 99 | 97 | 23 | 2 |
| 3 | inline_push | 122 | 120 | 0 | 1 |

例如 target 为 3 的 `split` 时间线在 97 秒忙碌并集里安排了 120 秒服务，有 23 秒需要两个使用者同时运行。若资源必须独占，这条 99 秒排程不成立。`inline_push` 没有这类交叠，122 秒也超过服务下界，但这只能说明通过了此项必要检查，不能保证它在所有真实硬件约束下都可实现。 [完整 CSV](trainer-resource-audit.csv)

## 手算边界与运行命令

一个独立区间案例：计算为 `[0,3)`，优化器为 `[3,4)`，push 为 `[2,5)`。服务总量是 `3 + 1 + 3 = 7`，并集为 5 秒，交叠为 `[2,4)` 的 2 秒。计算和优化器在第 3 秒接续，没有额外重复计数。若把 push 改为 `[4,6)`，交叠变为 0。

```bash
python3 simulate_rollout_pipeline.py --push-time 3 --pull-time 0 --json | python3 audit_trainer_resource.py
python3 simulate_rollout_pipeline.py --push-time 3 --pull-time 0 --json | python3 audit_trainer_resource.py > docs/trainer-resource-audit.csv
python3 -m unittest test_audit_trainer_resource -v
```

三项新测试包含手算交叠、零时长、非法区间，以及 54 组模型设置的服务记账和对照：单槽位、零 push 或 `inline_push` 时，训练/push 交叠都为零。CSV 与表格均已复算。全部数据来自独立 CPU 模型，没有读取设备 profiler 或运行 GPU 训练。

这一步没有重新调度，也没有实现共享带宽。不能把 23 秒直接加回原运行时间来预测新的作业耗时；实际延迟会改变槽位释放、生成开始和采样版本。后续应明确选择资源串行、固定带宽共享或实测竞争曲线，再让事件循环重新计算这些依赖。此前的理想时间线和本页的独占假设分别提供对照条件。

后续已实现 [push 优先的独占资源调度](exclusive-pipeline.md)，可复算禁止交叠后的槽位与版本事件。
