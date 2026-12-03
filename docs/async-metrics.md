---
title: 异步日志的采集窗口与输出时刻
---

# 异步日志的采集窗口与输出时刻

[手册目录](index.md) · [吞吐测量](throughput.md) · [运行记录](run-records.md)

训练日志晚一步出现，是否意味着当前步骤变慢？TorchTitan #6132 把普通 Trainer 的指标读取推迟到下一步计算发出后，让主机准备下一批输入时不必先等设备上的优化器完成。本文核对合并提交 `9a03490a`，不能直接套用到项目固定的 v0.4.0。 [官方改动](https://github.com/pytorch/torchtitan/pull/6132)

## 采集、等待和写出分开发生

| 位置 | 固定版本里的行为 |
| --- | --- |
| `MetricsProcessor.log_async` | 保存当前 step、窗口、token 数、数据加载时间与峰值显存，并对张量发起非阻塞主机拷贝 |
| 下一步 `Trainer.train_step` | 发出前向反向后调用 `flush()`，再执行本步优化器 |
| `MetricsProcessor.flush` | 等待采集窗口的结束事件，读取已拷贝的数值，按保存的 step 写出 |
| 验证和正常训练结束前 | 额外 flush，避免最后一条正常训练日志留在队列中 |
| 其他调用方使用 `log()` | 仍然执行 `log_async()` 后立即 `flush()` |

因此训练到第 N+1 步时，终端可能刚打印第 N 步的指标。比较两次运行应按记录的 step 和测量窗口对齐。该实现保存一个 pending 记录，`log_async` 入口也会先 flush 之前的 pending；调用方没有及时 flush 时，再次采集仍可能等待旧记录。 [采集与 flush 实现](https://github.com/pytorch/torchtitan/blob/9a03490a06bf9761317b8f6fe14829177d7d3862/torchtitan/observability/metrics.py#L582-L672) · [Trainer 调用顺序](https://github.com/pytorch/torchtitan/blob/9a03490a06bf9761317b8f6fe14829177d7d3862/torchtitan/trainer.py#L390-L492)

设备可用时，窗口起止由设备事件计时，结束事件排在主机拷贝之后的同一 stream 上；flush 等结束事件后计算持续时间。没有 accelerator 时才用主机时钟。token 数和加载时间等统计在采集时保存，下一步在 flush 前获取的数据不会追加到上一条记录里。`reset()` 则建立下一段窗口，使训练和验证窗口分开，并排除该步之后保存 checkpoint 的时间。 [时间辅助函数](https://github.com/pytorch/torchtitan/blob/9a03490a06bf9761317b8f6fe14829177d7d3862/torchtitan/observability/metrics.py#L120-L168) · [采集快照](https://github.com/pytorch/torchtitan/blob/9a03490a06bf9761317b8f6fe14829177d7d3862/torchtitan/observability/metrics.py#L625-L657) · [窗口 reset](https://github.com/pytorch/torchtitan/blob/9a03490a06bf9761317b8f6fe14829177d7d3862/torchtitan/observability/metrics.py#L734-L744)

## 一个能复算的窗口错配案例

假设某个单数据并行副本的训练窗口有 4,096 个 token，事件计时为 128 毫秒。日志到主机输出时，从同一零点已过去 160 毫秒；下一步又获取了 1,024 个 token。以下只是算例，三个数字都不是本地 GPU 测量。

| 采用的计数与时间 | 算得的 token/s | 问题 |
| --- | --- | --- |
| `4096 / 0.128` | 32,000 | 同一个采集窗口，匹配 |
| `4096 / 0.160` | 25,600 | 混入输出延迟，低估 20% |
| `(4096 + 1024) / 0.128` | 40,000 | 混入下一步数据，高估 25% |

指标是否可信，取决于分子分母是否属于同一窗口。若还要衡量数据加载、checkpoint 与完整运行成本，需要另记端到端墙钟时间；不能把排除部分阶段的设备窗口吞吐当成整个作业的吞吐。这里也不涉及生成器的输出 token 计数。 [本项目的训练与生成吞吐区分](throughput.md)

## 对当前 TitanRL 实验的影响

这个 PR 修改了普通 `torchtitan/trainer.py` 的日志流水线。相同提交中的 RL trainer 仍在构造 `OptimizerStepOutput` 时调用 `.item()`，例如梯度范数和辅助损失；不能仅凭共享指标类增加了 `log_async`，就认定 TitanRL 已实现相同的日志重叠或消除了所有主机同步。 [该版本 RL 指标返回路径](https://github.com/pytorch/torchtitan/blob/9a03490a06bf9761317b8f6fe14829177d7d3862/torchtitan/rl/trainer/trainer.py#L395-L441)

比较同步与异步 rollout 时，保留具体提交号、日志频率、训练路径和指标窗口定义。若调整版本，应先检查采集与写出调用点，再解释 step 时间和吞吐变化。异常发生在采集之后、flush 之前时，最后一条 pending 记录仍可能没有写出，因此日志缺失也不能单独证明那一步没有执行。

本页已核对公开调用路径，并用有理数复算三个吞吐结果和百分比。未运行上游完整测试、CUDA 日志重叠或真实性能对照。后续可在 CPU 调度模型里显式区分指标采集事件和输出事件，再加入共享资源约束。
