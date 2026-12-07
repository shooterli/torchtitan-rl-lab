---
title: 独占训练器资源后的重新调度
---

# 独占训练器资源后的重新调度

[手册目录](index.md) · [资源交叠检查](trainer-resource.md) · [整合事件模型](cpu-rollout-pipeline.md)

上一页发现：计算、优化器和 push 若都独占同一资源，某些理想排程无法成立。现在真正改变调度规则，并重新计算 batch 等待、槽位释放和采样版本，而不是把交叠秒数加回原总时间。

## 明确采用的竞争策略

新增 `--serialize-push`：每轮 push 一旦按控制依赖发起，就要完整结束，才允许下一组开始计算。push 不被计算抢占；pull 仍可与计算重叠。计算和优化器之间原有的等待条件不变，因此 `combined` 仍要等旧 pull 才更新参数，`split` 只需等旧 push。

这是为单一独占资源选择的一种顺序，并非最优调度证明，也不是实际 HBM/PCIe 带宽共享模型。`inline_push` 本来就按这个顺序执行，所以启用新选项不会改变它；启用后的 `split` 则退化为原 `inline_push` 时间线。公开上游曾调整 push 与前向反向的控制顺序，但本实验没有复现其 actor 回复延迟。 [固定提交的上游 inline push 顺序](https://github.com/pytorch/torchtitan/blob/cb790dd08ff64c6b601a24c9730b96e2b1ca714f/torchtitan/rl/controller/controller.py#L1467-L1497)

```bash
python3 simulate_rollout_pipeline.py --push-time 3 --pull-time 0 --serialize-push
python3 simulate_rollout_pipeline.py --push-time 3 --pull-time 0 --serialize-push --json | python3 audit_trainer_resource.py
```

槽位仍在各组 `pull_end` 才释放，生成器看到的是该次发布的版本。新策略只是推迟下一次计算的开始，事件循环会据此重算后面的优化器、push、pull 和生成时刻。JSON 的 `serialize_push` 记录该条件。

## 同样的交叠秒数，不同的总时间变化

沿用 24 个 group、两个 worker、一个慢任务、计算与优化器各 1 秒，`split` 模式得到：

| push | pull | target | 理想总秒数 | 独占总秒数 | 理想交叠秒数 | 独占交叠秒数 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2 | 0 | 178 | 178 | 0 | 0 |
| 1 | 2 | 1 | 91 | 91 | 0 | 0 |
| 1 | 2 | 3 | 76 | 76 | 23 | 0 |
| 3 | 0 | 0 | 178 | 178 | 0 | 0 |
| 3 | 0 | 1 | 102 | 124 | 22 | 0 |
| 3 | 0 | 3 | 99 | 122 | 23 | 0 |

push 3 秒、pull 0 秒、target 为 3 时，独占版本需要 122 秒，超过 `24 × (1 + 1 + 3) = 120` 的资源服务下界。push 1 秒、pull 2 秒时，虽然同样消除了 23 秒交叠，总时间仍是 76 秒：计算与更新原有的等待被重新分配，发布节奏没有因此延长。这里明确表明，“原总时间 + 原交叠时间”不构成一般预测公式。 [三种模式、两种资源条件的全部 36 组结果](exclusive-pipeline.csv)

## 三组任务的手算核对

关闭慢任务，三个 group、两个槽位、生成各 2 秒，计算和优化器各 1 秒，push 3 秒、pull 0 秒，采用 `split`：

| group | 独占版本生成 | 计算 | 优化器 | push | 采样版本 |
| --- | --- | --- | --- | --- | --- |
| 0 | 0–2 | 2–3 | 3–4 | 4–7 | 0 |
| 1 | 0–2 | 7–8 | 8–9 | 9–12 | 0 |
| 2 | 7–9 | 12–13 | 13–14 | 14–17 | 1 |

总时间从理想版本的 15 秒变为 17 秒。第 7 秒首次释放槽位后，group 2 才开始生成并记录版本 1。测试同时核对这些时间点和版本，而非只比较最终秒数。

新记账项 `resource_push_wait_seconds` 在启用序列化的 `combined`、`split` 中累计每步完整 push。原 `inline_push_seconds` 仅用于 `inline_push`，两者不重复计数。最终排空只剩 pull，故总时间为 `总计算 + 总优化器 + batch 等待 + optimizer 等待 + publish 等待 + inline_push_seconds + resource_push_wait_seconds + final_drain_seconds`。默认关闭新选项时，原时间线和已发布 CSV 保持一致。

```bash
python3 simulate_rollout_pipeline.py --groups 3 --slow-group -1 --targets 1 --modes split --push-time 3 --pull-time 0 --serialize-push --json
python3 sweep_exclusive_pipeline.py > docs/exclusive-pipeline.csv
python3 -m unittest test_exclusive_pipeline -v
```

三项新测试覆盖 108 组资源检查、服务下界、时间记账、生成器可见版本、退化对照及手算案例；此前 19 项测试继续通过。每一组序列化结果都通过零训练/push 交叠检查。这里的秒数全部为 CPU 虚拟时间，未进行 GPU 或真实带宽竞争测量。下一步可以增加可校准的共享速率模型，再比较资源串行与部分共享的结果。

后续先建立了 [独立的等份共享速率算例](shared-rate.md)，以精确工作量守恒检查任务完成事件，尚未接回本页的 rollout 模型。
