---
title: 把分阶段权重同步接回 rollout 槽位
---

# 把分阶段权重同步接回 rollout 槽位

[手册目录](index.md) · [分阶段同步](cpu-weight-stages.md) · [有限槽位的重叠基线](cpu-sync-overlap.md)

之前的分阶段算例假设 batch 始终就绪。现在把生成 worker、有限活跃槽位和慢任务接回来：下一组什么时候能生成，取决于旧组的权重何时加载完；训练器提前完成更新，也不代表生成器已经看到该版本。

## 一个事件循环里保留哪些依赖

新脚本 `simulate_rollout_pipeline.py` 复用 `simulate_weight_stages.py` 的单步时序规划函数。三种控制顺序不变：`combined` 在优化器前等待旧 push 和 pull，`split` 先等旧 push 更新参数、再等旧 pull 发起新同步，`inline_push` 还要求本轮 push 完成才开始下轮计算。

`split` 的控制依赖取自 v0.4.0 的 `45e33cd`，`inline_push` 取自 #5235 合并提交 `cb790dd`。后者处理的 actor 事件循环回复延迟尚未被模拟，数值不能直接用于判断上游改动的实际加速或回归。 [v0.4.0 等待点](https://github.com/pytorch/torchtitan/blob/45e33cd413b64cb37a7840cfd3c9765d3c639ae1/torchtitan/rl/controller/controller.py#L1175-L1220) · [inline push 等待点](https://github.com/pytorch/torchtitan/blob/cb790dd08ff64c6b601a24c9730b96e2b1ca714f/torchtitan/rl/controller/controller.py#L1467-L1497)

| 对象或事件 | 本模型的规则 |
| --- | --- |
| 活跃槽位 | `capacity = target + 1`；从 group 被接纳到其更新的 `pull_end` 始终占用 |
| 生成 worker | 默认两个，每个同时生成一组；有槽位且 worker 空闲才开始 |
| 采样版本 | 开始生成时记录生成器可见版本，生成中固定 |
| 优化器完成 | 训练器版本递增，不立即更新生成器版本 |
| `pull_end` | 发布该次更新的版本，释放相应 group 的槽位 |
| 同时发生的事件 | 先处理完成与版本发布，再接纳 group、生成和消费 batch |

上游也是在生成器加载完成后释放已训练 group 的槽位。这里每步只消费一个 group，忽略 batch packing 和训练数据过滤；生成器加载被聚合为单个固定时长事件。 [上游加载与槽位释放](https://github.com/pytorch/torchtitan/blob/45e33cd413b64cb37a7840cfd3c9765d3c639ae1/torchtitan/rl/controller/controller.py#L1272-L1292)

## 三个 group：有 worker 也要等槽位

```bash
python3 simulate_rollout_pipeline.py --groups 3 --slow-group -1 --targets 1 --modes split --json
```

两个 worker、两个槽位；生成各 2 秒，计算和优化器各 1 秒，push 1 秒、pull 2 秒。

| group | 生成 | 计算 | 优化器 | 等旧 pull | push | pull | 采样版本 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0–2 | 2–3 | 3–4 | 无 | 4–5 | 5–7 | 0 |
| 1 | 0–2 | 4–5 | 5–6 | 6–7 | 7–8 | 8–10 | 0 |
| 2 | 7–9 | 9–10 | 10–11 | 无 | 11–12 | 12–14 | 1 |

第 2 秒两个 worker 都空闲，但 group 0、1 仍占用两个槽位，group 2 要到第 7 秒才获准进入。此时第 2 次优化器已在第 6 秒完成，生成器却刚加载完第 1 次更新，所以 group 2 的采样版本为 1。若误用训练器最新版本，会把这组样本标得过新。

同样输入下，`combined` 总时间为 15 秒，`split` 和 `inline_push` 都是 14 秒。这里比“batch 始终就绪”的算例多出了等待生成与槽位的时间。

## 固定资源的 18 组对照

默认工作量为 24 组，两个 worker；普通生成 2 秒，group 0 生成 12 秒；每步计算、优化器各 1 秒。下面两种同步组成均为 3 秒，所有结果是 CPU 模拟的虚拟时间，包含启动和最终权重加载。

| push | pull | target | combined 总秒数 | split 总秒数 | inline_push 总秒数 |
| --- | --- | --- | --- | --- | --- |
| 1 | 2 | 0 | 178 | 178 | 178 |
| 1 | 2 | 1 | 102 | 91 | 91 |
| 1 | 2 | 3 | 99 | 76 | 76 |
| 3 | 0 | 0 | 178 | 178 | 178 |
| 3 | 0 | 1 | 102 | 102 | 124 |
| 3 | 0 | 3 | 99 | 99 | 122 |

一个槽位时，生成、训练、同步只能依次完成，三种模式都是 178 秒。槽位增加后，同步的组成开始影响可覆盖的优化器与生成时间。第一种组成、target 为 3 时，`split` 从对照的 99 秒降到 76 秒，但最大策略年龄从 3 增到 4。这里的“最大年龄”是在消费时，用训练器版本减去采样版本；较高的模拟吞吐不等于更好的训练效果。 [全部设置与统计 CSV](cpu-rollout-pipeline.csv)

## 分开 batch、更新和发布等待

本模型的 `batch_wait` 从控制器可以开始下一轮计算的时刻，算到实际消费 batch 的时刻：前两种模式从上一轮 `publish_start` 开始，`inline_push` 从上一轮 `push_end` 开始。它与早期阻塞同步模型从 `train_end` 起算的定义不同，比较时需要保留这个边界。

`optimizer_wait` 是计算后等更新屏障，`publish_wait` 是优化器后等旧 pull。三者之外，`inline_push_seconds` 单独累计前台 push；`final_drain_seconds` 为最后需要排空的后台传输。

记计算、优化器时长为 `C、O`，总时间满足 `组数 × (C + O) + batch_wait + optimizer_wait + publish_wait + inline_push_seconds + final_drain_seconds`，其中等待项均取总和。上述 76 秒的 `split` 场景为 `24 × (1 + 1) + 2 + 0 + 23 + 0 + 3`；同样 76 秒的 `inline_push` 场景为 `48 + 2 + 0 + 0 + 24 + 2`。总时间相同，等待归属仍不同。

```bash
python3 simulate_rollout_pipeline.py
python3 simulate_rollout_pipeline.py --push-time 3 --pull-time 0
python3 sweep_rollout_pipeline.py > docs/cpu-rollout-pipeline.csv
python3 -m unittest test_simulate_scheduling test_simulate_weight_stages test_simulate_rollout_pipeline -v
```

六项新测试核对手算时间线、单槽位闭式结果，以及 1,296 组资源、顺序与时间组合的版本、槽位、worker、依赖和记账。batch 全部预先就绪时，结果退化为前一个分阶段模型加上首次生成时间；优化器为零、采用合并屏障时，又退化为此前的合并同步调度模型。此前十项测试继续通过，分阶段 CSV 的输出保持一致。

生成中的 group 在本模型中始终使用采样版本，计算、push、pull 不争抢带宽，失败与 actor 回复延迟也未建模。程序只使用 Python 标准库，不启动 TorchTitan 或 GPU 训练。下一步应给共享资源加入约束，检验理想重叠收益对带宽竞争有多敏感。

后续已加入 [训练与 push 的资源交叠检查](trainer-resource.md)，先判断已有时间线在独占资源假设下是否可行，再考虑重新调度。
